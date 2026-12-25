"""Run one bounded training experiment on a prepared pilot sample."""

import argparse
import hashlib
import json
import math
import time
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from haru.pilot_state import check_dense_optimizers, check_progress
from haru.profiles import DENSE_PROFILES, LARGE_STORY_PROFILES, STORY_PROFILES
from haru.runtime import atomic_json
from haru.v4_model import Config, Decoder


def backend_for(device, requested):
    if device.type == "cpu":
        if requested == "cpu-flash":
            return requested
        if requested not in ("auto", "math"):
            raise ValueError("Use math or cpu-flash for CPU attention")
        return "math"
    if requested == "cpu-flash":
        raise ValueError("Use cpu-flash only on CPU")
    if requested != "auto":
        return requested
    return "flash" if torch.cuda.get_device_capability(device)[0] >= 8 else "efficient"


def read_rows(root, meta, split):
    info = meta[split]
    shape = (info["windows"], meta["length"] + 1)
    path = root / f"{split}.bin"
    if path.stat().st_size != math.prod(shape) * 2 or shape[0] < 1:
        raise ValueError(f"Invalid {split} file size")
    return np.memmap(path, mode="r", dtype="<u2", shape=shape)


def target_counts(rows, pad):
    """Each row begins with one input-only token. EOS is a target, padding is not."""
    if pad == -100:
        return np.full(len(rows), rows.shape[1] - 1, dtype=np.int64)
    counts = np.count_nonzero(rows[:, 1:] != pad, axis=1)
    if not counts.all():
        raise ValueError("Every window must contain a real prediction target")
    return counts


def longest_rows(rows, batch, pad):
    """Keep the longest real rows across blocks. Break ties by original row number."""
    if not 1 <= batch <= len(rows) or pad == -100:
        raise ValueError("Choose a valid batch of padded rows")
    selected = np.empty(0, dtype=np.int64)
    lengths = np.empty(0, dtype=np.int64)
    for start in range(0, len(rows), 4096):
        counts = target_counts(rows[start : start + 4096], pad)
        selected = np.concatenate((selected, start + np.arange(len(counts))))
        lengths = np.concatenate((lengths, counts))
        order = np.argsort(-lengths, kind="stable")[:batch]
        selected, lengths = selected[order], lengths[order]
        if len(lengths) == batch and lengths[-1] == rows.shape[1] - 1:
            break
    return selected


def backward_fixed(rows, size, loss, scaler):
    """Accumulate gradients for equal-width rows before a single optimizer step."""
    total = 0.0
    for start in range(0, len(rows), size):
        part = rows[start : start + size]
        # The last group may be smaller. Each target still gets the same weight.
        value = loss(part) * (len(part) / len(rows))
        scaler.scale(value).backward()
        total = total + value.detach()
    return total


def verify_sample(root, meta):
    hashes = {}
    for name in ("train.bin", "valid.bin", "tokenizer.json"):
        path = root / name
        expected = meta.get("sha256", {}).get(name)
        if name == "tokenizer.json" and not expected and not path.exists():
            continue
        with path.open("rb") as handle:
            hashes[name] = hashlib.file_digest(handle, "sha256").hexdigest()
        if expected and hashes[name] != expected:
            raise ValueError(f"Sample file differs from manifest: {name}")
    return hashes


def save_atomic(path, payload):
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def review_loss(scores, draft, edit, targets):
    """Train the gate to recognize a missed next token and protect correct drafts."""
    correct = draft.argmax(-1) == targets
    after = F.cross_entropy(scores.flatten(0, 1), targets.flatten(), reduction="none")
    before = F.cross_entropy(draft.flatten(0, 1), targets.flatten(), reduction="none")

    # Equal total weight for mistakes and correct predictions when both are present.
    def average(values, mask):
        return (values * mask).sum() / mask.sum().clamp_min(1)

    gate = F.binary_cross_entropy_with_logits(edit, (~correct).float(), reduction="none")
    classification = (average(gate, correct) + average(gate, ~correct)) / 2
    keep = average((after - before).relu(), correct.flatten())
    return after.mean() + 0.05 * classification + 0.1 * keep


def rate_change(args):
    after = getattr(args, "switch_after", None)
    later = getattr(args, "later_lr", None)
    end = getattr(args, "cosine_end", None)
    if end is not None:
        if after is not None or later is not None:
            raise ValueError("Choose cosine decay or a single rate switch")
        if not 0 < end < 1 or not 1 <= args.warmup < args.updates:
            raise ValueError("Choose a final rate fraction between zero and one and leave steps after warmup")
        return dict(cosine_end=end)
    if after is None and later is None:
        return {}
    if after is None or later is None or not args.warmup <= after < args.updates or not 0 < later < 1:
        raise ValueError("Set a switch after warmup and before the end, with a valid later AdamW rate")
    return dict(switch_after=after, later_lr=later)


def rate_factor(update, warmup, updates, cosine_end=None):
    """Use one-based update numbers so the last warmup update reaches the peak."""
    if update <= warmup:
        return update / min(warmup, updates)
    if cosine_end is None:
        return 1.0
    progress = (update - warmup) / (updates - warmup)
    return cosine_end + (1 - cosine_end) * (1 + math.cos(math.pi * progress)) / 2


def run(args, config=None, *, study=None, on_checkpoint=None, distillation=None, continuation=None):
    change = rate_change(args)
    check_only = getattr(args, "check_only", False)
    longest = getattr(args, "check_longest", False)
    if longest and not check_only:
        raise ValueError("Use --check-longest only with --check-only")
    if check_only and (args.resume or args.stop_after or args.mode != "dense"):
        raise ValueError("Use --check-only with a fresh dense run and no early stop")
    if not math.isfinite(args.lr) or args.lr <= 0 or not math.isfinite(args.muon_lr) or args.muon_lr < 0:
        raise ValueError("Use a finite positive AdamW rate and a finite nonnegative Muon rate")
    if args.muon_lr and not hasattr(torch.optim, "Muon"):
        raise ValueError("This PyTorch build does not include Muon")
    device = torch.device(args.device)
    meta = json.loads((args.data / "manifest.json").read_text(encoding="utf-8"))
    hashes = verify_sample(args.data, meta)
    product = None
    if args.profile:
        from haru.profiles import load_profile, verify_profile_data

        if config is not None or args.mode != "dense" or args.steps != 1:
            raise ValueError("Named pilots use their own dense configuration")
        product = load_profile(args.profile)
        verify_profile_data(product, meta, hashes)
        config = product.config
    if study is not None:
        if (
            args.profile not in LARGE_STORY_PROFILES
            or meta.get("pilot") is not True
            or args.resume
            or args.checkpoint_blocks
        ):
            raise ValueError("Comparison models require a fresh screened Haru pilot")
        if study.config.vocab != config.vocab or study.config.context != config.context:
            raise ValueError("Study dimensions must preserve the shared vocabulary and context")
        product = study
        config = study.config
    cfg = config or Config(vocab=meta["vocab"], mode=args.mode, steps=args.steps)
    if check_only and cfg.mode != "dense":
        raise ValueError("The one-batch check needs a dense model")
    pad = meta.get("pad_id", -100)
    micro = getattr(args, "microbatch", 0)
    if micro and (args.story_microbatch or cfg.mode != "dense" or not 1 <= micro <= args.batch):
        raise ValueError("Choose one dense microbatch size between one and the batch size")
    if args.story_microbatch and (
        args.profile not in STORY_PROFILES or pad != 0 or not 1 <= args.story_microbatch <= args.batch
    ):
        raise ValueError("Story microbatches need padded Haru data and a size between one and the batch size")
    micro = args.story_microbatch or micro
    chunk = getattr(args, "loss_chunk", 0)
    if distillation is not None and (
        args.profile != "haru" or pad != 0 or micro != args.batch or chunk or study is not None
    ):
        raise ValueError("Distillation uses one complete padded Haru batch")
    checkpoint_blocks = getattr(args, "checkpoint_blocks", False)
    if checkpoint_blocks and (cfg.mode != "dense" or cfg.value_residual):
        raise ValueError("Block checkpointing needs the standard dense decoder")
    if chunk < 0 or (chunk and (cfg.mode != "dense" or cfg.value_residual)):
        raise ValueError("Use a nonnegative loss chunk with the standard dense decoder")
    if "pad_id" in meta and (not product or pad != 0):
        raise ValueError("Padded samples require a matching named profile and pad ID zero")
    trim_validation = getattr(args, "trim_validation", False)
    if trim_validation:
        if pad != 0:
            raise ValueError("Use --trim-validation only with right-padded data")
        from haru.story_batches import trim_right
    if args.review_every < 0 or (args.review_every and cfg.mode != "hunsu"):
        raise ValueError("Review supervision requires Hunsu and a positive interval")
    train = read_rows(args.data, meta, "train")
    valid = read_rows(args.data, meta, "valid")
    if cfg.vocab != meta["vocab"] or meta["length"] > cfg.context or min(args.batch, args.updates, args.eval_rows) < 1:
        raise ValueError("Invalid pilot dimensions")
    pass_steps = len(train) // args.batch
    if continuation is not None:
        if (
            args.updates != 2 * pass_steps
            or not args.monitor_train_rows
            or cfg.mode != "dense"
            or distillation is not None
            or study is not None
        ):
            raise ValueError("Continue a monitored dense run for exactly two full passes")
    elif args.batch * args.updates > len(train):
        raise ValueError("Use at most one shuffled pass in the pilot")
    backend = backend_for(device, args.backend)
    cuda = device.type == "cuda"
    dtype = torch.bfloat16 if cuda and torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
    kernel = {
        "flash": SDPBackend.FLASH_ATTENTION,
        "cpu-flash": SDPBackend.FLASH_ATTENTION,
        "efficient": SDPBackend.EFFICIENT_ATTENTION,
        "math": SDPBackend.MATH,
    }[backend]
    if args.checkpoint_every < 0 or args.stop_after < 0 or args.warmup < 1:
        raise ValueError("Invalid checkpoint or warmup interval")
    monitor = getattr(args, "monitor_train_rows", 0)
    first_check = min(n for n in (args.updates, args.checkpoint_every, args.stop_after) if n)
    if monitor < 0 or monitor > first_check * args.batch:
        raise ValueError("All monitored training rows must be seen by the first check")
    if not check_only:
        if (args.output / "report.json").exists():
            raise FileExistsError("This run is already complete")
        args.output.mkdir(parents=True, exist_ok=args.resume)
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    torch.manual_seed(args.seed)
    if product:
        model = product.build(checkpoint_blocks=checkpoint_blocks)
    else:
        model = Decoder(cfg, checkpoint_blocks=checkpoint_blocks)
    # The extra edit projection must not change the initial weights of the common blocks.
    if cfg.mode == "hunsu":
        torch.manual_seed(args.seed)
        base = Decoder(
            Config(
                **{
                    **asdict(cfg),
                    "mode": "dense",
                    "steps": 1,
                    "fixed_memory": False,
                    "shared_review": False,
                    "depth_mix": False,
                }
            )
        )
        model.load_state_dict(base.state_dict(), strict=False)
        del base
    if continuation is not None:
        origin = continuation.prepare(model, product, hashes, pass_steps, args.batch)
    model.to(device)
    matrices = [p for p in model.parameters() if p.ndim == 2 and p is not model.embedding.weight]
    adam = list(model.parameters())
    optimizers = []
    if args.muon_lr:
        adam = [p for p in adam if p.ndim != 2 or p is model.embedding.weight]
        optimizers.append((torch.optim.Muon(matrices, lr=args.muon_lr, weight_decay=0.01), args.muon_lr))
    optimizers.append((torch.optim.AdamW(adam, lr=args.lr, betas=(0.9, 0.95), fused=cuda), args.lr))
    scaler = torch.amp.GradScaler("cuda", enabled=cuda and dtype == torch.float16, init_scale=1024)
    if longest:
        order = longest_rows(train, args.batch, pad)
    elif continuation is not None:
        from haru.story_continuation import continuation_order

        order = continuation_order(len(train), args.batch, args.seed)
    else:
        order = np.random.default_rng(args.seed).permutation(len(train))
    order_hash = hashlib.sha256(order[: args.batch * args.updates].astype("<i8").tobytes()).hexdigest()
    identity = dict(
        config=asdict(cfg),
        hashes=hashes,
        order=order_hash,
        batch=args.batch,
        updates=args.updates,
        lr=args.lr,
        muon_lr=args.muon_lr,
        review_every=args.review_every,
        warmup=args.warmup,
        seed=args.seed,
        backend=backend,
        eval_rows=args.eval_rows,
        precision=str(dtype) if cuda else "float32",
        torch=str(torch.__version__),
    )
    if product:
        identity["product"] = product.identity()
        identity["pad_id"] = pad
    if monitor:
        identity["monitor_train_rows"] = monitor
    if trim_validation:
        identity["trim_validation"] = True
    micro_key = "story_microbatch" if pad == 0 else "microbatch"
    if micro:
        identity[micro_key] = micro
        if pad == 0:
            from haru.story_batches import backward as story_backward
    if chunk:
        identity["loss_chunk"] = chunk
    if checkpoint_blocks:
        identity["checkpoint_blocks"] = True
    identity.update(change)
    if continuation is not None:
        identity["continuation"] = origin
    if distillation is not None:
        identity["distillation"] = distillation.identity
    if longest:
        identity["check_longest"] = True
    resume_file = args.output / "resume.pt"
    completed, elapsed, history = 0, 0.0, []
    best_snapshot = None
    if args.resume:
        state = torch.load(resume_file, map_location="cpu", weights_only=True)
        check_progress(state, args.updates)
        # An old constant-rate checkpoint can branch exactly at the first rate boundary.
        previous = state["identity"]
        if product and product.matches_identity(previous.get("product")):
            previous = dict(previous, product=product.identity())
        if "switch_after" in change and state["completed"] == change["switch_after"] and "switch_after" not in previous:
            previous = {**previous, **change}
        if previous != identity:
            raise ValueError("Run settings or data changed since the checkpoint")
        if cfg.mode == "dense":
            check_dense_optimizers(state, optimizers)
        model.load_state_dict(state["model"])
        for (optimizer, _), saved in zip(optimizers, state["optimizers"], strict=True):
            optimizer.load_state_dict(saved)
        scaler.load_state_dict(state["scaler"])
        completed, elapsed, history = state["completed"], state["elapsed"], state["history"]
        if args.stop_after and args.stop_after <= completed:
            raise ValueError("The requested stopping point has already been reached")
        initial = state["initial"]
        if monitor:
            best_snapshot = state["best"]
            candidates = history
            if continuation is not None:
                candidates = [dict(updates=0, nll=initial), *history]
            best = min(candidates, key=lambda row: row["nll"])
            if best_snapshot["completed"] != best["updates"] or best_snapshot["validation_nll"] != best["nll"]:
                raise ValueError("The best checkpoint does not match the resumed training history")
        del state

    def loss(rows, bypass=False, supervise=False):
        batch = torch.as_tensor(np.asarray(rows, dtype=np.int64), device=device)
        with torch.autocast("cuda", dtype=dtype) if cuda else nullcontext():
            if supervise:
                return review_loss(*model(batch[:, :-1], compare=True), batch[:, 1:])
            if chunk:
                losses = model.token_losses(batch[:, :-1], batch[:, 1:], pad=pad, chunk=chunk, bypass=bypass)
                return losses.sum() / int(target_counts(rows, pad).sum())
            scores = model(batch[:, :-1], bypass=bypass)
            return F.cross_entropy(scores.flatten(0, 1), batch[:, 1:].reshape(-1), ignore_index=pad)

    @torch.no_grad()
    def evaluate(bypass=False, sample=None):
        if sample is None:
            sample = valid[: args.eval_rows]
        total = 0.0
        weight = 0
        eval_batch = micro or args.batch
        for start in range(0, len(sample), eval_batch):
            rows = sample[start : start + eval_batch]
            counts = target_counts(rows, pad)
            if trim_validation:
                rows = trim_right(rows, counts)
            count = int(counts.sum())
            total += float(loss(rows, bypass)) * count
            weight += count
        return total / weight

    def measure_training(step, seconds, nll):
        nonlocal best_snapshot
        train_nll = evaluate(sample=train[order[:monitor]])
        if not math.isfinite(train_nll):
            raise RuntimeError("Non-finite training sample loss")
        if best_snapshot is None or nll < best_snapshot["validation_nll"]:
            # Keep a separate CPU copy so later optimizer steps cannot change the winning weights.
            best_snapshot = dict(
                model={k: v.to("cpu", copy=True) for k, v in model.state_dict().items()},
                completed=step,
                elapsed=seconds,
                history=list(history),
                validation_nll=nll,
            )
        return dict(train_nll=train_nll, gap=nll - train_nll)

    def clock():
        if cuda:
            torch.cuda.synchronize(device)
        return time.perf_counter()

    def peak_bytes():
        return torch.cuda.max_memory_allocated(device) if cuda else None

    with sdpa_kernel(kernel):
        if check_only:
            initial = evaluate(sample=valid[: min(args.batch, args.eval_rows)])
        elif not args.resume:
            initial = evaluate()
            if continuation is not None:
                best_snapshot = dict(
                    model={k: v.to("cpu", copy=True) for k, v in model.state_dict().items()},
                    completed=0,
                    elapsed=0.0,
                    history=[],
                    validation_nll=initial,
                )
        if not math.isfinite(initial):
            raise RuntimeError("Non-finite initial validation loss")
        start = clock()
        for step in range(completed, args.updates):
            pos = step * args.batch
            factor = rate_factor(step + 1, args.warmup, args.updates, change.get("cosine_end"))
            for optimizer, lr in optimizers:
                if "switch_after" in change and optimizer is optimizers[-1][0] and step >= change["switch_after"]:
                    lr = change["later_lr"]
                for group in optimizer.param_groups:
                    group["lr"] = lr * factor
                optimizer.zero_grad(set_to_none=True)
            supervise = args.review_every and (step + 1) % args.review_every == 0
            rows = train[order[pos : pos + args.batch]]
            if distillation is not None:
                value = distillation.backward(model, rows, order[pos : pos + args.batch], scaler, dtype)
            elif micro and pad == 0:
                value = story_backward(model, rows, micro, "sorted", scaler=scaler, dtype=dtype, loss_chunk=chunk)
            elif micro:
                value = backward_fixed(rows, micro, loss, scaler)
            else:
                value = loss(rows, supervise=supervise)
                scaler.scale(value).backward()
            for optimizer, _ in optimizers:
                scaler.unscale_(optimizer)
            # Both optimizers share this check. A bad gradient must stop the whole update.
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            if check_only:
                missing = [name for name, param in model.named_parameters() if param.grad is None]
                if missing or not math.isfinite(float(value)) or float(norm) == 0:
                    raise RuntimeError(f"Invalid loss, zero gradient norm or missing gradients: {missing}")
                # Do not allocate optimizer state, change weights or write any run files.
                return dict(
                    status="checked",
                    identity=identity,
                    parameters=sum(p.numel() for p in model.parameters()),
                    optimizer_steps=0,
                    available_rows=len(train),
                    planned_rows=args.batch * args.updates,
                    checked_targets=int(target_counts(rows, pad).sum()),
                    checked_indices=order[: args.batch].tolist(),
                    checked_lengths=target_counts(rows, pad).tolist(),
                    validation_rows=min(len(valid), args.batch, args.eval_rows),
                    validation_nll=initial,
                    train_nll=float(value.detach()),
                    gradient_norm=float(norm),
                    peak_allocated_bytes=peak_bytes(),
                )
            old_scale = scaler.get_scale()
            for optimizer, _ in optimizers:
                scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() < old_scale:
                raise RuntimeError("A gradient overflow skipped an update. Restart with a lower scale.")
            if step == 0 or (step + 1) % 50 == 0:
                print(cfg.mode, step + 1, float(value.detach()), flush=True)
            stop = step + 1 == args.stop_after
            if step + 1 < args.updates and (
                stop
                or (args.checkpoint_every and (step + 1) % args.checkpoint_every == 0)
                or (continuation is not None and step + 1 == pass_steps)
            ):
                elapsed += clock() - start
                nll = evaluate()
                if not math.isfinite(nll):
                    raise RuntimeError("Non-finite validation loss")
                metrics = measure_training(step + 1, elapsed, nll) if monitor else {}
                history.append(dict(updates=step + 1, seconds=elapsed, nll=nll, **metrics))
                if continuation is not None and step + 1 == pass_steps:
                    save_atomic(
                        args.output / "epoch2.pt",
                        dict(
                            model=model.state_dict(),
                            config=asdict(cfg),
                            identity=identity,
                            tokenizer_sha256=hashes.get("tokenizer.json"),
                            completed=pass_steps,
                            validation_nll=nll,
                        ),
                    )
                save_atomic(
                    resume_file,
                    dict(
                        identity=identity,
                        model=model.state_dict(),
                        optimizers=[opt.state_dict() for opt, _ in optimizers],
                        scaler=scaler.state_dict(),
                        completed=step + 1,
                        peak_allocated_bytes=peak_bytes(),
                        initial=initial,
                        elapsed=elapsed,
                        history=history,
                        **({"best": best_snapshot} if monitor else {}),
                    ),
                )
                atomic_json(args.output / "progress.json", history)
                if on_checkpoint is not None:
                    on_checkpoint(model, step + 1)
                if stop:
                    return {"status": "interrupted", "updates": step + 1}
                start = clock()
        seconds = elapsed + clock() - start
        final = evaluate()
        bypass = evaluate(True)
        if monitor and all(math.isfinite(x) for x in (initial, final, bypass)):
            final_metrics = measure_training(args.updates, seconds, final)
    if not all(math.isfinite(x) for x in (initial, final, bypass)):
        raise RuntimeError("Non-finite validation loss. No final checkpoint saved.")
    tokens = args.batch * args.updates * meta["length"]
    if pad != -100:
        chosen = order[: args.batch * args.updates]
        tokens = sum(int(np.count_nonzero(train[chosen[i : i + 4096], 1:] != pad)) for i in range(0, len(chosen), 4096))
    report = dict(
        config=asdict(cfg),
        parameters=sum(p.numel() for p in model.parameters()),
        source=meta,
        device=torch.cuda.get_device_name(device) if cuda else "cpu",
        torch=str(torch.__version__),
        backend=backend,
        precision=str(dtype) if cuda else "float32",
        seed=args.seed,
        review_every=args.review_every,
        muon_lr=args.muon_lr,
        order_sha256=order_hash,
        sample_sha256=hashes,
        warmup=args.warmup,
        history=history,
        lr=args.lr,
        updates=args.updates,
        batch=args.batch,
        validation_rows=min(args.eval_rows, len(valid)),
        tokens=tokens,
        seconds=seconds,
        tokens_per_second=tokens / seconds,
        peak_allocated_bytes=peak_bytes(),
        initial_nll=initial,
        final_nll=final,
        bypass_nll=bypass,
    )
    report.update(change)
    if continuation is not None:
        report["continuation"] = origin
    if distillation is not None:
        report["distillation"] = distillation.identity
    if trim_validation:
        report["trim_validation"] = True
    if monitor:
        last = dict(updates=args.updates, nll=final, **final_metrics)
        report["monitor"] = dict(
            train_rows=monitor,
            final=last,
            best_update=best_snapshot["completed"],
            best_nll=best_snapshot["validation_nll"],
        )
        save_atomic(
            args.output / "best.pt",
            dict(**best_snapshot, config=asdict(cfg), tokenizer_sha256=hashes.get("tokenizer.json"), identity=identity),
        )
    if product:
        report["product"] = product.identity()
    if micro:
        report[micro_key] = micro
    if chunk:
        report["loss_chunk"] = chunk
    if checkpoint_blocks:
        report["checkpoint_blocks"] = True
    save_atomic(
        args.output / "model.pt",
        dict(
            model=model.state_dict(),
            config=asdict(cfg),
            tokenizer_sha256=hashes.get("tokenizer.json"),
            identity=identity,
            completed=args.updates,
            elapsed=seconds,
            history=history,
        ),
    )
    atomic_json(args.output / "report.json", report)
    if on_checkpoint is not None:
        on_checkpoint(model, args.updates)
    return report


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--check-only", action="store_true", help="Check one dense batch without saving or updating weights")
    p.add_argument("--check-longest", action="store_true", help="Use the longest padded training rows for the check")
    p.add_argument("--profile", choices=DENSE_PROFILES, help="Select the dense model and its matching data")
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--backend", choices=["auto", "flash", "cpu-flash", "efficient", "math"], default="auto")
    p.add_argument("--mode", choices=["dense", "control", "loop", "hunsu"], default="dense")
    p.add_argument("--review-every", type=int, default=0)
    p.add_argument("--muon-lr", type=float, default=0.0)
    p.add_argument("--steps", type=int, default=1)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--microbatch", type=int, default=0, help="Process part of a dense batch at a time")
    p.add_argument("--loss-chunk", type=int, default=0, help="Recompute dense vocabulary logits in chunks of N tokens")
    p.add_argument("--checkpoint-blocks", action="store_true", help="Recompute each dense block during backward")
    p.add_argument(
        "--story-microbatch", type=int, default=0, help="Group padded Haru rows by length inside each update"
    )
    p.add_argument("--updates", type=int, default=256)
    p.add_argument("--eval-rows", type=int, default=128)
    p.add_argument("--trim-validation", action="store_true", help="Remove shared right padding during evaluation")
    p.add_argument("--lr", type=float, default=0.0008)
    p.add_argument("--cosine-end", type=float, help="After warmup, decay both rates to this fraction of their peaks")
    p.add_argument("--switch-after", type=int, help="Number of updates before the AdamW rate changes")
    p.add_argument("--later-lr", type=float, help="AdamW rate after the switch")
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--checkpoint-every", type=int, default=0)
    p.add_argument(
        "--monitor-train-rows",
        type=int,
        default=0,
        help="Track a fixed training sample at validation checks and save the best validation weights",
    )
    p.add_argument("--stop-after", type=int, default=0)
    p.add_argument("--resume", action="store_true")
    return p


if __name__ == "__main__":
    print(json.dumps(run(parser().parse_args())))
