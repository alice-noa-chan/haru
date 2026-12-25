"""Time actual batch-one next-token decisions at the same prefixes on CPU."""

import json
import time

import numpy as np
import torch

from haru.architecture.peer_route import DEPTHS, RoutedPeer
from haru.architecture.reasoning import EFFORTS
from haru.fresh_trial import sources
from haru.long_eval import panel_rows
from haru.mix_trial import checksum
from haru.reasoning_io import digest
from haru.route_data import options, setup
from haru.route_fit import load_router
from haru.runtime import atomic_json

LAST = (slice(None), -1)


@torch.inference_mode()
def observed_depths(model, prefixes):
    counts = []

    def count(module, inputs, output):
        counts[-1] += 1

    hook = model.decoder.peer.block.register_forward_hook(count)
    try:
        for ids in prefixes.split(1):
            counts.append(0)
            model(ids, positions=LAST, effort="xhigh")
    finally:
        hook.remove()
    if any(value not in DEPTHS for value in counts):
        raise ValueError("Unexpected peer depth")
    return counts


@torch.inference_mode()
def benchmark(model, prefixes):
    depths = observed_depths(model, prefixes)
    names = ("none", "medium", "xhigh", "routed")

    def predict(name, ids):
        if name == "routed":
            return model(ids, positions=LAST, effort="xhigh")
        return model.decoder(ids, positions=LAST, effort=name)

    for name in names:
        predict(name, prefixes[:1])
    times = {k: [] for k in names}
    for round_id in range(len(names)):
        elapsed = {k: 0 for k in names}
        for i, ids in enumerate(prefixes.split(1)):
            rotation = (i + round_id) % len(names)
            for name in names[rotation:] + names[:rotation]:
                start = time.perf_counter_ns()
                scores = predict(name, ids)
                elapsed[name] += time.perf_counter_ns() - start
                if name == "routed" and round_id == 0:
                    expected = predict(tuple(EFFORTS)[DEPTHS.index(depths[i])], ids)
                    torch.testing.assert_close(scores, expected)
        for k in names:
            times[k].append(elapsed[k] * 1e-6 / len(prefixes))
    return dict(
        counts={str(n): depths.count(n) for n in DEPTHS},
        mean_passes=sum(depths) / len(depths),
        mean_ms_by_round=times,
        median_ms={k: float(np.median(v)) for k, v in times.items()},
    )


def run(args):
    path = args.output / "benchmark.json"
    if path.exists():
        raise FileExistsError(path)
    decoder, _, info = setup(args)
    router = load_router(args.output, info["binding"], args.peer)
    model = RoutedPeer(decoder, router).eval()
    meta = json.loads((args.data / "manifest.json").read_bytes())
    extra, _ = sources(args)
    samples = panel_rows(args, meta, extra, info)
    windows = np.concatenate([v[:16, :128] for v in samples.values()])
    report = benchmark(model, torch.tensor(windows, dtype=torch.long))
    atomic_json(
        path,
        dict(
            **report,
            seed=info["seed"],
            torch=str(torch.__version__),
            threads=torch.get_num_threads(),
            prefixes=checksum(windows),
            router=digest(args.output / "router.pt"),
            parameters=sum(p.numel() for p in model.parameters()),
        ),
    )
    print(info["seed"], report["counts"], report["median_ms"], flush=True)


if __name__ == "__main__":
    run(options(__doc__).parse_args())
