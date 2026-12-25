# Korean GPU pilot

Build the private archive with `python -m checks.gpu_package runs/scale/gpu.tar.gz`.
Only the training modules, two profile files, a frozen tokenizer and the
screened 8,192 / 512 story sample are included. The archive contains
reversible data. Verify the printed SHA-256 on the destination.
The tool has no cloud credentials and cannot rent a GPU. It rejects the
full training pack even if renamed.

Use one verified on-demand RTX 5090 with an 80 GB disk. Check the total
hourly rate and bandwidth before renting. Run the longest batch,
then the 128-update pilot with training and validation monitoring,
then compare an interrupted run with a continuous run. Download the
reports and destroy the temporary instance. Stopping still incurs storage
charges. Do not start the full training schedule during this check.
