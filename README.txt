Scroll 5 / PHerc. 172 native tracer and NormalSampler coexistence test
Run python check.py using the Python environment in which torch, numpy and the locally built vc.fiber_trace and vc.volume.NormalSampler are importable. An arm64 Mac with Homebrew libomp, an APFS temporary directory and a standard non-symlinked libomp in the torch wheel is assumed. No model download or training required. The child processes test two import orders and a 96-cubed CT region. Temporary APFS-cloned PyTorch uses one Homebrew runtime; exiting the test removes the clone.

Expected on the original M2: ordinary setup aborts in both orders; the Homebrew override and the temporary clone both return the same 17 nodes and normals in their four runs. Compare hashes within one machine/build. An ordinary setup that already succeeds is useful information. Output includes the loaded libomp path. Native binaries, neural model weights and a Python environment are not included.

Data attribution: Vesuvius Challenge CT scans of Herculaneum papyri, PHerc. 172; Vesuvius Challenge fiber-skeletons dataset and manual annotators, Dataset001_sk-fibers-20250124, s5_07997_02997_05497_256, tree 16.
https://dl.ash2txt.org/datasets/fiber-skeletons/fiber-skeletons.zip
https://scrollprize.org/data
Data and derived fields for this research reproduction: CC BY-NC 4.0, https://creativecommons.org/licenses/by-nc/4.0/.
Changes: extracted a 96x96x96 uint8 region; two clicks in local XYZ, tree 16; quantized predictions from the public Lasagna SD2 checkpoint (https://huggingface.co/scrollprize/lasagna-fiber), plus normal-sampler input derived from local CT gradients. Normals are probed separately. The trace uses isotropic smoothing. CT crop origin in clicks.json is XYZ relative to the source cube. The run tests runtime compatibility; tracing accuracy is not its endpoint.
