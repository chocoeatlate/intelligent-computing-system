# Execution log

2026-11-27: Confirmed empty remote root and initialized project; local PPT requires MNIST/CNN training, sparsification and quantization. GPU 1 selected for training, CPU for deployment evaluation.

Setup: base conda official-channel TLS failed; recreated using a command-scoped TUNA main channel. Project dependencies installed without changing shared base. Three invariant tests passed. PyTorch 2.5.1 requires importing get_x86_backend_config from its x86 submodule; corrected before official experiments. GPU CUDA and x86 prepare succeeded.

CPU INT8 smoke exposed PyTorch 2.5.1 quantized_resize_cpu_ strict-determinism-guard rejection. The strict deterministic flag is now restricted to GPU training; CPU quantization explicitly disables that guard and checks repeated fixed-input outputs plus independent-process reload agreement. This changes an execution setting, not data or experimental methods. The report states training determinism and does not promise all backend operations have certified deterministic kernels.

Deployment audit before freezing detected an export filename bug for nonstructured masks: a local variable shadowed the experiment name and wrote fc2..pt. Fixed the local variable. All original masked-before checkpoints, per-epoch histories, and best/last training states were intact. Re-exported each U-before and U-FT state from the existing checkpoints without additional optimization or changing selected epochs. Stray exports were removed. No final test had run at discovery.

Completed: 102 formal training epochs (three seeds; eight-epoch B/D plus three-epoch controls/fine-tuning), 48 model states, 9 INT8 conversions with 1,024 training calibration images, frozen validation selection, final tests and fixed-three-epoch auxiliary comparisons. Benchmark: 480 primary measurements, plus the prespecified one extra set for noisy conditions. Independent-process reload validation passed for all 48 deployment files. Final figures/CLI convenience changes after freezing affect presentation and entry points only; data, trained weights, calibration and test selection were unchanged.

Report preparation: all server figures exported as vector PDF/SVG and 300 dpi PNG; local XeLaTeX report compiled. Visual review prompted label-margin adjustments in the accuracy-cost scatter only. No experiments were rerun for presentation changes. GitHub destination is the user-approved private chocoeatlate/intelligent-computing-system repository; environment installations and caches are excluded, while code/data/models/results are tracked.
