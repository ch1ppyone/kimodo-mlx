# Foot sliding before retargeting

[Watch SOMA RP](https://github.com/ch1ppyone/kimodo-mlx/releases/download/v0.1.1/Kimodo-MLX-0.1.1-SOMA-RP-Foot-Lock.mp4) · [Watch ArdyRep](https://github.com/ch1ppyone/kimodo-mlx/releases/download/v0.1.1/Kimodo-MLX-0.1.1-ArdyRep-Foot-Lock.mp4) · [Try the Blender extension](../../docs/BLENDER.md) · [Per-foot data and prompts](sliding.json)

Across ten clips, the mean horizontal speed of markers in predicted contact fell from **4.93 to 2.27 cm/s** with optional Foot Lock. Each clip contributes equally. The existing native solver reached **3.38 cm/s** on the same inputs. These are measurements of postprocessing on one Mac. The [inference agreement study](../STUDY.md) uses uncorrected motion.

The two 20-second videos draw the measured SOMA skeletons directly, with original motion on the left and Foot Lock on the right. Markers show predicted contact. The speed graph helps locate changes too small to see at full-body scale. Each video covers walking, steady running, running to a stop, jumping and dancing in that order.

## Results

Cells show **mean / 95th percentile** in cm/s. A pair is one marker in contact at both ends of a 1/30-second interval. A lower value means less horizontal motion under that mask.

| Checkpoint | Motion | Pairs | Original | Native correction | Foot Lock |
|:--|:--|--:|--:|--:|--:|
| SOMA RP | Walk | 349 | 4.30 / 11.29 | 3.15 / 9.72 | 2.41 / 9.64 |
| SOMA RP | Run | 157 | 5.38 / 23.40 | 3.14 / 9.98 | 2.67 / 14.20 |
| SOMA RP | Stop | 360 | 4.09 / 8.71 | 2.56 / 7.14 | 1.25 / 7.34 |
| SOMA RP | Jump | 159 | 5.78 / 18.80 | 3.19 / 8.79 | 2.80 / 15.27 |
| SOMA RP | Dance | 402 | 4.60 / 11.58 | 4.77 / 18.64 | 2.75 / 9.38 |
| ArdyRep | Walk | 342 | 4.35 / 9.42 | 3.05 / 10.50 | 2.12 / 8.66 |
| ArdyRep | Run | 165 | 8.21 / 23.63 | 4.12 / 15.58 | 4.02 / 16.16 |
| ArdyRep | Stop | 304 | 4.43 / 12.72 | 3.12 / 10.85 | 1.27 / 6.69 |
| ArdyRep | Jump | 206 | 4.39 / 10.83 | 2.21 / 6.63 | 1.80 / 10.09 |
| ArdyRep | Dance | 457 | 3.77 / 10.35 | 4.51 / 18.23 | 1.64 / 5.16 |

Foot Lock lowered mean speed in all ten clips, a **53.9%** reduction in the average of clip means. The native solver had lower P95 speeds in five cases, including all four runs and jumps. It increased mean speed on both dances. On the ArdyRep jump, Foot Lock reduced the mean from 4.39 to 1.80 cm/s while the P95 remained at 10.09 cm/s. Inspect takeoff and landing even when the average improves.

## Protocol

- **Inputs.** Apple M4 Max, 48 GiB. Both Kimodo 1.2 checkpoints, one seed per action, BF16 text, FP32 motion, no constraints. Eight clips match the [gallery manifest](../pure_demo.json). The gallery's `run` prompt ends in a stop. Here it is `stop`. A separate steady run uses seed 42, four seconds and 40 steps.
- **Pairs.** For each foot, Kimodo predicts ankle and toe contact. The decoded SOMA77 clip assigns the toe flag to both toe base and toe end. We keep all six marker tracks. For each valid pair compute `3000 × sqrt(Δx² + Δz²)` from positions in metres. Pool marker intervals within a clip, then average the ten clip means. There are 2,901 valid pairs in 1,200 source frames. Missing pairs give an unavailable reading. JSON peak frames are zero-based interval endpoints.
- **Comparisons.** Process each original independently with NVIDIA MotionCorrection and with [soft Foot Lock](../../docs/BLENDER.md#postprocessing). Reuse the original contact mask for both. The new pass preserves the root trajectory. Its largest measured ankle displacement was 27.43 mm, with a maximum vertical change of 1.32 mm across the test set.
- **Limits.** Toe roll counts as motion. The contact mask comes from the model and can be wrong. The metric excludes swing phases and cannot assess balance, floor penetration, collisions or visual quality. This small set tests the workflow and leaves generalization to other prompts and rigs open.

## Blender checks

[Blender 5.3.0 import results](roundtrip.json) cover both versions of every clip at 30 fps and four additional scene rates (24, 23.976, 29.97 and 60). At each sample time we compare all 77 world-space joint heads against the decoded pose. The largest distance was **0.0126 mm or less**. The largest difference between a reported and a remeasured mean speed was below **0.0004 cm/s**.

The [Rigify Basic Human probe](rigify.json) transferred 23 FK bones on both 150-frame walks. The target-to-source leg ratio was 1.1582 and the maximum orientation discrepancy was below 0.00006°. This tests the mapping and scaled hip travel on a metarig. Generated controls, skin deformation and contact quality on other characters need separate validation.

## Reproduce

Use the [source checkout](../../README.md#install-from-source) with both checkpoints, the [native solver](../../docs/USAGE.md) for the third baseline, FFmpeg and Blender 5.3 with Rigify available. Run from the repository root. Set `blender` to the Blender executable on your system.

~~~sh
bash scripts/build_correction.sh
python scripts/pure_demo.py --out outputs/pure-demo --check
python scripts/blender_study.py
python scripts/compare_feet.py outputs/blender
mkdir -p dist
blender --command extension build --source-dir blender/kimodo_bvh --output-dir dist
blender --background --factory-startup --python-exit-code 1 --python scripts/check_blender.py -- "$PWD/outputs/blender" "$PWD/dist/kimodo_bvh-0.1.1.zip"
blender --background --factory-startup --python-exit-code 1 --python scripts/probe_rigify.py -- "$PWD/outputs/blender"
~~~

The scripts write motion files, both videos and JSON reports to `outputs/blender`. The standalone Blender sample and the new CLI export work without building the native solver.
