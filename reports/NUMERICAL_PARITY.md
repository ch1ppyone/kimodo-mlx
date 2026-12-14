# Numerical comparison with NVIDIA Kimodo

This report traces individual examples. See the [50-prompt comparison](STUDY.md) for distributions, extreme cases and the effect of text precision across both checkpoints.

## Reference and scope

The reference runs NVIDIA Kimodo revision `e1c219c` on PyTorch CPU. The port runs MLX 0.32.5 on an Apple M4 Max GPU. [reference_motion.py](../scripts/reference_motion.py) creates a NumPy float32 noise array with seed 42, then stores it alongside the PyTorch outputs in an NPZ. [parity.py](../scripts/parity.py) reuses the exact values. The shared path starts at XZ (0, 0) and ends at (0.12, 0.65) metres. Initial heading is zero and both classifier-free guidance weights are 2.

The checks cover the first layer, both stages, guided prediction, each DDIM step, local and world rotations and joint coordinates. The scripts recreate the fixtures under `outputs/`.

## Acceptance criteria

The thresholds target short FP32 runs. Per-operation rounding near 10⁻⁷ accumulates across products of width up to 4,096. Under weak correlation, rounding error typically scales with the square root of the width.

| Quantity | Target |
|:--|:--|
| Normalized block output | RMSE < 10⁻⁵ |
| Mean joint and pelvis distances | Each < 1 mm, about 0.1% of a one-metre limb |
| Rotation matrices | RMSE < 0.001 |
| Known features | MAE < 10⁻⁵ with identical masks |
| Numerical validity | All values finite |

These criteria apply to the tested inputs. Other prompts and sequence lengths may behave differently.

## 24 frames, six steps, no text

[All measurements](parity.json)

Joint error is the Euclidean distance in millimetres averaged over frames and joints. The maximum spans all frame-joint pairs. Component-wise mean absolute error measures a different quantity.

| Model | Joint mean | Joint max | Pelvis mean | Joint mean after correction |
|:--|--:|--:|--:|--:|
|SOMA RP|0.001847|0.011228|0.001320|0.001975|
|ArdyRep|0.000876|0.003278|0.000629|0.000957|

The correction check compares the NVIDIA wrapper and the new wrapper around the same ARM extension. The original x86 build remains untested. Masks matched for `root2d`, `fullbody` and `right-hand`. Pose and hand comparisons use only known features after converting matrices back to axis-angle form.

## Constraint tracking

[Raw measurements](constraints.json)

The test uses 90 frames, 30 steps, seed 42 and no text. Conditions occur at frames 0, 45 and 89. A separate seed-13 run supplied pose and limb targets. The path comes from [path.json](../examples/path.json). Path error measures actual pelvis XZ against target waypoints. The smoothed root and pelvis can differ in SOMA RP. Full-pose error averages 3D distance over 77 joints. Limb errors measure the selected hand or foot. All values are centimetres.

| Target | SOMA RP before | After | ArdyRep before | After |
|:--|--:|--:|--:|--:|
|Path|3.72|3.75|2.31|2.07|
|Full pose|2.16|<0.001|1.93|<0.001|
|Left hand|2.63|0.98|2.91|<0.001|
|Right hand|1.98|0.98|2.65|<0.001|
|Left foot|0.70|0.98|1.43|<0.001|
|Right foot|0.42|0.98|0.51|0.16|
|Right hand and left foot|1.43|0.98|1.69|<0.001|

Correction allows a 4 cm root tolerance and accounts for contacts. An individual joint can move further from its target. Keep the correction setting identical when comparing implementations.

## Independent text encoding

[Encoder outputs](text.json) · [Conditions, diffusion steps and geometry](parity-text.json)

The CPU reference runs NVIDIA's LLM2Vec and LlamaBiModel with PEFT in an isolated environment. Both paths use the same BF16 base with MNTP already merged. The reference loads the supervised McGill adapter separately. The experiment checks preprocessing and inference. Reproducing the MNTP merge independently remains open.

Each phrase is processed alone, without batch padding or a causal mask. The final token participates in mean pooling. The output has no explicit L2 normalization.

| Prompt | Total / pooled tokens | Cosine vs PyTorch | Embedding RMSE |
|:--|--:|--:|--:|
|Walk|12 / 7|0.999971|0.015789|
|Right-hand wave|13 / 8|0.999973|0.015053|

Token IDs and pooled counts matched exactly. The JSON includes errors for layers 0, 15 and 31. A cosine threshold of 0.99 permits an angle of about 8.1°. This is a coarse directional check for BF16, whose relative spacing near one is about 0.78%. Cosine similarity leaves scale unconstrained, so the motion comparison measures joint positions separately.

The walking prompt uses 60 frames and 10 steps. Both pairs use the same saved noise and two-point path with correction off. Distances are in millimetres.

| Text input | Model | Mean joint | Max joint | Mean pelvis | Local rotation RMSE |
|:--|:--|--:|--:|--:|--:|
|Shared MLX vector|SOMA RP|0.001872|0.010896|0.001421|0.00000120|
|Shared MLX vector|ArdyRep|0.002381|0.014681|0.001944|0.00000105|
|Independent encoders|SOMA RP|0.7561|1.6404|0.6393|0.0001614|
|Independent encoders|ArdyRep|1.6272|2.9964|1.6406|0.0001216|

Both motion models met the 1 mm target with shared text. With independent text passes, ArdyRep **exceeded the target** for joints and pelvis. Holding the MLX motion model fixed and changing only the text vector shifted joints by 0.7562 mm and 1.6275 mm on average. This accounts for almost all the discrepancy in this case. The `end_to_end` entries contain the independent results. The automated thresholds in `scripts/parity.py` apply to isolated FP32 motion inference.

In a separate 90-frame, 30-step test, only the text changed while noise stayed fixed within each model. Final XZ pelvis displacement was 4.797 m and 4.640 m for walking, then 0.017 m and 0.015 m for waving. During the wave the right hand reached 1.623 m and 1.610 m. These two examples demonstrate prompt sensitivity on the tested inputs. They provide no aggregate quality score.

## Five-second CLI walk

[Raw measurements](walk.json)

The prompt was “A person walks forward naturally.” The test used 150 frames, 50 steps and seed 42 with no path or correction. NVIDIA's public generator received the saved outputs of the actual encoders. Its random draw was replaced with the exact noise matrix used by MLX. The SOMA RP arrays from the separately installed wheel and the source checkout matched element by element.

| Model | Shared text mean (mm) | Independent text mean / max (mm) | Independent pelvis mean (mm) | Contact disagreements |
|:--|--:|--:|--:|--:|
|SOMA RP|0.00652|0.408 / 1.549|0.413|0|
|ArdyRep|0.00492|1.706 / 2.721|1.739|0|

ArdyRep again exceeds 1 mm with independent text passes. This case also removes the path waypoints used in the 60-frame check, so the step count alone cannot explain the difference.

## Optional FP32 text arithmetic

[Raw measurements](encoder-fp32-parity.json) · [Commands](../docs/REPRODUCE.md#independent-fp32-text-passes)

The shared-vector checks above isolate the denoiser and decoder from text differences. For a second experiment, MLX and PyTorch independently encoded the same prompts with FP32 arithmetic. Both used the premerged BF16 base and the supervised adapter. Promoting a tensor changes the precision of subsequent arithmetic. It cannot recover bits absent from the source weights.

| Mean joint distance | SOMA RP | ArdyRep |
|:--|--:|--:|
| 60 frames with a path, 10 steps, BF16 text | 0.7561 mm | 1.6272 mm |
| Same path, FP32 text | 0.00288 mm | 0.00189 mm |
| 150 frames without a path, 50 steps, BF16 text | 0.40784 mm | 1.70632 mm |
| Same walk, FP32 text | 0.00547 mm | 0.00374 mm |

Both FP32 checks meet the mean joint and pelvis targets. The two independent encoders differ by 3.92 × 10⁻⁶ RMSE for the walk embedding and 3.81 × 10⁻⁶ for the wave. Only the walk was used to generate motion for these two comparisons. This result is consistent with sensitivity to rounding in the text path. It does not isolate a single failing operator. The original BF16 setting and motion fingerprints remain the default.
