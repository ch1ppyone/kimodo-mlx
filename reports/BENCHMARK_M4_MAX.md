# Kimodo 1.2 on Apple M4 Max

This earlier timing baseline predates the new GGUF loader. See the [50-prompt comparison](STUDY.md) for updated memory measurements and motion timing by duration.

12 December 2026 · [System](diagnose.json) · [SOMA RP](standard.json) · [ArdyRep](ardy.json) · [Motion only](motion-only.json) · [Reproduce](../docs/REPRODUCE.md)

These runs used a MacBook Pro with 48 GiB of unified memory, macOS 27.2.1, arm64 Python 3.12.11, MLX 0.32.5 and Metal. Model files were on an external drive. GB denotes 10⁹ bytes and GiB denotes 2³⁰ bytes. The sample covers one computer under normal system load, with no control over filesystem caching.

## Paired first and repeat requests

[20 pairs of raw measurements](repeated.json) · [Command](../docs/REPRODUCE.md#repeated-timings-and-report-comparison)

Every request generated the same 150-frame walk with 30 steps, seed 42, batch size 1, FP32 motion, BF16 text and correction disabled. Each fresh process ran one first call and one repeat. The two checkpoints alternated order across ten trials. The repeat reused the prompt embedding. The timer includes MLX synchronization. The first measurement includes setup and diagnostics. Neither time includes interpreter startup, serialization or rendering.

| Model | First median | First P95 | Repeat median | Repeat P95 |
|:--|--:|--:|--:|--:|
| SOMA RP | 18.308 s | 20.517 s | 1.247 s | 1.268 s |
| ArdyRep | 18.456 s | 19.362 s | 1.248 s | 1.274 s |

The nearest-rank P95 of ten values is the largest observation. The raw log records the package version at measurement time, before the RC2 version update. The historical measurements below used a different first workload and fewer repeats.

## Time to first result

Each model ran in a new CLI process. The timer starts before importing `Pipeline` in the benchmark and stops when the first clip is decoded in memory. It excludes interpreter startup, argument parsing, file writes and video rendering. The OS file cache was left intact. The first request generated a one-second walk with 30 frames, 30 steps, seed 42, FP32 motion, BF16 text and correction off. All times are in seconds.

| Model | Motion and rig | Encoder | Total setup | Text | Diffusion | Geometry | First result |
|:--|--:|--:|--:|--:|--:|--:|--:|
|SOMA RP|0.502|19.487|20.212|1.799|0.871|0.0010|22.883|
|ArdyRep|1.237|17.617|19.286|0.890|0.701|0.0013|20.879|

Loading includes integrity checks and weight materialization. Setup also includes imports and diagnostics. Keep a `Pipeline` instance resident to avoid loading weights for every request. To reuse a `TextEncoder` across motion models, pass the instance as `encoder`. Encoding new text and retrieving cached embeddings have different costs.

## Warm requests

Each combination of frame count and batch size ran three times in the same process. The table averages calls two and three, with a separate mean for throughput. Two-clip batches pair a walk with a wave. Cached text preparation averaged 0.04–0.12 ms across rows. The total includes constraint preparation and decoding. Throughput counts generated frames across the batch per second of computation. Playback stays at 30 Hz.

| Model | Frames × clips | Diffusion (s) | Geometry (ms) | Total (s) | Frames/s |
|:--|--:|--:|--:|--:|--:|
|SOMA RP|30 × 1|0.742|0.90|0.743|40.4|
|SOMA RP|30 × 2|1.214|1.67|1.216|49.3|
|SOMA RP|90 × 1|1.161|2.47|1.163|77.4|
|SOMA RP|90 × 2|2.088|3.87|2.092|86.1|
|SOMA RP|150 × 1|1.463|2.47|1.466|102.5|
|SOMA RP|150 × 2|3.112|5.27|3.117|96.3|
|ArdyRep|30 × 1|0.668|0.92|0.669|44.9|
|ArdyRep|30 × 2|1.096|1.77|1.098|54.6|
|ArdyRep|90 × 1|0.978|1.58|0.979|91.9|
|ArdyRep|90 × 2|1.769|2.86|1.772|101.6|
|ArdyRep|150 × 1|1.298|2.28|1.301|115.3|
|ArdyRep|150 × 2|2.575|6.37|2.582|116.2|

For SOMA RP, batching improved throughput by about 22% at 30 frames and reduced it by about 6% at 150 frames. Diffusion processes both clips together. The encoder processes distinct prompts sequentially. Run-to-run variation may contribute to the difference between checkpoints.

Across 18 calls per model, active MLX arrays occupied about 16.315 GB after generation, varying by less than 0.001 GB. The allocator cache grew from 0.324 to 3.80 GB as shapes increased. Peak active MLX memory reached 17.590 GB. Peak macOS RSS was 13.09 GB for SOMA RP and 21.89 GB for ArdyRep. These measures account for shared memory differently and should not be added together. The short run leaves long-session memory growth untested.

## Motion precision and compilation

[With text](precision-text.json) · [Without text](precision.json)

The sampling test used a saved walking embedding, [path constraints](../examples/path.json), shared initial noise, 90 frames and 30 steps. Times are medians of three sampling calls. Distances compare joint positions after forward kinematics with correction off. Compiled mode applied `mx.compile` to the transformer block. Peak memory excludes the encoder. Competing system and disk activity affected the earlier text-free runs, so compare timings within the same series.

| Precision | SOMA RP (s) | Mean / max (mm) | ArdyRep (s) | Mean / max (mm) | Peak (GB) |
|:--|--:|--:|--:|--:|--:|
|FP32|0.974|0 / 0|0.979|0 / 0|1.64|
|Mixed FP16|0.917|2.08 / 7.39|0.948|4.59 / 15.45|0.98|
|Mixed BF16|0.988|13.82 / 56.35|0.948|14.35 / 53.72|0.98|
|FP32 compiled|0.954|0 / 0|0.948|0 / 0|1.87|

Mixed FP16 delivered speed ratios of 1.062× and 1.034×. The attention product QKᵀ could overflow in FP16 before softmax. Sensitive operations and integration therefore remain in FP32. The 2–3% timing difference with compilation came with a higher memory peak and needs more trials.

The implementation evaluates weights, embeddings and each diffusion step with `mx.eval` and uses `mx.synchronize` at timing boundaries. This bounds the deferred graph. It casts weights at load time, reuses position data and statistics and moves to CPU geometry after the loop. These experiments include no speed comparison with NVIDIA GPUs or PyTorch.

## Text encoder quantization

[BF16](encoder-bf16.json) · [INT8](encoder-int8.json) · [INT4](encoder-int4.json)

Each precision ran in a fresh process. Paired values refer to walking and waving, in that order. Each encoding time measures one previously unseen string. The combined peak includes the FP32 SOMA RP model at 90 frames and 30 steps. Sizes are decimal GB.

| Encoder | File | Text peak | Combined peak | Load (s) | Encode (s) | Cosine vs BF16 | Mean drift (mm) | Max (mm) |
|:--|--:|--:|--:|--:|:--|:--|:--|:--|
|BF16|15.178|15.213|16.813|18.29|1.872 / 0.178|1 / 1|0 / 0|0 / 0|
|INT8|8.635|8.692|10.270|9.34|0.118 / 0.046|0.999865 / 0.999871|26.06 / 5.28|59.79 / 31.19|
|INT4|5.145|5.208|6.780|5.62|0.111 / 0.031|0.984969 / 0.985487|76.58 / 7.50|302.45 / 40.04|

INT8 and INT4 reduce file size by about 43% and 66%. Kernel startup and caching affect individual timings. The sample is too small to estimate general speedups. Both modes are experimental. Use BF16 for the reference trajectory.

## Motion network quantization

[Raw measurements](motion-quantization.json)

The separate research script quantizes 128 attention and feed-forward matrices in 32 blocks. Input and output layers, biases and activations remain FP32. Measurements start after packing in memory. Startup still requires the original FP32 weights. This test uses the same inputs as the precision comparison.

| Precision | Weight arrays (GB) | SOMA RP median (s) | Mean / max (mm) | ArdyRep median (s) | Mean / max (mm) |
|:--|--:|--:|--:|--:|--:|
|FP32|1.133|0.981|0 / 0|0.987|0 / 0|
|INT8|0.361|1.164|6.04 / 10.45|1.105|7.79 / 17.41|
|INT4|0.227|1.118|93.04 / 262.66|1.101|181.84 / 440.59|

Both quantized variants took longer than FP32. INT4 also produced large motion drift. Motion network quantization remains confined to the research script.

## Memory planning

Only the 48 GiB configuration was measured. Other rows estimate capacity from MLX peaks for one 90-frame SOMA RP clip, approximately 15.7 GiB with BF16, 9.6 GiB with INT8 and 6.3 GiB with INT4. Allow additional memory for the OS, file cache, decoding, batches and other applications. Estimates assume quantized files already exist. Swap-free operation on smaller systems remains unverified.

| Unified memory | Planning guidance |
|--:|:--|
| 16 GiB | BF16 leaves little headroom. Try INT4 with short individual clips. INT8 may fit under low background load. |
| 24 GiB | Start with INT8. Check memory pressure before trying short BF16 clips. |
| 32 GiB | A single BF16 clip appears feasible. Running an editor alongside it needs testing. |
| 48 GiB | Tested with BF16, batches of two and individual clips up to 300 frames. |
| 64 GiB | Likely additional room for the host application and larger batches. The upper limit is unknown. |
