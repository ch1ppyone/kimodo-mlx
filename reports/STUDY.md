# Kimodo MLX on 50 prompts

12 December 2026 · Apple M4 Max, 48 GiB · MLX 0.32.5 on Metal · NVIDIA Kimodo at [e1c219c](https://github.com/nv-tlabs/kimodo/tree/e1c219c99b4b94ba48be1fb6a1cbc64ecee4c954) on PyTorch 2.15.0 CPU, eight threads

With a shared text vector, both the mean joint distance and mean pelvis distance to NVIDIA PyTorch stayed below 1 mm in **100/100** cases. With separate text encoding, **26/100** passed at the default BF16 precision and **100/100** passed with FP32 arithmetic in both encoders.

![Per-clip mean joint distances on a log scale across both checkpoints and three text settings](study-overview.svg)

[Protocol and commands](../docs/REPRODUCE.md#fifty-prompt-comparison) · [Prompts](../benchmarks/prompts.json) · [Summary](study.json) · [SOMA RP cases](study-soma-rp-v1.2.json) · [ArdyRep cases](study-soma-rp-ardyrep-v1.2.json)

## Where the implementations diverge

We compute the Euclidean distance in world coordinates for each of the 77 joints in each frame, then average per clip. The root metric averages the pelvis distances across frames. No root alignment or temporal warping is applied. Every clip has equal weight in the distribution. P95 is the 48th sorted value out of 50. All distances in the table are millimetres. A pass requires both clip means to be strictly below 1 mm.

| Checkpoint | Text | Joint median | Joint P95 | Joint max | Pelvis median | Pass |
|:--|:--|--:|--:|--:|--:|--:|
| SOMA RP | Shared vector | 0.0051 | 0.0465 | 0.0627 | 0.0037 | 50/50 |
| ArdyRep | Shared vector | 0.0090 | 0.0447 | 0.1578 | 0.0086 | 50/50 |
| SOMA RP | BF16 · default | 2.2529 | 14.7172 | 71.6069 | 1.3135 | 13/50 |
| ArdyRep | BF16 · default | 2.3366 | 22.9331 | 51.2192 | 0.9642 | 13/50 |
| SOMA RP | FP32 | 0.0055 | 0.0488 | 0.0564 | 0.0042 | 50/50 |
| ArdyRep | FP32 | 0.0089 | 0.0426 | 0.1592 | 0.0084 | 50/50 |

- **Shared vector.** PyTorch encodes each prompt once. MLX receives the same 4,096 values. This isolates differences in motion sampling and decoding.
- **Independent BF16.** Both sides verify the same token IDs and pooling counts. Each computes its own embedding. The largest mean joint distances occurred on a running leap for SOMA RP (case 44, 71.61 mm) and alternating walking and jogging for ArdyRep (case 9, 51.22 mm). Mean pelvis distances were 70.57 and 48.72 mm respectively, so a change in the path contributes to the difference.
- **Independent FP32.** Both sides promote the same premerged BF16 base for encoder arithmetic. This cannot recover precision lost when storing the weights. Ten stratified prompts ran first, then the remaining 40. The table includes all 50.

The separation between these tests shows how small differences in text conditioning can change an entire trajectory. The comparison does not isolate a particular rounding operation. For close numerical comparisons use FP32 on **both** sides or share a vector. To reproduce the [gallery](../docs/GALLERY.md), keep the default BF16 setting and the original seeds and step counts.

## Motion latency

| Checkpoint | MLX Metal median | PyTorch CPU median | Median paired CPU / Metal time |
|:--|--:|--:|--:|
| SOMA RP | 0.602 s | 2.525 s | 4.20× |
| ArdyRep | 0.608 s | 2.460 s | 4.07× |

Each pair uses a shared vector, identical initial noise, 15 diffusion steps and one clip. Timing includes sampling and SOMA decoding. MLX completes pending work before the timer stops. Model loading, text encoding, file writes and rendering are excluded. Ratios are computed per pair before taking the median. These numbers compare two different devices on one computer. They do not predict performance on another Mac or compare MLX with PyTorch MPS. See [times by frame count](study.json) and the [earlier first and repeated requests](BENCHMARK_M4_MAX.md).

## Memory and the cost of a new prompt

| Text | Resident GiB | Streamed GiB | New text, resident | New text, streamed |
|:--|--:|--:|--:|--:|
| BF16 | 16.50 | 2.21 | 0.253 s | 1.045 s |
| FP32 | 15.42 | 2.25 | 0.394 s | 1.199 s |
| INT8 | 9.29 | 1.75 | 0.074 s | 0.579 s |
| INT4 | 6.05 | 1.52 | 0.058 s | 0.351 s |

A separate run used 90 frames, 30 steps and seed 42. Each format ran in two fresh processes, one per loading method. For each checkpoint we cleared the prompt cache and requested a walk, the same walk and a wave. Times are medians over four uncached encoder calls per method and format, with setup excluded. Every streamed embedding and motion fingerprint matched its resident pair across all 24 calls.

The first two columns are peak process resident set size (RSS) over the complete run, including setup. All 12 pairs of hashes for BF16 and FP32 also matched across the two versions of the resident loader. The previous loader reached 28.44 GiB in BF16. Reading tensors into short-lived buffers reduced that peak to 16.50 GiB. Reading only the requested token rows and one encoder block at a time reduced it to 2.21 GiB. The OS may cache file pages. MLX allocator statistics overlap process memory and must be read separately. These values do not establish minimum RAM requirements. Storage speed and file caching affect the streamed times.

After setup, try `kimodo-mlx demo --stream-encoder` or `kimodo-mlx demo --stream-encoder --encoder fp32`. The cache still reuses embeddings for repeated prompts. For many distinct prompts on a machine with enough memory, resident loading avoids repeated reads.

[Memory measurements and hashes](stream-memory.json) · [Previous GGUF loader](gguf-load-before.json) · [Measurement code](../benchmarks/memory.py)

## Quantized text on MLX

Here the reference changes to **MLX BF16**. Only the text encoder format varies. The table reports the distribution of mean joint distances in millimetres across 50 matched clips per checkpoint.

| Checkpoint | Text | Median | P95 | Maximum | Worst case ID |
|:--|:--|--:|--:|--:|--:|
| SOMA RP | INT8 | 4.90 | 30.01 | 36.83 | 46 |
| ArdyRep | INT8 | 4.39 | 51.57 | 86.25 | 42 |
| SOMA RP | INT4 | 44.35 | 363.77 | 718.98 | 46 |
| ArdyRep | INT4 | 35.97 | 513.65 | 1413.51 | 44 |

INT4 changed the ArdyRep running leap by over a metre on average. A fixed seed does not preserve the path when text conditioning changes. For a lower memory peak with the original precision, use streaming first.

## Foot motion and floor clearance

| Checkpoint | BF16 runtime | Eligible clips | Median slide, cm/s | Frames below −1 cm |
|:--|:--|--:|--:|--:|
| SOMA RP | MLX | 48/50 | 1.60 | 62 / 6,000 |
| SOMA RP | PyTorch | 48/50 | 1.60 | 62 / 6,000 |
| ArdyRep | MLX | 48/50 | 1.86 | 81 / 6,000 |
| ArdyRep | PyTorch | 48/50 | 1.84 | 82 / 6,000 |

Within each clip we average horizontal speed over all site and frame pairs with predicted contact in both adjacent frames. The six sites are the foot, toe base and toe tip on each side. Clips with no eligible pairs are excluded from the slide median. The floor count includes every frame where any of the 77 joints is more than 1 cm below Y = 0. These measurements use predicted contacts and joint centres. They cannot detect surface intersections or verify a rigged mesh.

## Scope and reproducibility

The set contains ten English prompts each for locomotion, gestures, balance, turns and dynamics. Each group uses 60, 90, 120, 150 and 180 frames twice at 30 Hz. Seed = 42 + zero-based case ID. The generator draws one float32 noise array per case and layout (369 or 366 features). The MLX run reads the exact array saved by PyTorch. Motion inference uses FP32, batch size one, no constraints and no correction.

This is a custom numerical study on one Mac with one seed per prompt. It has no ground-truth labels for realism or prompt alignment. It covers neither the full NVIDIA evaluation nor an independent merge of the original Meta shards. The [single walk](NUMERICAL_PARITY.md) and demo GIFs use different sampling settings.

Run `python benchmarks/check_study.py` in the installed environment to check the stored inputs, summaries and paired hashes without weights. [Reproduce the full run](../docs/REPRODUCE.md#fifty-prompt-comparison) to generate an offline 3D comparison viewer and a four-page PDF. The viewer embeds generated motion and stays local.
