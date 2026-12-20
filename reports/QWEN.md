# Kimodo MLX with Qwen3 on Apple Silicon

20 December 2026 · Kimodo MLX 0.2.0 preview · Apple M4 Max · 48 GiB · macOS 27.3 · Python 3.12.11 · MLX 0.32.5

[Ubaada](https://github.com/ubaada/kimodo-qwen-adapter) trained the [LoRA and projector](https://huggingface.co/ubaada/kimodo-qwen3-0.6b-adapter). Kimodo MLX provides native inference, integration, optimization and measurements. See [terms](../ATTRIBUTION.md), [usage](../docs/USAGE.md) and [reproduction](../docs/REPRODUCE.md#native-qwen-validation).

**Default.** Keep Llama BF16 for compatibility and the highest top-1 retrieval score in this sample. Its streaming mode reproduced the same arrays. Qwen BF16 with FP32 motion is the starting point for installations without Llama. Qwen INT8 reduces memory further but can change individual motions.

**Low-memory experiment.** Streaming BF16 Qwen, INT8 projection and INT8 Kimodo with FP32 arithmetic stayed below one decimal GB of peak process footprint in three separate short runs. On 64 descriptions this configuration averaged 17.12 mm from Qwen BF16 with 99.70% contact agreement. Larger batches, longer clips and other machines can exceed this budget.

```sh
kimodo-mlx demo --text-encoder qwen --stream-encoder --adapter-bits 8 --motion-bits 8
```

## Memory and time

The [short runs](qwen/short.json) used one new process per mode, one encoder, two sequential motion models and three calls per model. The walk, cached walk and right-hand wave used 90 frames, 30 steps and seed 42 without postprocessing. All cached repeats matched byte for byte. Arrays were checked for nonfinite values. File cache state was uncontrolled. The two checkpoints share a text encoder, with the prompt cache cleared before each checkpoint.

Units are decimal GB. RSS comes from getrusage. MLX peak covers active allocations over the process. MLX active is a snapshot after the first clip. Footprint is macOS peak memory footprint from /usr/bin/time -l. These measurements overlap and have different accounting rules. A comparison with discrete NVIDIA VRAM requires separate instrumentation. Disk counts original weight files for the text stack and SOMA RP. ArdyRep and auxiliary metadata are excluded. In-memory packing leaves the original files unchanged.

All modes except the two Llama rows use Qwen. Q is text weight precision, A is projector precision, M is Kimodo weight precision, G is group size (default 64). A trailing FP16 or BF16 after M specifies motion arithmetic, otherwise FP32. Unpacked projector layers use FP32.

| Mode | Peak RSS | MLX peak | MLX active | Footprint | Disk |
|:--|--:|--:|--:|--:|--:|
| Llama BF16 | 4.471 | 16.813 | 16.315 | 18.441 | 16.311 |
| Llama BF16 stream | 2.380 | 2.020 | 1.137 | 3.036 | 16.311 |
| BF16 | 1.423 | 2.575 | 2.077 | 2.989 | 2.395 |
| FP16 | 1.414 | 2.575 | 2.077 | 2.984 | 2.395 |
| Q8 | 1.460 | 2.162 | 1.664 | 2.540 | 2.395 |
| Q4 | 1.414 | 1.942 | 1.444 | 2.348 | 2.395 |
| Q8 M8 | 0.416 | 1.046 | 0.893 | 1.445 | 2.395 |
| Q4 M4 | 0.349 | 0.692 | 0.538 | 1.081 | 2.395 |
| Q4 A8 | 1.415 | 1.899 | 1.402 | 2.284 | 2.395 |
| Q4 A4 | 1.414 | 1.892 | 1.395 | 2.327 | 2.395 |
| Q4 M4 G32 | 0.367 | 0.753 | 0.599 | 1.168 | 2.395 |
| Q4 M4 G128 | 0.358 | 0.662 | 0.508 | 1.068 | 2.395 |
| Q4 A8 M4 | 0.348 | 0.649 | 0.496 | 1.037 | 2.395 |
| Q4 M8 | 0.367 | 0.826 | 0.672 | 1.241 | 2.395 |
| Q8 M4 | 0.414 | 0.912 | 0.758 | 1.318 | 2.395 |
| Q8 M8 G32 | 0.427 | 1.107 | 0.954 | 1.525 | 2.395 |
| Q4 A8 M4 FP16 | 0.346 | 0.601 | 0.447 | 1.081 | 2.395 |
| Q4 A8 M8 FP16 | 0.342 | 0.735 | 0.582 | 1.212 | 2.395 |
| Q4 A8 M4 BF16 | 0.339 | 0.601 | 0.447 | 1.074 | 2.395 |
| BF16 stream M8 | 0.383 | 0.618 | 0.465 | 0.999 | 2.395 |
| BF16 stream A8 M8 | 0.399 | 0.576 | 0.423 | 0.957 | 2.395 |
| BF16 stream A8 M8 FP16 | 0.348 | 0.527 | 0.374 | 0.931 | 2.395 |
| BF16 stream A8 M8 BF16 | 0.346 | 0.527 | 0.374 | 0.930 | 2.395 |
| Q8 M8 G128 | 0.426 | 1.016 | 0.862 | 1.434 | 2.395 |

The historical BF16 RSS was 16.50 and 2.21 GiB for resident and streamed Llama. Re-running the unmodified memory.py measured 12.22 and 2.23 GiB. The new short series measured 4.16 and 2.22 GiB. Resident MLX peak stayed at 16.81 GB in both new runs. The cause of the RSS spread is unresolved. All six motion and embedding pairs matched the earlier hashes in each mode.

Three fresh processes per setting gave these macOS peak footprints in GB. All six output hashes per setting matched across runs.

| Mode | 1 | 2 | 3 |
|:--|--:|--:|--:|
| BF16 stream A8 M8 | 0.957 | 0.950 | 0.951 |
| Q8 M8 | 1.445 | 1.502 | 1.517 |
| Q4 M4 | 1.081 | 1.131 | 1.152 |

The [replications](qwen/replication.json) also include the original streaming implementation before clearing temporary MLX buffers around uncached encoding. Its BF16 stream A8 M8 footprint was 1.016 GB. Releasing these buffers preserved every motion hash.

### Seconds per stage

Ready includes process creation, imports, verification and loading. Encoder and motion are components of setup. Streaming defers block reads to text processing. Call covers the first generation, excluding setup. First result includes setup. Repeat uses the cached embedding. Process includes all six calls, the checkpoint switch, writing arrays and exit. MLX stages are synchronized. The primary table contains individual observations. Filesystem caching and system load limit the precision of small differences.

| Mode | Ready | Encoder | Motion | Text | Diffusion | Call | First result | Repeat | Process |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| Llama BF16 | 26.565 | 24.800 | 1.470 | 1.745 | 1.049 | 2.796 | 29.361 | 1.194 | 38.460 |
| Llama BF16 stream | 14.012 | 13.217 | 0.491 | 1.235 | 0.987 | 2.224 | 16.236 | 1.042 | 25.193 |
| BF16 | 2.860 | 1.974 | 0.667 | 0.014 | 0.986 | 1.002 | 3.862 | 0.977 | 9.417 |
| FP16 | 1.515 | 0.809 | 0.490 | 0.018 | 0.988 | 1.008 | 2.523 | 0.971 | 7.923 |
| Q8 | 1.593 | 0.885 | 0.493 | 0.033 | 0.980 | 1.015 | 2.608 | 0.968 | 7.989 |
| Q4 | 1.536 | 0.830 | 0.493 | 0.014 | 0.984 | 1.000 | 2.536 | 1.008 | 8.333 |
| Q8 M8 | 1.765 | 0.866 | 0.664 | 0.014 | 1.268 | 1.284 | 3.050 | 1.213 | 9.590 |
| Q4 M4 | 1.709 | 0.846 | 0.619 | 0.014 | 1.054 | 1.069 | 2.778 | 1.023 | 8.567 |
| Q4 A8 | 1.529 | 0.803 | 0.504 | 0.052 | 0.980 | 1.034 | 2.563 | 0.963 | 8.295 |
| Q4 A4 | 1.563 | 0.835 | 0.502 | 0.053 | 0.982 | 1.037 | 2.600 | 0.968 | 7.949 |
| Q4 M4 G32 | 1.599 | 0.755 | 0.636 | 0.025 | 1.044 | 1.071 | 2.670 | 1.082 | 8.731 |
| Q4 M4 G128 | 1.619 | 0.775 | 0.630 | 0.032 | 1.062 | 1.095 | 2.714 | 1.030 | 8.477 |
| Q4 A8 M4 | 1.575 | 0.757 | 0.600 | 0.007 | 1.254 | 1.263 | 2.837 | 1.232 | 9.001 |
| Q4 M8 | 1.551 | 0.742 | 0.601 | 0.006 | 1.042 | 1.050 | 2.601 | 1.047 | 8.393 |
| Q8 M4 | 1.625 | 0.840 | 0.583 | 0.013 | 1.028 | 1.043 | 2.668 | 1.013 | 8.459 |
| Q8 M8 G32 | 1.612 | 0.763 | 0.644 | 0.025 | 1.054 | 1.081 | 2.693 | 1.030 | 8.486 |
| Q4 A8 M4 FP16 | 1.717 | 0.831 | 0.680 | 0.012 | 1.016 | 1.030 | 2.748 | 0.974 | 8.326 |
| Q4 A8 M8 FP16 | 1.685 | 0.833 | 0.645 | 0.014 | 0.988 | 1.004 | 2.688 | 0.969 | 8.295 |
| Q4 A8 M4 BF16 | 1.672 | 0.818 | 0.642 | 0.013 | 0.997 | 1.012 | 2.684 | 0.985 | 8.292 |
| BF16 stream M8 | 1.410 | 0.589 | 0.597 | 0.188 | 1.038 | 1.227 | 2.638 | 1.031 | 9.688 |
| BF16 stream A8 M8 | 1.429 | 0.603 | 0.607 | 0.221 | 1.043 | 1.266 | 2.694 | 1.031 | 9.057 |
| BF16 stream A8 M8 FP16 | 1.526 | 0.630 | 0.672 | 0.217 | 0.990 | 1.209 | 2.735 | 0.971 | 8.859 |
| BF16 stream A8 M8 BF16 | 1.561 | 0.646 | 0.670 | 0.226 | 1.009 | 1.237 | 2.798 | 0.981 | 8.967 |
| Q8 M8 G128 | 1.606 | 0.776 | 0.627 | 0.035 | 1.067 | 1.104 | 2.710 | 1.012 | 8.447 |

## Numerical parity with Ubaada

The [CPU comparison](qwen/parity.json) ran upstream PyTorch Ubaada and NVIDIA in a separate environment. Token IDs matched for five nonempty prompts covering multilingual input and truncation at 256 tokens. Whitespace returned the same zero vector. Last is the final hidden state, pooled is its L2-normalized vector, vector is the projected output. Each row gives the worst per-prompt value of each metric. Padded compares four individually encoded strings with a variable-length PyTorch batch.

| Type | Stage | Min cosine | MAE | RMSE | Max abs |
|:--|--:|--:|--:|--:|--:|
| FP32 | last | 0.99999999999453 | 1.03157e-05 | 1.31853e-05 | 5.34058e-05 |
| FP32 | pooled | 0.99999999999453 | 8.06331e-08 | 1.03404e-07 | 4.70318e-07 |
| FP32 | vector | 0.99999999999905 | 1.97756e-06 | 2.48658e-06 | 1.06096e-05 |
| FP32 | padded | 0.99999999999901 | 2.05056e-06 | 2.63486e-06 | 1.4782e-05 |
| BF16 | last | 0.99979416764286 | 0.064768 | 0.083192 | 0.4375 |
| BF16 | pooled | 0.99979416760774 | 0.000493192 | 0.000634048 | 0.00418545 |
| BF16 | vector | 0.99996392884046 | 0.0120755 | 0.0151899 | 0.0640696 |
| BF16 | padded | 0.99997355987437 | 0.0105764 | 0.0136625 | 0.0678451 |
| FP16 | last | 0.99999651094224 | 0.00679693 | 0.0088039 | 0.0390625 |
| FP16 | pooled | 0.99999651094556 | 6.38036e-05 | 8.25503e-05 | 0.000352797 |
| FP16 | vector | 0.99999924579573 | 0.00173205 | 0.00218552 | 0.00800443 |
| FP16 | padded | 0.99999962168260 | 0.00125436 | 0.00162623 | 0.00791144 |

The FP32 end-to-end test uses a walking prompt, a shared noise array and two path targets at 90 frames and 30 steps. Native uses MLX text. Shared reuses PyTorch text in both engines. MPJPE averages Euclidean joint distances in world space. Contacts reports the fraction of identical flags.

| FP32 | MPJPE mm | MAE m | RMSE m | Max m | Contacts |
|:--|--:|--:|--:|--:|--:|
| soma-rp-v1.2-native | 0.003878053 | 1.681488e-06 | 2.452817e-06 | 1.513958e-05 | 1 |
| soma-rp-v1.2-shared | 0.002110096 | 9.972453e-07 | 1.437381e-06 | 1.347065e-05 | 1 |
| soma-rp-ardyrep-v1.2-native | 0.002100099 | 9.927525e-07 | 1.539313e-06 | 1.250207e-05 | 1 |
| soma-rp-ardyrep-v1.2-shared | 0.002481072 | 1.215457e-06 | 1.785538e-06 | 1.126528e-05 | 1 |

Across 64 samples with 50 steps, BF16 MLX vs BF16 Ubaada PyTorch averaged 12.78 mm MPJPE with a 4.12 mm median and a worst clip mean of 149.63 mm. Low-precision differences can amplify during denoising.

## 64-caption evaluation

The [upstream README](https://github.com/ubaada/kimodo-qwen-adapter) describes 18 demos and 46 HumanML3D descriptions. The exact mixed list and original teacher cache were unavailable. We reconstructed the first 64 validation descriptions using the released [preparation code](https://github.com/ubaada/kimodo-qwen-adapter/blob/9d78389a1478e1e622adf80adf9448e449cb5973/train/prepare_data.py), HumanML3D val/test captions and shuffle seed 123. The order digest is pinned in benchmarks/qwen64.py. The local BF16 Llama teacher uses LocalAI's premerged MNTP and McGill's supervised adapter. Scoring uses FP16 teacher vectors from raw strings. Native Llama generation uses standard Kimodo prompt normalization.

The original [Ubaada evaluation](https://github.com/ubaada/kimodo-qwen-adapter/blob/9d78389a1478e1e622adf80adf9448e449cb5973/train/evaluate.py) finished on PyTorch CPU with local asset paths. [Reference scores](qwen/reference.json) were 0.7998 and 0.7896 for Llama and Qwen TMR, 67.19% and 57.81% R@1, 0.8884 motion similarity and 246.9 mm cross-encoder MPJPE. The upstream Llama branch uses precomputed raw prompt embeddings. CUDA VRAM is inapplicable on CPU.

The [native runs](qwen/retrieval.json) cover 448 SOMA RP clips, each 120 frames and 50 steps, in groups of 16 with shared CPU PyTorch noise and seeds 42, 58, 74 and 90. NVIDIA TMR measures text-to-motion similarity and motion similarity to local Llama (M2M). R@1 and R@5 measure paired retrieval among 64 candidates. One hit changes R@1 by 1.56 percentage points. Δ values are matched-noise motion differences. A different valid motion can have large MPJPE. No human ground truth or independent preference study was used.

| Mode | TMR | M2M | R@1 % | R@5 % | Δ Qwen mm | Δ Llama mm | Slip | Switch % | Clips |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| Llama BF16 | 0.7992 | 1.0000 | 67.19 | 89.06 | 270.62 | 0.00 | 2.78 | 3.10 | 64 |
| BF16 | 0.7891 | 0.8862 | 57.81 | 89.06 | 0.00 | 270.62 | 2.74 | 3.38 | 64 |
| Q8 | 0.7896 | 0.8861 | 59.38 | 89.06 | 34.75 | 277.89 | 2.74 | 3.47 | 64 |
| Q4 | 0.7835 | 0.8615 | 59.38 | 82.81 | 197.08 | 311.71 | 2.66 | 3.39 | 64 |
| Q8 M8 | 0.7890 | 0.8860 | 56.25 | 89.06 | 40.16 | 278.79 | 2.72 | 3.43 | 64 |
| Q4 M4 | 0.7854 | 0.8435 | 53.12 | 85.94 | 391.25 | 484.12 | 9.49 | 3.60 | 64 |
| BF16 stream A8 M8 | 0.7891 | 0.8863 | 56.25 | 89.06 | 17.12 | 272.12 | 2.73 | 3.39 | 64 |

Slip is the mean of per-clip mean horizontal speeds in cm/s on adjacent frames with contact at both ends, over six foot markers. Clips counts samples with measurable contact. Switch is the fraction of flag transitions. The following distribution uses per-clip MPJPE and contact agreement against Qwen BF16.

| Mode | Median mm | P95 mm | Max mm | Contact agreement % |
|:--|--:|--:|--:|--:|
| Llama BF16 | 156.49 | 780.21 | 1922.10 | 91.6 |
| BF16 | 0.00 | 0.00 | 0.00 | 100.0 |
| Q8 | 9.83 | 152.86 | 684.37 | 98.29 |
| Q4 | 113.63 | 537.61 | 1824.04 | 93.36 |
| Q8 M8 | 21.80 | 139.63 | 628.28 | 98.4 |
| Q4 M4 | 297.94 | 1093.32 | 1498.38 | 89.73 |
| BF16 stream A8 M8 | 12.53 | 39.85 | 48.26 | 99.7 |

Q4 M4 retained a relatively high TMR score while tripling contact slip. Review foot motion before selecting a setting on memory alone.

## Long motion and constraints

The [extended trials](qwen/long.json) include one 300-frame multi-action prompt and a separate 90-frame controlled walk, both 30 steps. The first pair of columns covers slip and isolated one-frame contact reversals in the long clip. The other columns measure mean smooth-root endpoint error at frames 0 and 89 and pose MPJPE at frame 45 against the Llama walk pose, before correction. Each pair shows SOMA RP then ArdyRep. These diagnostics do not establish that every requested action occurred in sequence. Extended and retrieval runs were used for quality only.

| Mode | Slip | Flicker | Path mm | Pose mm |
|:--|--:|--:|--:|--:|
| Llama BF16 | 3.62 · 3.57 | 0 · 0 | 19.29 · 60.83 | 17.62 · 48.58 |
| Llama BF16 stream | 3.62 · 3.57 | 0 · 0 | 19.29 · 60.83 | 17.62 · 48.58 |
| BF16 | 3.31 · 3.41 | 4 · 0 | 25.27 · 62.35 | 25.20 · 41.42 |
| FP16 | 3.30 · 3.38 | 0 · 2 | 25.05 · 62.31 | 25.19 · 41.35 |
| Q8 | 3.28 · 3.20 | 1 · 2 | 25.38 · 62.35 | 25.09 · 41.13 |
| Q4 | 3.52 · 2.81 | 1 · 0 | 24.84 · 63.61 | 25.07 · 41.20 |
| Q8 M8 | 3.14 · 3.19 | 0 · 4 | 22.94 · 65.01 | 25.19 · 41.95 |
| Q4 M4 | 8.88 · 5.98 | 6 · 5 | 61.23 · 92.10 | 43.70 · 101.13 |
| Q4 A8 | 3.53 · 2.82 | 1 · 0 | 24.86 · 63.60 | 25.06 · 41.16 |
| Q4 A4 | 3.57 · 2.78 | 1 · 0 | 25.63 · 63.49 | 24.92 · 40.07 |
| Q4 M8 | 3.40 · 2.81 | 1 · 0 | 22.52 · 66.28 | 25.49 · 41.77 |
| BF16 stream M8 | 3.22 · 3.36 | 0 · 0 | 22.86 · 65.03 | 25.28 · 42.23 |
| BF16 stream A8 M8 | 3.19 · 3.42 | 0 · 0 | 22.85 · 65.01 | 25.27 · 42.20 |

### Running, jumping and dancing

[Additional trials](qwen/dynamic.json) use six prompt and model pairs from the checked Llama gallery and 18 new Qwen clips. The last four columns show contact slip in cm/s. World-space drift can include large changes of direction or travel distance. In the ArdyRep jump Q4 M4 differed from Llama by 1.86 m on average.

| Model | Take | Frames | Steps | Seed | Llama | BF16 | Q8 M8 | Q4 M4 |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| SOMA RP | run | 120 | 40 | 13 | 4.09 | 4.65 | 4.45 | 8.75 |
| SOMA RP | jump | 90 | 50 | 87 | 5.78 | 5.40 | 5.35 | 12.38 |
| SOMA RP | dance | 120 | 45 | 95 | 4.60 | 5.05 | 5.12 | 10.60 |
| ArdyRep | run | 120 | 40 | 13 | 4.43 | 4.79 | 4.77 | 5.17 |
| ArdyRep | jump | 90 | 50 | 87 | 4.39 | 4.15 | 4.52 | 6.42 |
| ArdyRep | dance | 120 | 45 | 95 | 3.77 | 4.14 | 4.17 | 7.74 |

## Quantization sensitivity

Four distinct walk/wave clips, two per checkpoint. Δ is mean MPJPE. Agreement uses Qwen BF16 contact flags. Contact counts positive flags as a percentage. Switches and flicker are totals. The cached duplicate is excluded.

| Mode | Δ Qwen mm | Δ Llama mm | Slip | Agreement % | Contact % | Switches | Flicker |
|:--|--:|--:|--:|--:|--:|--:|--:|
| Llama BF16 | 97.36 | 0.00 | 2.68 | 95.79 | 69.31 | 71 | 0 |
| Llama BF16 stream | 97.36 | 0.00 | 2.68 | 95.79 | 69.31 | 71 | 0 |
| BF16 | 0.00 | 97.36 | 2.87 | 100.00 | 67.96 | 74 | 0 |
| FP16 | 2.46 | 95.37 | 2.86 | 99.91 | 68.06 | 74 | 0 |
| Q8 | 5.29 | 100.64 | 2.88 | 99.72 | 67.87 | 74 | 0 |
| Q4 | 72.89 | 113.81 | 2.80 | 95.05 | 68.19 | 73 | 0 |
| Q8 M8 | 12.82 | 94.14 | 2.88 | 99.21 | 67.92 | 74 | 0 |
| Q4 M4 | 428.02 | 357.59 | 6.97 | 81.57 | 69.91 | 58 | 2 |
| Q4 A8 | 72.94 | 113.72 | 2.80 | 95.05 | 68.19 | 73 | 0 |
| Q4 A4 | 76.86 | 120.34 | 2.69 | 92.87 | 68.24 | 69 | 0 |
| Q4 M4 G32 | 355.62 | 329.23 | 5.82 | 88.89 | 68.52 | 62 | 0 |
| Q4 M4 G128 | 548.84 | 459.62 | 8.55 | 83.80 | 70.93 | 67 | 5 |
| Q4 A8 M4 | 428.38 | 357.82 | 6.97 | 81.57 | 69.91 | 58 | 2 |
| Q4 M8 | 85.67 | 117.01 | 2.75 | 94.35 | 68.52 | 75 | 2 |
| Q8 M4 | 407.59 | 341.23 | 6.99 | 81.81 | 70.05 | 58 | 2 |
| Q8 M8 G32 | 20.32 | 80.70 | 2.77 | 99.44 | 68.43 | 74 | 0 |
| Q4 A8 M4 FP16 | 432.03 | 361.35 | 7.60 | 81.53 | 69.40 | 62 | 2 |
| Q4 A8 M8 FP16 | 84.78 | 120.90 | 3.84 | 94.54 | 68.33 | 73 | 0 |
| Q4 A8 M4 BF16 | 439.64 | 365.59 | 19.05 | 80.74 | 68.89 | 64 | 2 |
| BF16 stream M8 | 11.48 | 91.07 | 2.86 | 99.58 | 68.19 | 74 | 0 |
| BF16 stream A8 M8 | 11.83 | 90.79 | 2.86 | 99.58 | 68.19 | 74 | 0 |
| BF16 stream A8 M8 FP16 | 12.05 | 97.65 | 4.24 | 99.72 | 68.06 | 74 | 0 |
| BF16 stream A8 M8 BF16 | 39.69 | 81.10 | 21.61 | 97.78 | 68.15 | 73 | 0 |
| Q8 M8 G128 | 20.75 | 82.06 | 2.86 | 99.17 | 68.61 | 74 | 0 |

Group 64 had the lowest drift among the three Q8 M8 settings here. Group 32 improved Q4 M4 over group 128, but left 356 mm drift. A8 barely changed Q4 on these tests. A4 changed more contacts. BF16 motion arithmetic increased mean slide from 2.86 to 21.61 cm/s for BF16 stream A8 M8. Retain FP32 motion arithmetic for this setting.

## Validation scope

All 45 tests with local assets passed. The original ten gallery clips matched. Portable tests passed in the checkout and extracted source distribution. An installed wheel ran both checkpoints with only Qwen assets and without Torch. Blender 5.3 background tests covered three CLI generations, 24 imports and bare BVH. Maximum round-trip joint error was 0.01251 mm. The interactive modal UI and Escape key were not exercised manually. These results cover one Mac. The workflow was checked locally without triggering a remote run.
