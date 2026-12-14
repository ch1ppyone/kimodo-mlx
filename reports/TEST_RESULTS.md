# Validation results

## 0.1.2

14 December 2026 · Apple M4 Max, 48 GiB · Blender 5.3.0

All **36 tests** passed with both checkpoints and the text encoder available. The [Blender regression suite](../scripts/check_blender.py) reproduced the [24 recorded imports](blender/roundtrip.json) byte for byte, with a maximum joint error below 0.0126 mm. It also checked a bare BVH, invalid contact reports, nearest sample lookup at fractional frame rates, clip boundaries and reloading the extension.

We installed the release ZIP in an isolated profile, imported the sample, jumped to frame 94 and checked the right foot overlay and toggle reset. The inference code, weights, exporter and correction pass are unchanged. Motion metrics below come from the earlier studies.

## 0.1.1

14 December 2026 · Apple M4 Max, 48 GiB · Blender 5.3.0

All **36 tests** passed with both checkpoints and the encoder available. Both PyTorch reference layer tests passed in a separate environment. The matched-noise parity report was byte-identical before and after the change. All ten regenerated motions matched the [gallery fingerprints](pure_demo.json). The 50-prompt figures below come from the earlier study.

The [Blender checks](blender/README.md) cover 20 source and Foot Lock imports plus four timing cases, a plain BVH without a contact report, mismatched data and a Rigify Basic Human mapping on two walks. We installed the ZIP in an isolated Blender profile. The extension and postprocessing have separate measurements from inference.

## 0.1.0

12 December 2026 · Apple M4 Max, 48 GiB · Python 3.12 · MLX 0.32.5

All **30 tests** passed with both motion checkpoints and the encoder available. The separate PyTorch environment passed both reference layer tests. The four baseline comparisons for motion, text, conditioning and the five-second walk had no changes. All ten regenerated motions matched the [gallery hashes](pure_demo.json).

All 26 portable tests passed in both the checkout and a fresh environment built from the unpacked Python source distribution. In a separate environment with no PyTorch, the installed wheel regenerated both 90-frame jumps. Every array in both NPZ exports matched the source runs. We also checked the BVH frame counts, the JSON joint counts and a path-guided BVH export.

The numerical implementation is unchanged from 0.1.0rc3. The [50-prompt study](STUDY.md) and [memory measurements](stream-memory.json) below are the recorded runs for that implementation. The release checks recalculate the summaries from the stored measurements. They do not repeat the full study.

[Install and support scope](../docs/GITHUB_RELEASE.md) · [Reproduction steps](../docs/REPRODUCE.md)

## 0.1.0rc3

The full suite passed **29 tests** on Apple M4 Max with 48 GiB. Both separate PyTorch layer tests passed. The four reference reports matched their baselines. All ten regenerated motion fingerprints matched the [gallery manifest](pure_demo.json). Streaming the two opening jumps also reproduced every output array.

The [50-prompt study](STUDY.md) reports numerical agreement, including cases outside the 1 mm target. A separate [memory test](stream-memory.json) compared 24 pairs of text embeddings and generated clips across four formats. Every streamed output matched its resident counterpart byte for byte. Run `python benchmarks/check_study.py` to recompute the stored summaries and check the recorded hashes without downloading weights.

## 0.1.0rc2

On 12 December 2026 the full local suite passed **21 tests** on Apple M4 Max with 48 GiB. The two PyTorch reference layer tests also passed. All ten regenerated motion fingerprints matched the [committed manifest](pure_demo.json). Repeating the default text, motion, text-conditioned motion and five-second walk comparisons produced no differences against their four JSON baselines.

The [optional FP32 comparison](encoder-fp32-parity.json) met the 1 mm mean joint and pelvis targets for both inputs and both checkpoints. The BF16 ArdyRep discrepancy remains visible in [the default results](walk.json). The [paired timing run](repeated.json) contains 20 fresh processes and 20 repeats.

Offline Chrome at 1216 × 760 and 390 × 820 exercised checkpoint switching, frame stepping, playback, camera controls and all three export formats. The reloaded ArdyRep wave NPZ matched every source array. The demo command also generated both 90-frame jumps in an isolated uvx environment with local assets.

## 0.1.0rc1


12 December 2026 · [Apple M4 Max, 48 GiB](diagnose.json) · [Reproduction guide](../docs/REPRODUCE.md)

The full tests ran in a source checkout with Metal access. The Python package, reference environment and optional correction extension were checked separately.

| Check | Result and scope |
|:--|:--|
| Runtime tests | 17 tests passed in 26.22 seconds in the recorded run with `KIMODO_TEST_ASSETS=1` and `KIMODO_TEST_TEXT=1`. Coverage includes both checkpoints, repeatability, bone lengths, rotation determinants, batch sizes, file integrity, error handling and the text cache. |
| PyTorch reference | Both GELU and transformer block tests in [reference_layers.py](../scripts/reference_layers.py) passed. The block test uses synthetic inputs and weights. The full comparison uses the original weights. |
| Checkpoints | Three motion checkpoints were audited. Two are supported for inference. See [weight verification](WEIGHTS_CONVERSION.md) for tensor layouts and adapters. |
| NVIDIA comparison | Checks include two prompts, intermediate layers, shared noise, DDIM steps, rotation matrices, pelvis trajectories and world coordinates. FP32 motion passed with identical inputs. ArdyRep exceeded the target with independent text passes. [Numerical details](NUMERICAL_PARITY.md) |
| Constraints | Both models were tested on paths, full poses, hands and feet with correction on and off. PyTorch masks were checked for paths, full poses and the right hand. A combined right-hand and left-foot constraint matched two separate records for inputs, targets and masks. [Tracking errors](constraints.json) |
| Packaging | Dependencies were installed from `uv.lock` in a clean environment. A wheel built offline was installed outside the source tree. [Wheel diagnostics](wheel-diagnose.json) show Metal with no PyTorch or optional correction. The wheel produced a 150-frame NPZ and MP4 at 50 steps with seed 42. |
| Export | bvhio read both walking clips. The checks cover joint names and parents for all 77 joints, 150 frames at 1/30 s intervals, centimetres and reconstructed world positions. Maximum error was 0.00336 mm. SciPy independently recovered all local rotations with maximum angular errors below 1.65 × 10⁻⁹ rad for BVH and 1.33 × 10⁻¹⁶ rad for JSON. Unity import remains untested. [BVH data](bvh.json) |
| Offline gallery | All arrays in [22 NPZ clips](demos.json) were finite. The [22 H.264 previews](previews.json) contained 2,880 decoded frames at 960 × 540 and 30 Hz. Contact sheets showed the poses and framing. Offline Chrome played two videos together. The checks covered links, all 11 selections and layout at 390 px. |
| Performance | There were 18 pipeline measurements per model. The [M4 Max report](BENCHMARK_M4_MAX.md) also covers mixed precision, compilation and both quantization studies. |

## Motion review

The contact sheets show walking, a transition from running to a stop, jumping, turning and waving. The obstacle in the jump is implied by the text. The skeleton preview cannot evaluate gaze or facial expressions. Across the 22 clips, the largest absolute bone length difference from rest was 4.62 × 10⁻⁷ m. Stable bone lengths still allow floor penetration.

The [selection log](selection.json) covers 44 generations for two difficult prompts. The same seed helps organize comparisons, although the noise shapes differ. For each prompt, [the selection script](../scripts/select_demos.py) found no shared seed satisfying every criterion on both models. The examples illustrate behavior on these inputs.

- **Sit and stand, seed 33.** SOMA RP performs the full action. ArdyRep starts seated, with a minimum joint height of −13.48 cm. In the guided example, both models receive the SOMA RP poses at frames 0, 68 and 149. ArdyRep pelvis height goes from 1.002 m to 0.434 m and back to 0.998 m. Minimum joint height improves to −0.30 cm. No chair collision was simulated.
- **Slow movement, seed 123.** The largest single-axis hand excursion relative to the pelvis was 0.511 m for SOMA RP and 0.436 m for ArdyRep. The latter is below the 0.5 m target. Most movement occurs early, followed by a held pose.

## Two NVIDIA Motion Generation Benchmark cases

The test used the parameters of [overview 0000 and 0001](subset.json) from the text split. Each run used the recorded duration and seed, 50 steps and correction enabled. Foot sliding measures average horizontal foot-joint speed when the model predicts contact in both adjacent frames. This mask cannot independently confirm ground contact.

| Case | Frames | Seed | SOMA RP (cm/s) | ArdyRep (cm/s) |
|:--|--:|--:|--:|--:|
|0000|300|46|1.77|2.52|
|0001|284|55|2.43|2.11|

These four local runs cover only two cases. The full benchmark protocol, distribution metrics and comparison with real motion samples remain outstanding. They do not constitute an official NVIDIA evaluation.
