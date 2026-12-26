# Changes

## 0.3.0 · Animate your character

- Keep shoes clear between keys with mesh-based vertical corrections on 120 Hz GLB translation tracks and higher-rate FBX baking under `--foot-lock`. Check fitted strides at eighth-frame intervals.
- Add **Configure Generic** for Unity. It preserves linear transforms on explicitly labelled FBXs. Keep Humanoid transfer experimental.
- Add an optional Unity Humanoid contact clip and a runtime component for flat-floor locomotion. Calibrate limb roll against the FBX, protect crossfades and measure the posed mesh after foot IK.
- Anticipate tread edges independently for each shoe on regular stairs. Check candidate leg poses against the receiving mesh and smooth vertical hip motion.
- Fit Humanoid walks and runs to a receiving Avatar with mesh checks. Add optional support for inclined boxes and stair edges. Contact calibration now enables Read/Write on the imported mesh.
- Report final sole drift, support gaps, landings and unmeasured checks per action. Default take selection uses comparable sole and crossing data.
- Fit planted shoes in deep crouches. Allow extra boot clearance within limits on knee bend and planted foot motion.
- Refit separate shoulder shells and steer long wrist attachments away from the head with `--stabilize`.
- Turn bent knees and adjust the pelvis around the base of the spine to reduce residual garment and shoe crossings with `--stabilize`.
- Add experimental `--fit-clothing` for skinned skirts and coats, long rigid robes, tall boots and a narrow class of fused shoes on a new GLB copy. Let long robes lift with each stride via a GLB morph target and let the front of a skinned coat follow a high knee. Check the fit at rest and across all newly selected actions.
- Refine remaining lower-leg crossings on fitted outfits with two-bone IK and replay the fitted shape at subframes. Report per-action counts under `clothing.stride`.
- Support single-action FBX output from `--fit-clothing` and preserve linear `KimodoHem` curves through the Unity import helper with animation compression off.
- Recognize additional numbered biped hierarchies with a rear chain or neck helper.

- Read Rigify deformation branches from a GLB or trusted Blender scene. Read VRM 0.x and 1.0 humanoid maps and support shared skeletons with separate skin palettes.
- Recognize additional body labels on exported humanoids. See [coverage and limitations](docs/USAGE.md#other-skeletal-conventions).
- Bake a single Unity Humanoid FBX using Blender and configure its Avatar with the optional Unity Editor script.
- Add experimental Rigify FK/IK controls in a separate Blender file, source skeleton FBX export, PMX mesh import, SMPL body motion, numbered biped detection, an optional local ranker and an offline action editor.
- Check skinned triangles at animation keys and interval midpoints with `--stabilize`. Refine arm swing, stance width and crouch depth. Include residual crossings and skipped checks in the JSON report.
- Fit hanging arms to the skinned torso and thighs with `--stabilize`. On suitable rigs, adjust the clavicle attachment once per clip. Report peak wrist and attachment displacement.
- Track the skinned support patch and sample arm clearance against the torso. Compare 660 matched exports and check another 117 on original project files.
- Add `kimodo-mlx animate` for skinned GLB characters, Mixamo names and optional FBX With Skin import through Blender. Keep prior GLB clips and refuse to overwrite files.
- Reuse existing Kimodo MLX NPZ files, configure body roles by name and add named animations through the Python API.
- Add optional target Foot Lock using leg IK, deformed mesh heights and airborne source clearance. The BVH solver and model inference stay unchanged.
- Add adaptive smoothing, limb stabilization and reach-limited crouch correction.
- Select a take with `--best-of`, close locomotion loops, keep hip travel or remove it, and embed a list of named actions with `--actions`.
- Record an earlier baseline of 780 exports across three passes on 13 character files and read back 156 loop tracks. See [measurements, charts and limitations](https://github.com/ch1ppyone/kimodo-mlx/blob/v0.3.0/reports/characters/README.md).

## 0.2.1 · 20 December 2026 · Installation fix

- Constrain Tokenizers to the compatible 0.x API. A fresh install of 0.2.0 could select 1.0, which removed the padding and truncation methods used by both text encoders. Add a portable regression test. The MLX code, weights, measurements and Blender 0.2.0 extension are unchanged.

## 0.2.0 · 20 December 2026 · Qwen text encoding

- Add native MLX inference for Qwen3-Embedding-0.6B and [Ubaada's trained adapter](https://huggingface.co/ubaada/kimodo-qwen3-0.6b-adapter). Verify pinned original files and defer loading until needed.
- Select the text encoder through the CLI, Python API and Blender. Retain Llama BF16 defaults and streaming. Add BVH contact export to generation.
- Support FP16 and BF16 Qwen, FP32 validation, MLX INT8/INT4 weights and experimental projector and motion quantization. See [measurements and limitations](reports/QWEN.md).
- Add synchronized comparisons to the offline viewer and fresh-process, reference and regression checks.

## 0.1.2 · 14 December 2026 · Blender Contact Overlay

- Inspect predicted contact markers for the active armature in the viewport. The optional guides disappear outside the clip and respect the viewport overlay switch.
- Track the nearest source sample, left and right foot states, peak speed and scene frame in the redesigned Kimodo sidebar. The panel distinguishes exported and remeasured values.
- Clear the overlay handler and its toggle when unloading the extension. Test fractional frame rates, clip boundaries and reloading.
- Install the Blender ZIP separately. The Python release keeps the same models, inference, CLI, export formats and Foot Lock behavior as 0.1.1.

## 0.1.1 · 14 December 2026 · Blender Integration Update

- Add [Kimodo BVH for Blender](docs/BLENDER.md) with centimetre conversion, 30 fps sync and a mode that preserves scene timing.
- Export predicted contact reports with `kimodo-mlx blender`. Inspect per-foot drift in the scene and jump to the peak interval.
- Add an optional `--foot-lock` copy. The sampler, standard BVH output and existing `--correct` path remain unchanged.
- Compare [ten motions across both checkpoints](reports/blender/README.md) and probe a 23-bone Rigify Basic Human mapping.

- Show the ten original Kimodo samples as synchronized front and side views of the SOMA skeleton. Include the GIF renderer. Motion hashes and generation settings are unchanged.

## 0.1.0 · 12 December 2026

- Release both SOMA RP 1.2 layouts with the offline viewer, Python API, path and pose controls, and BVH, NPZ and JSON export.
- Ship the CLI as a wheel and source distribution. Include the data and modules required by the portable tests in the source archive.
- Verify package versions, installed module contents, license files and all gallery fingerprints. Keep the model revisions, generation defaults and numerical code from 0.1.0rc3.
- Document the [supported interface](docs/GITHUB_RELEASE.md#support-scope), [comparison protocol](reports/STUDY.md) and separate download of model assets. The two Hugging Face cards share the release tag.

## 0.1.0rc3 · preview

- Compare both checkpoints on 50 prompts with shared text vectors, independent BF16 and FP32 encoding, and two local quantization modes. Include per-clip results and an offline comparison tool.
- Add `--stream-encoder` to `demo`, `generate` and `benchmark`. Read only requested token rows and load each encoder block on demand. Support the same option through `Pipeline(stream_encoder=True)`.
- Reduce transient memory during resident GGUF loading. Release the first checkpoint before loading the second one in `demo`.
- Check stored measurements, seeds and paired fingerprints in CI. Keep all existing defaults, model revisions and gallery fingerprints.

## 0.1.0rc2 · preview

- Generate both model variants with `demo` and inspect existing motion with `view`. The self-contained HTML includes a 3D camera, contact tracks, playback controls and full SOMA77 export.
- Add optional FP32 text arithmetic and independent MLX and PyTorch comparisons. Keep BF16 as the default for all ten original prompts.
- Measure identical first and cached requests in ten fresh processes per checkpoint. Keep new reports and differences separate from committed reference measurements.
- Add portable checks for the CLI, package contents, synthetic inputs and all eleven GIFs.

## 0.1.0rc1 · preview
- Adapt NomaDamas' MLX transformer to NVIDIA SOMA RP 1.2 and ArdyRep 1.2 with strict Safetensors schemas, NVIDIA-compatible schedule rounding and sparse conditions.
- Load LocalAI's single BF16 LLM2Vec GGUF and the McGill tokenizer. Cache embeddings and reuse the encoder across requests.
- Reconstruct SOMA77, optionally run native ARM MotionCorrection and export NPZ, JSON or BVH. Add synchronized GIF and MP4 previews.
- Provide separate reference checks, benchmarks, installation instructions and model cards.
- Compare independent PyTorch and MLX text passes followed by identical-noise motion. Record the end-to-end ArdyRep discrepancy.
- Add experimental local INT8 and INT4 LLM2Vec projections and a separate in-memory experiment for the denoiser.
- Add a dual-player offline gallery and a guided sitting example with three reference poses.
- Pair ten text-only GIFs with prompts, seeds and motion fingerprints.
