# Working with motion

[Quick start](../README.md#quick-start) · [Model cards](../MODEL_CARD.md) · [Blender and Foot Lock](BLENDER.md) · [Reproduction](REPRODUCE.md)

Run these examples from an activated source checkout on an Apple Silicon Mac. `kimodo-mlx diagnose` should show `"metal": true`. The package uses MLX for inference. Tokenization, initial noise, constraint preparation, skeletal reconstruction, optional correction and file I/O use the CPU.

## Blender export

After installation and asset setup, use `kimodo-mlx blender outputs/walk.npz --output outputs/walk.bvh` to save a standard BVH and predicted contact report. Add `--foot-lock` for a second, stabilized BVH and its own report. The default generation path is unchanged. [Install the extension, import a sample and inspect sliding](BLENDER.md).

## Files and downloads

`download` fetches missing files from the revisions in [assets.json](../kimodo_mlx/assets.json) and checks their size and hashes. `convert` verifies an existing installation offline. MLX reads the original motion tensors directly. Both commands accept `--models-dir`. Python uses `Pipeline(models_dir="…")`.

```sh
kimodo-mlx convert --all --with-text
```

For a smaller first run, download just the default motion checkpoint and the skeleton. The following path skips text encoding entirely. It cannot follow a prompt.

```sh
kimodo-mlx download --model soma-rp-v1.2
kimodo-mlx generate --unconditional --duration 3 --steps 30 --seed 42 \
  --constraints examples/path.json --heading 0 --output outputs/path.bvh
```

If a download fails, check access to the pinned upstream revision, the [component terms](../ATTRIBUTION.md) and free disk space. Rerun the same command to reuse verified files. If you see a Metal error, check `uname -m` for `arm64` and run `kimodo-mlx diagnose` in a terminal with GPU access.

## Interactive viewer

```sh
kimodo-mlx demo
kimodo-mlx demo --model soma-rp-v1.2 --prompt "A person waves their right hand." --seed 21
python scripts/pure_demo.py --out outputs/replay --check
kimodo-mlx view outputs/replay/*/*.npz --output outputs/gallery.html --no-open
```

`demo` generates the same prompt and seed with both models by default. It writes `outputs/demo.html` and opens it in your default browser. Use `--download` only when you want to fetch missing model files. The `view` command reads local NPZ files and the SOMA skeleton. It groups matching filenames in the two checkpoint folders. Both commands support `--no-open`.

- Drag to rotate and scroll to zoom. The camera follows the pelvis horizontally. Ground marks reveal travel.
- Use Space to play or pause and the arrow keys to step when the canvas has focus. The two timeline tracks show predicted left and right foot contacts. A track lights when any contact flag for that foot is set.
- Change checkpoints at the same relative time. The display uses 30 joints and rounds preview positions to five decimal places. Export uses the full motion data. JSON and BVH use the conventions below.

The HTML embeds the motion files, including all export formats, and needs no server or network. Treat the HTML as a copy of the input motion and prompt. The viewer draws the SOMA skeleton directly from the decoded joint positions.

## Reducing memory use

```sh
kimodo-mlx demo --stream-encoder
kimodo-mlx generate --stream-encoder --encoder fp32 --prompt 'A person waves their right hand.' \
  --duration 3 --steps 50 --seed 21 --output outputs/wave.npz
```

`--stream-encoder` reads just the requested rows of the vocabulary and loads the 32 transformer blocks in succession. Text embeddings remain cached. Repeated prompts can use that cache. A new prompt reads most of the encoder again, so disk speed and the OS file cache matter. Both modes verify the full local files on startup. The usual in-memory loader now avoids keeping a second mapping of all GGUF tensor pages during loading.

The Python equivalent is `Pipeline(stream_encoder=True)`. For a shared encoder, pass `TextEncoder("models", "bf16", stream=True)` to each pipeline as `encoder`. Keep model files unchanged throughout a session. Streaming also works with locally prepared INT8 and INT4 files. Run `quantize` first for those variants. Quantization itself still needs a separate preparation pass.

Streaming preserves the selected arithmetic. Quantization can change the motion substantially. The [50-prompt study](../reports/STUDY.md) gives measured memory, timing and displacement for choosing a mode. Lower-memory Macs have not been tested.

## Encoder arithmetic

Use `--encoder fp32` with `demo`, `generate` or `benchmark` for the [precision comparison](../reports/NUMERICAL_PARITY.md). The Python equivalent is `Pipeline(encoder="fp32")`. The encoder reads the same BF16 base and promotes one active block at a time. This adds computation. `--precision` controls the motion model separately. The default remains BF16 text and FP32 motion.

## Control a take

`--duration` rounds to the nearest frame at 30 Hz. `--heading` sets the initial heading in radians. Repeat `--prompt` or use `--prompts prompts.txt` with one English prompt per line. A batch produces separate files with suffixes such as `_00` and `_01`. Each clip has the same length and constraints.

[The path example](../examples/path.json) uses zero-based frame indices 0, 45 and 89. At 30 Hz the last index requires at least 90 frames. Positions use metres and Y points up.

```sh
kimodo-mlx generate --prompt "A person walks forward naturally." \
  --duration 3 --constraints examples/path.json --seed 42 --output outputs/guided.json
```

| Record | Purpose |
|:--|:--|
| `root2d` | Specify horizontal waypoints in `smooth_root_2d`, ordered X then Z. |
| `fullbody` | Provide `root_positions` and local axis-angle vectors in `local_joints_rot`, in radians. |
| `left-hand`, `right-hand`, `left-foot`, `right-foot` | Use selected limb targets from a pose. |
| `end-effector` | Combine `LeftHand`, `RightHand`, `LeftFoot` or `RightFoot` through `joint_names`. |

See the [example builder](../scripts/constraints.py) and [input validation](../kimodo_mlx/constraints.py). The optional `--correct` pass runs after generation and can change contact and pose errors. Build it from source with `bash scripts/build_correction.sh`, Apple command line tools and Eigen headers. Set `EIGEN_INCLUDE` for a custom path. The build downloads pinned source revisions. The wheel excludes this extension. All ten [Pure Demo](GALLERY.md) examples leave correction off.

## Export and preview

| Format | Contents |
|:--|:--|
| `.npz` | Motion dictionary with `root_positions`, `posed_joints`, `global_rot_mats`, `local_rot_mats` and contact flags. Load with `allow_pickle=False`. |
| `.json` | `kimodo.soma77.v1`, names, parents, local offsets in metres, world root positions and local XYZW quaternions. |
| `.bvh` | Hip translation and offsets in centimetres, local intrinsic ZXY angles in degrees, native rest pose. |

The generator predicts 30 joints and expands to 77 with the SOMA rest pose. `posed_joints` has shape `(frames, 77, 3)`. A three-second clip contains 90 samples with timestamps `i / 30`. The contact flags come from the model. Review them against the ground plane on your target rig.

`kimodo-mlx visualize` takes an NPZ and writes a two-view preview and a six-frame contact sheet. GIF uses Pillow. MP4 requires FFmpeg with libx264. To produce the additional 22-clip skeleton gallery, first build correction and install FFmpeg and ffprobe. Then run `python scripts/demos.py`, `python scripts/render.py` and `python scripts/gallery.py` in order. Open `outputs/index.html`.

## Memory and precision

Use FP32 motion and BF16 text to reproduce the gallery. To compare independent text encoders numerically, use FP32 text in both MLX and PyTorch. The [50-prompt study](../reports/STUDY.md) gives results for both settings. `--precision fp16` and `--precision bf16` change motion inference. Quantizing the text projections creates an additional local file, so leave space for the original encoder too.

```sh
kimodo-mlx quantize --bits 8
kimodo-mlx generate --encoder int8 --prompt "A person walks forward naturally." \
  --duration 3 --steps 30 --seed 42 --output outputs/walk-int8.npz
```

For INT4, pair `--bits 4` with `--encoder int4`. Compared with BF16, the mean joint displacement on one walking example was 26 mm for INT8 and 77 mm for INT4. Other prompts can behave differently. See [measurements](../reports/BENCHMARK_M4_MAX.md) and [raw INT4 data](../reports/encoder-int4.json).
