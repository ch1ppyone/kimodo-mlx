# Working with motion

[Quick start](../README.md#quick-start) · [Model cards](../MODEL_CARD.md) · [Blender and Foot Lock](BLENDER.md) · [Reproduction](REPRODUCE.md)

Run these examples from an activated source checkout on an Apple Silicon Mac. `kimodo-mlx diagnose` should show `"metal": true`. The package uses MLX for inference. Tokenization, initial noise, constraint preparation, skeletal reconstruction, optional correction and file I/O use the CPU.

## Animate a character

Start with a human character that has a skeleton and skin weights. Use one embedded GLB 2.0 file in its upright rest pose. The character can have existing animations. The new clip plays first in viewers that select the first action. Original animations and geometry stay in the output. Choose a fresh filename for each export.

~~~sh
kimodo-mlx download --text-encoder qwen
kimodo-mlx animate --character hero.glb --text-encoder qwen \
  --prompt "A person walks forward and waves with their right hand." \
  --duration 4 --steps 30 --seed 42 --foot-lock --name Greeting --output greeting.glb
~~~

Use `--model soma-rp-ardyrep-v1.2` for the other checkpoint after downloading it. The model, text encoder, precision, constraints, heading and optional native correction flags work as in `generate`. Without an encoder selection the default remains Llama. To reuse an existing SOMA77 motion without loading the neural models, supply a Kimodo MLX NPZ and the prepared skeleton. The CLI preserves the 30 Hz timing and keeps all frames unless you request a loop.

~~~sh
kimodo-mlx animate --character hero.glb --clip walk.npz --name Walk --output walking.glb
kimodo-mlx animate --character walking.glb --clip jump.npz --name Jump --output both.glb
~~~

For Mixamo, use the skinned character in GLB form or download an FBX **With Skin**. For a trusted FBX, provide your local Blender executable. Blender runs in the background with factory settings and script auto-execution disabled. The FBX path uses the rest mesh and skeleton, discards FBX animation and converts materials and skin weights using Blender's GLB exporter. Some materials, UV layers and influences beyond the strongest four may change. The GLB path runs directly in Python.

~~~sh
kimodo-mlx animate --character hero.fbx --clip walk.npz --foot-lock \
  --blender /Applications/Blender.app/Contents/MacOS/Blender --output mixamo-walk.glb
~~~

### Game actions in one GLB

Use the [seven-action example](../examples/game-actions.json) from a source checkout or make a smaller JSON list. Each action needs a unique name and exactly one `prompt` or `clip`. NPZ paths resolve relative to the JSON file. For example, with `jump.npz` beside `moves.json`, use this list.

~~~json
[
  {"name":"Walk","prompt":"A person walks straight ahead at a steady pace.","duration":4,"loop":true,"in_place":true},
  {"name":"Jump","clip":"jump.npz"}
]
~~~

~~~sh
kimodo-mlx animate --character hero.glb --actions moves.json --text-encoder qwen \
  --steps 30 --best-of 4 --foot-lock --stabilize --smooth 0.7 --output moves.glb
~~~

The exporter builds the new actions in list order, then retains all existing GLB clips. It writes one fresh output after all actions succeed. Each entry can override `foot_lock`, `stabilize`, `smooth`, `loop` and `in_place`. Prompt entries also accept `duration`, `seed` and `best_of`. Generation options apply only to prompts. Omit them for NPZ-only packs. All prompts share one pipeline and the same model settings.

- **Loop** (`--loop`) searches for a repeating section, blends across its boundary and matches the first and last velocities in the exported local rotations and translation. Start with 3–5 seconds of steady locomotion or idle. The minimum is 16 frames. A single jump or punch can be cut down to a pause. Leave one-shot actions unlooped. Set repeat playback in your viewer or engine.
- **Travel** (`--root-motion`, default) keeps translation on the hips. No separate root bone is added. For a moving cycle, accumulate `travel_xz_m` once per `duration_s` in the target frame. The final key closes the loop. Avoid playing it twice. **In place** (`--in-place`) removes linear horizontal travel while preserving sway, height and turns. Move your game character at the original velocity to keep the feet planted. Contact speed in the report accounts for this moving ground.
- **Selection** (`--best-of N`) runs N consecutive seeds starting at `--seed` (42 by default). It reports each candidate, its score and the selected seed when N exceeds one. The lowest score wins, with ties going to the earliest seed. Inference cost scales with N. The rule favors low contact drift and small changes in angular velocity. It can prefer a less energetic action and cannot check whether a clip matches the text.

### Bone names and limitations

Automatic matching understands Mixamo names with or without the `mixamorig:` prefix, common humanoid names and side suffixes such as `upperarm.l`. The importer orders the spine by ancestry, scales hip travel by leg length, and maps limb directions in the character's rest frame. The GLB should have one skin, a Y-up rest pose, uniform positive scale and a neutral standing skeleton. The node transforms must describe the bind pose. Extra helper joints inherit their parents. Control rigs, arbitrary IK chains and automatic rigging are outside this release.

Use `--bone-map roles.json` for nonstandard names. Keys are SOMA roles and values are exact, unique GLB joint names. An example mapping is `{"Hips":"BodyRoot","LeftLeg":"L_Thigh","LeftShin":"L_Calf"}`. Hips, Head, Arm, ForeArm, Hand, Leg, Shin and Foot are required, with Left and Right prefixes on each limb. Shoulder, ToeBase, Neck1, Neck2, Spine1, Spine2 and Chest are optional. If you override spine roles, supply the whole spine mapping. Fingers keep the character's rest pose.

### Target Foot Lock

`--foot-lock` first reduces horizontal drift with two-bone leg IK, then adjusts hip height using deformed lower-leg and foot vertices. It preserves horizontal hip travel and uses the source ankle and toe heights for airborne frames. This needs uncompressed dense positions, joint indices, inverse bind matrices and up to four weights per vertex. For deep crouches it checks upper-body vertices and extends the legs within reach while holding the ankles. Geometry with mixed thigh weights, extreme proportions and uneven terrain can still intersect the floor. The printed `marker_below_rest_cm` measures bone markers relative to rest. Blender's separate mesh measurement includes clothing. Check [results and limitations](../reports/characters/README.md) before relying on deep squats.

`--stabilize` corrects isolated bend reversals at elbows and knees. It checks the forearm and wrist against a rounded torso volume fitted to the character, limiting the shoulder correction to 20 degrees. This approximation cannot certify clearance from the actual skin or clothing. `--smooth` applies a three-frame filter before these corrections. It uses 0.7 when given without a number, takes values from 0 to 1 and defaults to off. Fast rotations receive less smoothing. The filter leaves vertical hip motion unchanged.

### Python

~~~python
from kimodo_mlx import Pipeline
from kimodo_mlx.retarget import Retarget

pipe = Pipeline(text_encoder="qwen")
actor = Retarget("hero.glb", pipe.soma.full)
clip = pipe.generate("A person waves with their right hand.", duration=4, steps=30)
metrics = actor.bake(clip, "wave.glb", name="Wave", foot_lock=True)

walk = pipe.generate("A person walks at a steady pace.", duration=4, steps=30)
actor.write("actions.glb", {
    "Wave": actor.prepare(clip, stabilize=True, smooth=0.7),
    "Walk": actor.prepare(walk, foot_lock=True, loop=True, in_place=True),
})
~~~

Reuse `actor` to make separate outputs from the original character. Keep each prepared take with the actor that produced it. Read its `.metrics` before writing. A duplicate clip name or an existing destination is an error.


## Qwen and Ubaada

Use the [0.3.0 wheel](https://github.com/ch1ppyone/kimodo-mlx/releases/download/v0.3.0/kimodo_mlx-0.3.0-py3-none-any.whl) or this checkout. `download` and `demo --download` are the explicit network entry points. Both fetch missing files automatically and check the pinned revision, length and digest. A missing or corrupt asset in offline mode is an error. Re-run the same download command to repair it.

```sh
kimodo-mlx download --all --text-encoder qwen
kimodo-mlx convert --all --text-encoder qwen
kimodo-mlx demo --text-encoder qwen
kimodo-mlx demo --text-encoder qwen --encoder fp16
kimodo-mlx demo --text-encoder qwen --encoder-bits 8
kimodo-mlx demo --text-encoder qwen --encoder-bits 4
kimodo-mlx demo --text-encoder qwen --encoder-bits 4 --motion-bits 4
kimodo-mlx demo --text-encoder qwen --stream-encoder --adapter-bits 8 --motion-bits 8
kimodo-mlx generate --text-encoder qwen --encoder-bits 8 --prompt "Walk forward." --duration 3 --steps 30 --contacts --output outputs/walk.bvh
kimodo-mlx benchmark --text-encoder qwen --encoder-bits 4 --durations 3 --steps 30 --batch-sizes 1 --output outputs/qwen-run.json
```

| CLI | Python keyword | Behavior |
|---|---|---|
| `--text-encoder` | `text_encoder` | `llama` (default) or `qwen`. Selecting Qwen implies text assets in download and convert. |
| `--encoder` | `encoder` | Text arithmetic `bf16` (default), `fp32`, `fp16` (Qwen only), `int8` or `int4`. Existing unconditional mode remains available. |
| `--encoder-bits` | `encoder_bits` | 4 or 8, an alternative spelling for the INT modes. Llama INT weights require the existing `quantize` step. |
| `--adapter-bits` | `adapter_bits` | Experimental 4/8-bit projection matrices. The default projector uses FP32. LoRA is merged into Qwen before optional quantization. |
| `--precision` | `precision` | Motion arithmetic `fp32` (default), `bf16` or `fp16`. |
| `--motion-bits` | `motion_bits` | Experimental 4/8-bit attention and feed-forward matrices. |
| `--stream-encoder` | `stream_encoder` | Block-by-block reading on either encoder. Qwen merges LoRA on each uncached prompt in this mode and always reads selected vocabulary rows. |

```python
from kimodo_mlx import Pipeline

pipe = Pipeline(text_encoder="qwen", encoder_bits=8, models_dir="models")
pipe.warmup()  # optional, loads and verifies deferred weights
walk = pipe.generate("A person walks forward naturally.", duration=3, steps=30, seed=42)
pipe.save(walk, "outputs/walk.npz")
other = Pipeline("soma-rp-ardyrep-v1.2", encoder=pipe.encoder)
wave = other.generate("A person waves their right hand.", duration=3, steps=30)
```

Reuse the pipeline to avoid loading weights again. A supplied encoder keeps its own configuration. Each instance caches up to 128 normalized prompt keys in RAM, returns copies and never writes prompts to a shared cache. The optional Python `group_size` is 32, 64 (default) or 128 for Qwen, projector and motion packing. The existing Llama packing layout is fixed. Packing happens in memory. Keep the original files in place. `pipe.load` reports cumulative setup time and `pipe.last` reports the latest sampling call excluding deferred loads. All numbers are seconds except fields marked as bytes, frame counts and fps.

Qwen processes each sanitized input separately, with causal attention and right truncation at 256 tokens including the tokenizer's end marker. Whitespace-only text maps to zero. The final normalized token enters Ubaada's 1024 → 2048 → 2048 → 4096 projector. Empty and nonempty prompts can share a Python batch. Use English for motion descriptions. A tokenization check on another language does not establish motion quality in that language.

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
