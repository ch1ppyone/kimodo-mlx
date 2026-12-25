# Kimodo MLX → Blender

## Animate a skinned character

The [0.3.0 character command](USAGE.md#animate-a-character) exports a rigged GLB with a new action. In Blender, set the scene to 30 fps and use **File → Import → glTF 2.0**. Select the imported armature in the Action Editor. The default new action is named `Kimodo`. It starts at frame zero. The separate BVH extension below continues to create a SOMA source armature.

## Generate local motion

Install the [0.3.0 Python wheel](https://github.com/ch1ppyone/kimodo-mlx/releases/download/v0.3.0/kimodo_mlx-0.3.0-py3-none-any.whl) on Apple Silicon. Run `kimodo-mlx download --all --text-encoder qwen` in the desired working directory. To use Llama, prepare its weights separately with `kimodo-mlx download --all --with-text`.

1. Download [Kimodo BVH 0.2.0](https://github.com/ch1ppyone/kimodo-mlx/releases/download/v0.2.1/kimodo_bvh-0.2.0.zip) or build with `blender --command extension build --source-dir blender/kimodo_bvh --output-dir dist`. Install the resulting 0.2.0 ZIP from disk and enable the BVH importer.
2. In Object Mode open **N → Kimodo → Generate local motion**. Choose the trusted executable returned by `command -v kimodo-mlx` and the absolute `models` directory. Blender runs a local subprocess with your user permissions. It never installs MLX into Blender or fetches weights.
3. Choose SOMA RP or ArdyRep, Llama or Qwen, text precision, motion arithmetic and optionally motion INT8 or INT4. Use **Stream encoder weights** for blockwise loading. FP16 text requires Qwen. For Qwen the optional projector setting controls Ubaada’s final linear layers. Keep FP32 for the baseline. Set the prompt, duration, seed and steps. Confirm to generate. Esc cancels an interactive run.
4. The importer sets scene timing to 30 fps and imports a new armature with contact diagnostics. Temporary BVH and report files are removed. Save the scene to retain the take. For persistent files, use `generate --contacts --output path.bvh` with the same options.

The 0.1.2 downloads below still work for importing a file and viewing contacts.

[Install the extension](https://github.com/ch1ppyone/kimodo-mlx/releases/download/v0.1.2/kimodo_bvh-0.1.2.zip) · [Download a sample walk](https://github.com/ch1ppyone/kimodo-mlx/releases/download/v0.1.2/Kimodo-MLX-0.1.2-Walk.zip) · [Measurements](../reports/blender/README.md) · [Retargeting](#retargeting)

The Blender extension is a separate ZIP. Installing or upgrading `kimodo-mlx` with pip updates the Python tools only.

<p align="center">
  <img src="images/kimodo-bvh.png" width="720" alt="Kimodo BVH in Blender 5.3 with the right foot in predicted contact at frame 94">
</p>

## Try it in Blender

1. Download **kimodo_bvh-0.1.2.zip**. Leave this ZIP intact. In Blender, open **Edit → Preferences → Add-ons**, open the menu at the top right and choose **Install from Disk**. Select the ZIP and enable **Kimodo BVH**. Keep Blender's built-in BioVision Motion Capture importer enabled.
2. Extract **Kimodo-MLX-0.1.2-Walk.zip** separately. Leave the two BVHs and both JSON files in one directory. The sample requires no Python environment, MLX or model weights.
3. In Object Mode open the 3D Viewport sidebar with **N → Kimodo → Import Kimodo BVH**. Select `walk.bvh` and confirm. **File → Import → Kimodo Motion (.bvh)** opens the same operator. Use an empty 30 fps scene for the first comparison.
4. Select the armature, enable **Contact overlay** in the Kimodo sidebar and press Space. The left foot lights up in teal and the right in amber when Kimodo predicts contact. **Go to peak slip** jumps to frame 94 of the original walk at 30 fps. **Measure in scene** checks the current armature and restores the playhead.
5. For the comparison, import `walk.bvh` again with **Use Foot Lock copy** enabled. This reads the separately prepared `walk.locked.bvh`. Hide one armature at a time to compare the two takes without changing their positions.

The extension targets Blender 5.0+ and was tested with Blender 5.3.0 on macOS. It runs locally and reads files only. It adds a new armature and action on each import. Save your scene before changing its playback rate.

### Read the contact panel

The progress bar reports the nearest source sample. The peak label uses the scene frame, which can be fractional when keeping a different frame rate. **L** and **R** show contact if any marker on that foot is active. **Swing** means all three predictions are off. The table shows mean and 95th percentile sliding speeds in cm/s. **From file** identifies the exported report. **In scene** identifies a fresh measurement.

The overlay starts off. Enable viewport overlays and select the imported armature to see it. Dots mark individual active joints. The ring groups the active markers for each foot. It can sit above or below the floor because it follows the predicted contact positions. The guides disappear outside the clip, add no scene objects and stay out of renders. They do not apply Foot Lock.

### Timing and units

| Setting | Effect |
|:--|:--|
| **Match BVH (30 fps)** · default | Set the entire scene to 30/1. Existing animation keeps its frame numbers and may play at a different speed. |
| **Keep scene FPS** | Preserve both `fps` and `fps_base`. Place source sample `i` at `1 + i × (fps / fps_base) / 30`. Fractional keys preserve timing, including at 23.976 and 29.97 fps. |
| Scale | The file stores centimetres. The importer multiplies translations and offsets by 0.01. One Blender unit represents a metre. Custom scene unit settings are preserved. |
| Axes | The source is right-handed and Y-up. Blender's −Z forward, Y up import maps `(x, y, z)` to `(x, −z, y)`. |
| Rotations | BVH contains local intrinsic ZXY angles in degrees. Blender reads the declared channel order and stores continuous-sign quaternion keys. |

The first sample is on frame 1. A 150-sample walk spans 149 sample intervals. The importer extends the timeline as needed and keeps a longer existing range. In a 24 fps scene, the last key is at 120.2. The importer keeps short terminal bones that Blender creates for zero-length end sites. Motion validation compares joint heads.

## Prepare a take

Use the [source or wheel installation](GITHUB_RELEASE.md) and download the assets once. Run the following in a terminal in your project directory.

~~~sh
kimodo-mlx generate --model soma-rp-v1.2 --prompt "A person walks forward naturally." --duration 5 --steps 50 --seed 42 --output outputs/walk.npz
kimodo-mlx blender outputs/walk.npz --output outputs/walk.bvh --foot-lock
~~~

| File | Contents |
|:--|:--|
| `walk.npz` | Original motion and contact predictions. The exporter only reads this file. |
| `walk.bvh` | Exact standard BVH export of the input take. |
| `walk.contacts.json` | Six contact flags per sample, marker order, summary statistics and a SHA-256 binding to the BVH. |
| `walk.locked.bvh` and `walk.locked.contacts.json` | Optional leg IK result and its measurements, including the source BVH hash. |

Omit `--foot-lock` to write only the original BVH and report. The regular `generate --output outputs/walk.bvh` and `Pipeline.save` paths remain unchanged. The offline viewer also exports NPZ. Use that NPZ to prepare a pair later. Use `--models-dir` on both commands if your assets are outside `models/`. Choose a new output stem for a different take.

Plain BVH carries no model flags. A compatible BVH without a matching report still imports, with diagnostics explicitly unavailable. A missing or mismatched locked pair cancels that selection. A blank contact interval yields no speed measurement. **Measure in scene** uses the original flag times and the current world positions. After changing action timing or trimming a clip, generate a matching report for the edited motion before interpreting the result.

## Postprocessing

**Original.** The default sampler and export do not correct motion. To compare against raw inference, begin with a fresh NPZ generated without `--correct`. An NPZ already processed elsewhere cannot recover the unmodified predictions.

**MotionCorrection.** The existing `generate --correct` uses NVIDIA's optional native solver. It already handles ankle and toe contacts, joint constraints and root adjustment on the 30-joint skeleton. It requires the [separate native build](USAGE.md). The new extension does not require that build.

**Foot Lock.** The separate `blender --foot-lock` export uses NumPy and SciPy on the decoded pose. Within each sustained contact interval it integrates the horizontal translation shared by the active markers, recentres that trajectory and limits the requested ankle shift to 4 cm. The two boundary samples ease in and out next to swing frames. A two-bone IK solve changes thigh and shin rotations while preserving the original knee plane as the leg turns. It counter-rotates the ankle to preserve foot orientation. Root motion, arm rotations, timing and contact flags stay unchanged. No extra inference runs.

This is a soft lock. Rolling toes, unreachable targets and incorrect contact predictions can leave residual movement. Reach clamping can also shift ankle height slightly. The solver has no floor mesh, collision or anatomical joint-limit model. Review direction changes and takeoff frames. The [before/after report](../reports/blender/README.md) separates these measurements from MLX numerical parity.

## Retargeting

The importer creates a SOMA77 source armature. Start by matching rest poses, forward axes and leg lengths. Map by anatomical role. A SOMA `LeftLeg` is the thigh, while a common humanoid `LeftLeg` can mean the shin.

| SOMA77 | Rigify Basic Human | Common humanoid convention |
|:--|:--|:--|
| Hips | spine | Hips |
| Spine1 / Spine2 / Chest | spine.001 / .002 / .003 | Spine / Spine1 / Spine2 |
| Neck1 / Neck2 / Head | spine.004 / .005 / .006 | Neck / optional neck joint / Head |
| LeftShoulder / LeftArm / LeftForeArm / LeftHand | shoulder.L / upper_arm.L / forearm.L / hand.L | LeftShoulder / LeftArm / LeftForeArm / LeftHand |
| LeftLeg / LeftShin / LeftFoot / LeftToeBase | thigh.L / shin.L / foot.L / toe.L | LeftUpLeg / LeftLeg / LeftFoot / LeftToeBase |

Mirror left and right. For a different rig, resolve twist chains and nonmatching spine counts explicitly. Transfer rotation changes relative to the rest pose in a common space. Scale hip travel using leg-length ratios, bake a new action and inspect contacts again on the target.

The [Rigify experiment](../scripts/probe_rigify.py) drives 23 FK bones of the bundled Basic Human **metarig** on two walks. It tests orientation transfer and scaled hip displacement. It does not drive generated Rigify controls, validate contacts on a skinned character or implement automatic retargeting. The third column is a suggested starting point only. [Exact mapping and measurements](../reports/blender/rigify.json)

## Build from source

From the repository root with Blender 5.3 on your PATH, run the following.

~~~sh
mkdir -p dist
blender --command extension validate blender/kimodo_bvh
blender --command extension build --source-dir blender/kimodo_bvh --output-dir dist
~~~

The Blender extension is licensed under [GPL-3.0-or-later](../blender/kimodo_bvh/LICENSE.txt). It ships separately from the Python package.
