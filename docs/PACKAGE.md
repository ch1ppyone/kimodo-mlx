# Kimodo MLX

Generate 3D human motion from English prompts on Apple Silicon. Both NVIDIA Kimodo 1.2 SOMA RP checkpoints run locally on Metal. Export 77 joints at 30 Hz to BVH, NPZ or JSON, or inspect a clip in the offline 3D viewer.

[Source](https://github.com/ch1ppyone/kimodo-mlx) · [Installation](https://github.com/ch1ppyone/kimodo-mlx/blob/v0.3.0/docs/GITHUB_RELEASE.md) · [Blender](https://github.com/ch1ppyone/kimodo-mlx/blob/v0.3.0/docs/BLENDER.md) · [Numerical results](https://github.com/ch1ppyone/kimodo-mlx/blob/v0.3.0/reports/STUDY.md)

![An uncorrected SOMA RP jump from the front and side](https://raw.githubusercontent.com/ch1ppyone/kimodo-mlx/v0.3.0/media/soma-rp-v1.2/jump.gif)

## Animate a skinned character

Install `kimodo-mlx==0.3.0` on Apple Silicon with Python 3.12 or 3.13. Start with a skinned humanoid GLB.

~~~sh
kimodo-mlx download --text-encoder qwen
kimodo-mlx animate --character hero.glb --text-encoder qwen --prompt "A person waves." --foot-lock --output wave.glb
~~~

Use `--stabilize --smooth` for motion cleanup or `--loop --in-place` for a repeating gait. Add `--best-of 4` to rank four generations by physical measurements. Use `--actions` with the [example JSON](https://github.com/ch1ppyone/kimodo-mlx/blob/v0.3.0/examples/game-actions.json) to export seven actions in a single GLB. The new clips appear first and prior GLB animations stay intact. Use a fresh output path. For skinned FBX or generated Rigify .blend input, supply `--blender /path/to/blender`. Experimental character tools include VRM humanoid maps, single-action Unity Humanoid FBX, editable Rigify FK/IK and partial PMX and SMPL support. The source archive includes an offline pack editor at `examples/action-editor.html`. For Unity Generic on the same character, export with `--foot-lock --fbx-skeleton source`, copy KimodoGeneric.cs and KimodoHumanoid.cs into `Assets/Editor` and choose **Assets → Kimodo → Configure Generic**. For optional Humanoid contact correction, use the default FBX skeleton and copy the full `unity/Editor` and `unity/Runtime` folders from the source distribution into Assets. Choose **Assets → Kimodo → Create Humanoid Contact Clip**, add KimodoContacts to the Animator object and play the generated .anim. The contact importer enables Read/Write. For experimental locomotion on another calibrated Avatar, enable **Adapt Avatar**. Set **Ground Layers** to the walkable colliders for slopes or stairs. For per-foot stair placement, use one readable skinned mesh and a separate BoxCollider per regular tread. [Character guide](https://github.com/ch1ppyone/kimodo-mlx/blob/v0.3.0/docs/USAGE.md#animate-a-character) · [Character measurements](https://github.com/ch1ppyone/kimodo-mlx/blob/v0.3.0/reports/characters/README.md)

## First clip

### Qwen alternative

Install this build on Apple Silicon and run `kimodo-mlx demo --text-encoder qwen --download`. Subsequent calls can omit `--download`. Add `--encoder-bits 8` or `--encoder-bits 4` to pack the text model in memory. Motion quantization via `--motion-bits 4` or `8` remains experimental. [Ubaada](https://github.com/ubaada/kimodo-qwen-adapter) trained the [adapter](https://huggingface.co/ubaada/kimodo-qwen3-0.6b-adapter). This project supplies the native MLX implementation and integration. Qwen and the adapter carry Apache-2.0 declarations. Review the bundled ATTRIBUTION.md. The default instructions below use Llama.

Use native macOS on Apple Silicon with Metal and Python 3.12 or 3.13. Install the package in a fresh virtual environment. Review the [upstream terms](https://github.com/ch1ppyone/kimodo-mlx/blob/v0.3.0/ATTRIBUTION.md) before downloading the checkpoints and text encoder. These assets take about 17.5 GB and ship separately.

~~~sh
python -m pip install --upgrade kimodo-mlx==0.3.0
kimodo-mlx diagnose
kimodo-mlx demo --download
~~~

Omit `--download` to run offline after setup.

## Blender contact overlay

Install the [Kimodo BVH 0.2.0 extension](https://github.com/ch1ppyone/kimodo-mlx/releases/download/v0.2.1/kimodo_bvh-0.2.0.zip) separately in Blender. The [sample walk](https://github.com/ch1ppyone/kimodo-mlx/releases/download/v0.1.2/Kimodo-MLX-0.1.2-Walk.zip) works without downloading model weights. Open **N → Kimodo**, import `walk.bvh` and enable **Contact overlay**. Teal marks the left foot and amber marks the right. The dots show predicted contacts and leave joint motion untouched.

![Kimodo BVH in Blender 5.3 with the right foot in predicted contact at frame 94](https://raw.githubusercontent.com/ch1ppyone/kimodo-mlx/v0.3.0/docs/images/kimodo-bvh.png)

Generate your own walk and prepare a separate contact-corrected take for the extension.

~~~sh
kimodo-mlx generate --prompt "A person walks forward naturally." --duration 5 --steps 50 --seed 42 --output outputs/walk.npz
kimodo-mlx blender outputs/walk.npz --output outputs/walk.bvh --foot-lock
~~~

`walk.bvh` preserves the source. `walk.locked.bvh` applies optional leg IK after generation. Keep each BVH next to its contact report. [Compare the two passes](https://github.com/ch1ppyone/kimodo-mlx/blob/v0.3.0/reports/blender/README.md).

NVIDIA designed and trained Kimodo. This independent adaptation extends [NomaDamas/kimodo-mlx](https://github.com/NomaDamas/kimodo-mlx). Built with Meta Llama 3.
