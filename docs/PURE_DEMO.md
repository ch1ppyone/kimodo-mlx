# Kimodo MLX — Pure Demo

Each GIF shows a single Kimodo generation from two angles. Both views plot the same 30 body landmarks from the 77-joint SOMA output. The renderer reads the joint positions directly. All ten motions come from text alone.

## Reproduce the motion

Use the source checkout with the dependencies and licensed files described in the README. Once the files are local, the following commands run offline. The first generates the jump from the standard checkpoint. The second runs all five prompts with both checkpoints, one clip per call. The third checks existing files without regeneration.

~~~sh
kimodo-mlx generate --model soma-rp-v1.2 --prompt "A person jumps over a small obstacle." --duration 3 --steps 50 --seed 87 --output outputs/jump.npz
python scripts/pure_demo.py --out outputs/pure-replay --check
python scripts/pure_demo.py --out outputs/pure-replay --reuse --check
~~~

| English input | Duration | Steps | Seed |
|---|---:|---:|---:|
| A person waves their right hand. | 3 s | 50 | 21 |
| A person walks forward naturally. | 5 s | 50 | 42 |
| A person runs and gradually stops. | 4 s | 40 | 13 |
| A person jumps over a small obstacle. | 3 s | 50 | 87 |
| A person dances energetically. | 4 s | 45 | 95 |

These are five predetermined cases from examples/demos.json. They reuse those prompts, lengths, seeds and step counts. The source clips for this display were generated separately with correction disabled. The older scripts/demos.py gallery enables correction and contains additional examples.

## What was measured

SOMA RP v1.2 and SOMA RP ArdyRep v1.2 run on MLX with FP32 motion, the BF16 text encoder, initial heading 0, batch size 1, no constraints and no correction. Each variant generated 570 frames at 30 Hz. The two variants use their own motion files. Each GIF shows every second source frame at 15 fps. Playback loops at the end of the take without blending the endpoints.

For each take, the verification script concatenates the C-order little-endian float32 bytes of root_positions, global_rot_mats and posed_joints in that order. It compares SHA-256 digests and settings with reports/pure_demo.json. Two independent processes on the same M4 Max matched for all ten takes. Different hardware or software may introduce small numerical differences. This verifies repeatability for the displayed cases. For comparisons against NVIDIA's reference use reports/NUMERICAL_PARITY.md.

## How the GIFs are rendered

The front and side cameras follow the pelvis horizontally and preserve vertical motion. Both cameras use a fixed viewing angle and scale throughout each clip. Mint marks the left limbs and amber the right. Ground ticks are half a metre apart. The head disc and floor line are visual guides. The obstacle in the jump prompt has no geometry.

There are no manual pose edits, extra animation tracks, contact fixes or transitions between frames. The skeleton can still slide or cross the ground. The GIFs illustrate individual samples. The numerical study uses a separate set of runs.

To render these GIFs locally, use the [current source tree](https://github.com/ch1ppyone/kimodo-mlx/tree/main) with the SOMA files installed. After verifying the ten clips above, run the following command.

~~~sh
python scripts/render_skeletons.py --source outputs/pure-replay --out outputs/skeletons
~~~

The renderer checks each motion hash before drawing the frames. Fonts and GIF encoding can vary by platform.

## Check the files

In the source checkout, run `python scripts/check_media.py` to verify the GIFs without loading the models. The GIF digests and motion digests cover different files. To replay just one variant, pass `--model soma-rp-v1.2` or `--model soma-rp-ardyrep-v1.2` to `scripts/pure_demo.py`. A single-model run writes a separate manifest. The `--reuse` mode reads existing arrays without changing any manifest.
