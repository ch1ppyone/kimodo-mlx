# Animation on 13 character files

Kimodo MLX 0.3.0 · Apple M4 Max, 48 GiB · Blender 5.3 · Python 3.12 · MLX 0.32.5

[Usage](../../docs/USAGE.md#animate-a-character) · [Character and clip results](results.json) · [Blender geometry](blender.json) · [Validator diagnostics](validator.json) · [Generation timings and prompts](timing.json)

![Contact speed, floor crossings and export time by motion and rig](comparison.svg)

## What changed

One run of each of ten prompts on each of two checkpoints produced 20 source motions. Each motion went onto each of 13 files twice, with and without target Foot Lock. Both passes used the same saved motion. Each row below gives every export equal weight. The Blender counts give every frame equal weight.

| Measurement | Raw | Foot Lock |
| --- | ---: | ---: |
| Mean contact speed, both checkpoints | 5.03 cm/s | 2.74 cm/s |
| SOMA RP | 5.09 cm/s | 2.81 cm/s |
| ArdyRep | 4.97 cm/s | 2.67 cm/s |
| Mixamo FBX character, both checkpoints | 5.57 cm/s | 3.25 cm/s |
| Mesh more than 1 cm below rest minimum | 24,487 / 31,200 | 256 / 31,200 |
| Median export | 10.80 ms | 23.71 ms |
| 95th percentile export | 17.74 ms | 33.03 ms |

**Contact.** For each clip, we averaged horizontal speed over ankle and toe-base intervals flagged in contact at both ends by the source model. All 260 paired means fell, with a 45.5% reduction overall. This metric uses target joint coordinates. It cannot certify skin contact or that the prompt was followed. The earlier BVH study used different markers and clips.

**Floor.** Blender reimported every output and evaluated the skinned mesh at every frame at 30 fps. The floor is the lowest vertex of that character in its rest pose. All five residual cases were squats on four files (Wizard, Princess, CHAR-02 and Mixamo). The deepest remaining intersection was 20.1 cm. The test includes clothing and other skinned geometry. Foot Lock only uses lower-leg and foot vertices. Check deep squats visually. Peak clearance in the locked jump clips ranged from 0.68 to 1.45 cm for SOMA RP and 6.77 to 13.76 cm for ArdyRep. These are two specific samples.

**Timing.** We measured CPU retargeting, contact metrics and writing an embedded GLB to the local filesystem. Each character was prepared once. Each run used a new file, with cached sole geometry after the first locked clip. The timer excludes source loading, MLX inference, FBX conversion, file verification and Blender import. The first generation including pipeline construction took 4.68 s for SOMA RP and 3.20 s for ArdyRep in the same process. Subsequent nine calls per model had medians of 1.19 s and 1.19 s. MLX runs synchronize before reading elapsed times. Single-machine measurements, uncontrolled OS caches, no hardware minimum implied.

## From prompt to GLB in a fresh process

The [nine wheel runs](wheel.json) used a fresh Python 3.12 environment, 90 frames of a right-hand wave, 30 steps, seed 42, SOMA RP, Qwen and target Foot Lock. Each invocation started its own process. Wall time from macOS `/usr/bin/time -l` includes startup, local weight checks, inference, retargeting and export. OS file caches were uncontrolled. The three files for each setting matched byte for byte within that setting.

| Input and setting | Median time | Peak process footprint range |
| --- | ---: | ---: |
| Astronaut GLB, BF16 Qwen and FP32 motion | 2.49 s | 2.968–2.975 GB |
| Same GLB, streaming Qwen and INT8 projector and motion weights | 2.71 s | 0.914–0.923 GB |
| Mixamo FBX With Skin, BF16 Qwen and FP32 motion | 3.39 s | 2.975–2.984 GB |

The FBX time includes conversion through Blender. The process footprint describes the measured CLI process. It is not a combined Blender and Python memory budget. Streaming and quantization change the performance profile and may change the generated motion. These three short runs do not establish a universal memory bound.

## Inputs and coverage

- Eight [Vuena CC0 characters](https://github.com/Vuena/free-low-poly-characters-cc0/tree/2c7dcbfcbbc7ebd977e2713c8effc4a635acd363/GLB) share one 22-joint Mixamo-named skeleton. They have different meshes, including boots and long garments.
- [CHAR-02](https://github.com/UranusMinh/char-viewer/tree/d62fd0b8555fd264307e09b71a84020fc7967134) uses 41 joints, dotted side names, multiple meshes and 77 existing actions.
- [Mixamo Standard Walk FBX](https://github.com/aaronsnoswell/3DCharacter/tree/1902fb9674350f2b68b5a26b8eccd64570ac8dd4/Mixamo) supplied the skinned character. Blender imported the rest rig and exported a 41-joint GLB. The FBX converter keeps up to four weights per vertex. A separate motion-only FBX cannot supply a character.
- Three local variants of one test character cover 24 joints with a scaled parent, 53 joints, and a high-resolution 53-joint skin. No character files are distributed in this repository. Their input hashes are in the results.

The 13 files represent overlapping rig families. As a sensitivity check, giving one file from each family equal weight (Hero, CHAR-02, Mixamo and Test 53) gives 5.46 → 2.94 cm/s over 80 pairs. This is a compatibility sample, not a population estimate.

All 520 exports preserved prior animations and the original binary prefix, including the mesh and texture data. Maximum quaternion norm error was below 0.00000006. Khronos glTF Validator found no additional errors or warnings. Two zero-length mesh tangents already present in Test 24 remain in its 40 outputs. The other 480 outputs had no validator errors. These checks cover file structure and animation data, not artistic quality.

## Reproduce

From the repository root, prepare the Qwen and motion weights using the [guide](../../docs/USAGE.md). Place your self-contained characters in `outputs/rigs/`. Each stem identifies one asset. The benchmark uses Qwen BF16, motion FP32, 120 frames, seed 42, 30 steps, no constraints and no native correction. Prepare a fresh destination for each run.

~~~sh
python benchmarks/character_clips.py outputs/inputs
python benchmarks/characters.py outputs/rigs outputs/inputs outputs/exports
blender -b --factory-startup --disable-autoexec --python-exit-code 1 \
  --python scripts/check_character_blender.py -- outputs/exports
npm install --prefix outputs/validator --ignore-scripts gltf-validator@2.0.0-dev.3.10
NODE_PATH="$PWD/outputs/validator/node_modules" node benchmarks/validate_characters.cjs outputs/rigs outputs/exports
~~~

The validator compares every error and warning with the input, including its message and location. The Node package is only needed for that independent check. To verify the chart from the committed results offline, run `python benchmarks/figures/characters.py --check`. The full benchmark requires access to the original files. You can run the same procedure with a single character.
