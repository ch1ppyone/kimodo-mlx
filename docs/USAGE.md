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

### Rigify, VRM and Unity Humanoid

Use trusted Blender scenes and a local Blender executable. Blender 5.3 was used for the checks below.

~~~sh
BLENDER=/Applications/Blender.app/Contents/MacOS/Blender
kimodo-mlx animate --character hero.blend --blender "$BLENDER" \
  --clip walk.npz --foot-lock --stabilize --smooth --output hero-walk.glb
kimodo-mlx animate --character avatar.vrm --clip walk.npz --output avatar-walk.glb
kimodo-mlx animate --character hero.blend --blender "$BLENDER" \
  --clip walk.npz --foot-lock --output Kimodo-Walk.fbx
~~~

**Rigify.** Use a generated Human or Basic Human rig in the active scene with one armature driving all visible, selectable skinned meshes. The converter reads the rest pose and exports the selected meshes and deformation bones without saving the scene. The resulting GLB plays baked animation on `DEF-*` bones. The source IK/FK controls, drivers and actions stay in the original .blend. A self-contained GLB with the standard Rigify spine from `DEF-spine` to `DEF-spine.006` also works. Blender can export thighs and shoulders as separate roots. Kimodo keys those origins in the moving body frame. Inspect custom accessories, nonstandard face rigs and extra limbs manually.

**Editable Rigify controls · Experimental.** Use a fresh .blend output with one action. FK keys the rotation controls. IK keys the hands, feet and pole targets. The copy switches the [Rigify controls](https://docs.blender.org/manual/en/4.5/addons/rigging/rigify/rig_features.html), disables NLA playback and retains the preceding action. External references become absolute paths. The copy can contain the source file’s embedded scripts and local paths. Inspect it before sharing.

~~~sh
kimodo-mlx animate --character hero.blend --blender "$BLENDER" --clip walk.npz \
  --rigify-mode fk --foot-lock --stabilize --smooth --output hero-fk.blend
kimodo-mlx animate --character hero.blend --blender "$BLENDER" --clip walk.npz \
  --rigify-mode ik --foot-lock --stabilize --smooth --output hero-ik.blend
~~~

Start with FK for fidelity. On two walks reopened in Blender, the largest joint position difference from the GLB was 3.01 mm in FK and 33.23 mm in IK. Inspect elbows and knees even when the hands and feet look correct.

**VRM.** For .vrm and GLB with a VRM 0.x or 1.0 humanoid extension, the importer reads node indices from the embedded bone map. Explicit `--bone-map` entries take precedence. Use a standard GLB viewer for playback. The output is an animated GLB, with no VRMA conversion, expression tracking, spring simulation or MToon preview. Tests used five [CC0 avatars](https://github.com/PolygonalMind/100Avatars/releases) in VRM 0.x. Tests for 1.0 used constructed humanoid metadata on real meshes.

**Unity.** Use a fresh .fbx path and one action. Blender bakes at 120 fps with `--foot-lock` and 30 fps otherwise. The default FBX skeleton is connected and renamed for Humanoid. Pass `--fbx-skeleton source` to retain the source hierarchy. Existing actions, custom shaders and the source rig controls are outside the FBX export. Keep the GLB for multiple clips and original materials.

For playback on the same character, copy [KimodoGeneric.cs](../unity/Editor/KimodoGeneric.cs) and [KimodoHumanoid.cs](../unity/Editor/KimodoHumanoid.cs) into `Assets/Editor`. Import the FBX, leave **Resample Curves** on, select the FBX in the Project window and run **Assets → Kimodo → Configure Generic**. This creates a Generic Avatar, enables animation and blend shapes, disables animation compression and adds the `KimodoGenericLinear` label to that asset. The import helper applies linear tangents to local position and quaternion curves on labelled, uncompressed Generic FBXs. Remove the label and reimport to stop applying this transform fix. A separate hook handles `KimodoHem` as described below.

**Humanoid transfer is experimental.** For transfer between Avatars, use the default FBX skeleton and **Assets → Kimodo → Configure Humanoid**. This rebuilds the selected Avatar. The muscle conversion can change leg angles and ground clearance. The Unity 6000.7.1f1 check sampled a walk on 12 imports including seven Rigify scenes. A separate check transferred that walk between 124 ordered pairs of different character families and sampled 14,880 poses. Check other actions, root motion and contact accuracy in your own project.

### Humanoid contacts in Unity

Use this experimental path for walks and runs. A calibrated clip can drive its original character or another Humanoid with different proportions.

1. Export a single action with `--foot-lock --stabilize --smooth --fit-clothing` and the default Humanoid FBX skeleton. Use a fresh FBX for each action. For the closest transition match, use the same fitted mesh and hierarchy for both states.
2. Copy all three [Editor scripts](../unity/Editor) into `Assets/Editor` and all four [runtime scripts](../unity/Runtime) into `Assets/Runtime`. The runtime scripts use Unity’s built-in Physics module.
3. Select the FBX under Assets and choose **Assets → Kimodo → Create Humanoid Contact Clip**. This changes import settings on the selected asset, builds the Avatar from its skin bind pose, enables Read/Write and translation degrees of freedom, disables compression and bakes vertical root motion into the pose. A temporary Generic copy provides the reference for limb roll. The command removes that copy and writes a uniquely named `.anim` alongside the FBX.
4. Add **KimodoContacts** to the GameObject with the Animator before enabling the controller. Set **Floor** to the world Y of the level surface, in metres. Use the generated `.anim` in the Animator states. Keep Apply Root Motion on for the tested setup. Set IK Pass on the base layer for custom foot goals. We checked Foot IK both on and off.
5. The component runs after animation and IK. When sampling a clip manually outside the Animator, call `Apply()` once after `SampleAnimation`. Recreate the contact clip after changing its source FBX.

**Different Avatar.** Prepare the receiving character with the same contact importer once. Enable **Adapt Avatar** on its Animator’s KimodoContacts and assign the source `.anim` to the state. The receiving clip is unnecessary for playback. Existing imports need Read/Write enabled on the receiving mesh. Leave the option off for the original character to keep calibrated limb roll and animated clothing. The transfer pass fits the stance to the target legs, steers wrists using skinned prop reach and checks 16 body region pairs within each readable skin. It can change knee bend, shoulder position and stride. It holds a fitted `KimodoHem` at full weight during transfer. Separate clothing meshes are not checked against the body.

**Stairs and ramps.** Set **Ground Layers** to a dedicated layer containing only walkable colliders. Exclude the character and props. Set **Floor** near the starting surface for initial probing and fallback. An empty mask uses just that flat floor. Use one BoxCollider per tread, with local Y pointing up. The pass samples foot normals, tilts the pose on slopes and moves the hips vertically using the deformed mesh and tread edges.

**Regular stairs.** Use a single readable skinned mesh and equal horizontal BoxCollider treads that meet at the edges. Set the step depth along each box’s local X or Z axis. The component derives the direction, rise and run from neighbouring colliders. It projects each shoe about 50 ms ahead and fits its ankle and knee to the next support. Keep the four runtime scripts together. This path uses the full fitted `KimodoHem` shape on stairs, including on the original character. It rechecks the deformed triangles and keeps the original pose if no proposal passes. Other setups retain the existing whole-pose clearance pass.

**Ground checks.** Other collider types use vertex rays only. Keep fewer than 96 overlapping ground colliders within the probe. The game must still move its own root and physics capsule.

**Limits.** Use these options only for grounded locomotion. Both can pull airborne poses down. The stair fit prioritizes vertical clearance and smooth hip height. Shoes may slide horizontally, move between treads or rest on an edge. Watch for abrupt motion near landings, props below the soles and IK goals altered by final correction. Spiral stairs, irregular or moving steps and separate shoe meshes need independent checks. Read/Write keeps a CPU copy. Budget CPU time for skinning, hierarchy construction on the first transfer sample and repeated triangle checks during collisions. Validate each mesh and controller on the target device. [Measurements and limits](../reports/characters/README.md#humanoid-contacts-and-play-mode).

### Other skeletal conventions

Character retargeting is **Experimental**. File checks cover the specific exports below. A compatible bone name alone cannot establish that an engine accepts a file or that the skin looks right in motion.

| Input | Evidence and scope |
| --- | --- |
| Auto-Rig Pro | 36 original skinned FBX files from one project. All mapped 22 body roles and passed walk, jump and dance in Blender. For rigs with both regular and stretch chains, use an explicit `--bone-map` to resolve ambiguous joints. Authoring controls are outside this path. |
| Rigify | Deformation output on 14 fitted Basic Human scenes. Editable controls are **Experimental**. In addition to the Basic Human and Human checks, two new Basic Human rigs were generated in Blender 5.3. All four saved IK and FK walks reopened with 120 animated frames. |
| VRM 0.x / 1.0 | Five earlier 0.x files plus four [VRoid sample files](https://github.com/arkavo-org/VRMMetalKit/blob/main/LICENSE-MODELS.md) covering three avatars, one 0.x and three 1.0 exports. All eight additional walk and jump transfers retained VRM metadata. Version 1.0 remains **Experimental**. |
| UE4 Mannequin, UE5 Manny / Quinn | **Experimental** labels and body chains. No original Mannequin files or Unreal Editor import tests. See Epic’s [FBX pipeline](https://dev.epicgames.com/documentation/unreal-engine/fbx-animation-pipeline-in-unreal-engine) and [IK Rig workflow](https://dev.epicgames.com/documentation/unreal-engine/retargeting-bipeds-with-ik-rig-in-unreal-engine). |
| UniRig and Tripo | **Experimental**. Prefer a named humanoid layout such as [Mixamo](https://github.com/VAST-AI-Research/UniRig/blob/main/configs/skeleton/mixamo.yaml). [Numbered bones](https://github.com/VAST-AI-Research/UniRig/blob/main/src/data/order.py#L61-L74) are inferred only on clear, connected, Y-up bipeds. A rear chain or a short neck helper can now be distinguished on some layouts. On 22 anonymized skins, 21 mapped, including three from a Tripo workflow. For the [UniRig skeleton samples](https://github.com/VAST-AI-Research/UniRig/tree/main/examples/skeleton), one human hierarchy mapped and three nonhumans were rejected. These samples lack skin weights. Supply a bone map for ambiguous layouts. |
| Character Creator / ActorCore, Genesis 8 / 9, Bip01 | **Experimental** body labels and sample hierarchies. Verified 23 roles on each of two DAZ scene hierarchies and checked 23 Reallusion G3 labels. Original skinned exports still need testing. See the [test scope](../reports/characters/README.md#additional-rig-checks). |
| MMD | **Experimental** PMX 2.0/2.1 rest mesh, skeleton and skin weights. Synthetic fixtures only. |
| SMPL / SMPL-H / SMPL-X | **Experimental** body parameter import from NPZ. Tested synthetic inputs and repacked SOMA clips. No external capture files in this check. |

To keep the imported joint names and hierarchy during FBX export, add `--fbx-skeleton source`. The default is `unity`. Source mode retained all 85 bone names on one Auto-Rig Pro walk reimported into Blender. Axis conversions and bind transforms still pass through Blender. Verify them in your engine.

For PMX, supply `--character avatar.pmx`. The reader uses [8 cm per unit](https://github.com/powroupi/blender_mmd_tools/wiki/1-MMD-unit-in-real-world-units), reads triangles and diffuse colors, and approximates SDEF and QDEF with linear weights. It skips external textures, morphs, constraints, physics and animation. Standard humanoid hierarchy checks still apply. The parser reads through the bone section and leaves the remaining sections unvalidated.

For [SMPL-family parameters](https://github.com/vchoutas/smplx/blob/main/smplx/joint_names.py) use `--clip motion.npz` with a separate skinned target. Supply 2–300 frames at 30 Hz, Y up, radians and meters. Include `trans` or `transl` shaped (T, 3) and either `poses` shaped (T, 72/156/165) or `global_orient` (T, 3) with `body_pose` (T, 63/69). Only 22 body rotations and translation are used. The importer estimates the floor and contacts. It ignores body shape, expression and finger channels.

The two SOMA 1.2 models predict a [30-joint skeleton](https://github.com/nv-tlabs/kimodo/blob/main/docs/source/key_concepts/skeleton.md). The 77-joint expansion fills the finger chains from a fixed relaxed pose. Character exports rotate the wrists and keep the target finger pose. Detailed grasps need separate hand animation.

### Game actions in one GLB

Open the [offline action editor](../examples/action-editor.html) from a local checkout or source archive to edit a pack, save the JSON and copy a shell command. The editor runs in English or Russian. It does not execute the command. Use the [seven-action example](../examples/game-actions.json) from a source checkout or make a smaller JSON list. Each action needs a unique name and exactly one `prompt` or `clip`. NPZ paths resolve relative to the JSON file. For example, with `jump.npz` beside `moves.json`, use this list.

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
- **Selection** (`--best-of N`) runs N consecutive seeds starting at `--seed` (42 by default). It reports each candidate, its score and the selected seed when N exceeds one. The lowest score wins, with ties going to the earliest seed. Inference cost scales with N. The default rule uses mean sole drift when every take has measured sole intervals, otherwise marker drift. It adds twice the mean angular change, a penalty for relative stillness, and seam costs for loops. When all candidates have the same nonzero mesh coverage, it also adds 20 times the remaining pair crossings per sampled pose, including midpoints. The JSON `selection` object records which measurements were comparable. A missing measurement never counts as a clean mesh. It can prefer a less energetic action and cannot check whether a clip matches the text.

**Optional ranking model · Experimental.** With `--best-of 2` or higher, `--ranker model.json` scores the candidates using a local linear model. The JSON needs schema `kimodo-motion-rank-1`, target `human` or `sole_slip_cm_s`, the ordered [six features](../kimodo_mlx/ranker.py) and six finite numeric weights. The score is the dot product of the weights with log(1 + feature). If any take lacks contact measurements the whole group falls back to the standard rule. The CLI reports this fallback. No trained weights ship with the package. Training on sole motion alone cannot measure human preference.

### Bone names and limitations

Automatic matching understands Mixamo names with or without the `mixamorig:` prefix, common humanoid names and side suffixes such as `upperarm.l`. The importer orders the spine by ancestry, scales hip travel by leg length, and maps limb directions in the character's rest frame. Use one upright Y-up skeleton, a neutral rest pose and uniform positive scale. Multiple attached skins can share the skeleton with independent joint palettes. Remove unused armatures and skins before export. The node transforms must describe the bind pose. Extra helper joints inherit their parents. Only the editable Rigify path keys authoring controls. A static mesh needs skinning first.

Use `--bone-map roles.json` for nonstandard names. Keys are SOMA roles and values are exact, unique GLB joint names. An example mapping is `{"Hips":"BodyRoot","LeftLeg":"L_Thigh","LeftShin":"L_Calf"}`. Hips, Head, Arm, ForeArm, Hand, Leg, Shin and Foot are required, with Left and Right prefixes on each limb. Shoulder, ToeBase, Neck1, Neck2, Spine1, Spine2 and Chest are optional. If you override spine roles, supply the whole spine mapping. Fingers keep the character's rest pose.

### Target Foot Lock

`--foot-lock` first reduces horizontal drift with two-bone leg IK, tracks the moving contact patch on each skinned sole, then adjusts hip height using deformed lower-leg and foot vertices. It preserves horizontal hip travel and uses the source ankle and toe heights for airborne frames. This needs uncompressed dense positions, joint indices, inverse bind matrices and up to four weights per vertex. For deep crouches it checks upper-body vertices and extends the legs within reach while holding the ankles. Geometry with mixed thigh weights, extreme proportions and uneven terrain can still intersect the floor. The printed `marker_below_rest_cm` measures bone markers relative to rest. Blender's separate mesh measurement includes clothing. Check [results and limitations](../reports/characters/README.md) before relying on deep squats.

At export, Foot Lock replays the final moving legs and shoes at 32 subdivisions per original interval. The flat floor is the lowest rest vertex fully bound to the lower legs or feet. If needed, the exporter adds vertical corrections to hip and independent branch translations at 120 Hz, accounting for the curvature of the rotating legs between samples. Original rotation and morph tracks stay at 30 Hz. GLB readers must use each sampler's own timestamps. Lift changes can be visible on fast steps. Editable Rigify control baking still samples whole frames at 30 Hz.

`soles.playback` reports the number of replay samples and estimated maximum floor penetration in millimetres before and after the export correction. When present, `peak_lift_mm` measures its largest vertical adjustment. These are estimates before file encoding and engine-specific interpolation.

Use `--stabilize` for elbow and knee flips and for arms clipping through clothing. It first checks a rounded body volume and a convex approximation of the moving skin. When the character has usable skinned triangles, it samples the torso and upper thighs, including hems that follow the legs. It fits the front and sides of the body at each key and adjusts the upper arm and forearm separately.

When clearance repeatedly forces a hanging arm outward, the exporter can move the inner end of a clavicle along an arc around the chest. It keeps this attachment fixed in the torso frame for the entire take, restores the original arm swing where possible and checks the sleeve again. This preserves bone lengths and wrist orientation in world space. If the clavicle fit is unavailable and both relaxed arms have been pushed almost horizontal for most of the take, the exporter can reposition separate rigid shoulder shells. It estimates the overlap at each socket and caps the shift per side at 40% of shoulder width. It skips this fallback for triangles or blended weights connecting arm and torso. Rigs without suitable surface data use the initial guards.

The attachment uses a translation track in the new animation. Keep these tracks when importing. Retargeters that discard translations below the root may lose the fit. Check the neckline, transitions between actions and any intentional contacts with the body or a prop. The correction may widen a collar. Omit `--stabilize` to skip this pass.

The `arm_hits` and `skin_hits` counters describe the initial guards. When available, `stability.sleeve_wrist_shift_cm` measures peak wrist displacement from the profile fit, including any clavicle adjustment, before foot locking or loop closure. `stability.shoulder_shift_cm` reports the largest shoulder attachment shift when one was applied.

After foot locking and any loop blend, `--stabilize` checks the deformed triangles at each key and the midpoint of each interval. Up to 16 pairs cover the forearms and hands against the body, thighs, head and opposite arm, plus the lower legs and feet against each other, the opposite thigh, torso and arms. The solver can turn the upper arms and forearms, widen the stance or change squat depth. It smooths small adjustments over time and keeps a candidate only if it reduces the total number of pair crossings. A long projection weighted to a wrist can act as a lever. For contact with the head, the exporter first tries a smoothed wrist turn of up to 24° before moving the whole arm. Review the grip and any intentional contacts, especially on weapons and two-handed props.

Oversized boots may require extra space. The additional stance candidates use leg length and hip spacing. They keep each planted foot offset constant, preserve its orientation and reject a change in knee bend above 10° or a change in that correction above 4° per key. If the legs still intersect, the solver can swivel a bent knee about the line from hip to ankle. A trapped hem can trigger a pelvis tilt of up to 8° about the base of the spine. The tilt must preserve hand and foot positions at the keys. Each pass requires at least a 20% reduction in its target crossings. This cannot repair shoe vertices weighted to the wrong leg. Check the effect on the reach of a strike.

Every action and candidate includes a `quality` summary. Its status is `review` for flagged issues, `limited` if measurements are missing and no issues were found, or `ok` for no flags in the sampled checks. See `issues` and `unmeasured` even when an action wins. These editing thresholds flag residual mesh crossings, mean slide above 5 cm/s, contact hover or absolute landing offset above 1 cm, and sole penetration over 0.5 cm. Slide uses soles when available and joint markers otherwise. The thresholds are heuristics. They do not measure anatomy, prompt fidelity or artistic quality.

With `--foot-lock`, `soles` measures the skinned shoe patch on the prepared motion before optional clothing and playback corrections. It uses vertices within 5 mm of the lowest midpoint height on consecutive support keys. It tracks the same vertices, compensates for in-place travel, and reports a null speed if there are no intervals. A landing is the first marked support after at least one key with neither foot marked. Each event gives the zero-based frame and the signed gap of the lowest supporting shoe from the flat rest floor. A positive gap means the sole is above the floor. Results use source contact flags, with no terrain or moving platform inference.

The JSON field `intersections` reports the number of measurable pairs, crossing counts at keys and midpoints before and after this pass, and remaining counts by pair. Each pair counts once per sample. For example, `Lfore-body` means the left forearm or hand crossed the trunk, pelvis or upper thighs. `Rlow-torso` includes the right shin and shoe against the trunk or pelvis. Stance change is per foot. Corrections can move the wrists with the forearms. Dense meshes and long actions cost extra CPU time for every candidate in `--best-of`.

If the pass cannot run, `intersections.skipped` explains why. Earlier guards still apply. The test can miss touching or fully enclosed surfaces, contacts between samples, accessories and shape-key deformation. It may also flag clothing already intersecting in the rest pose. Inspect your final asset, especially after import into another tool.

#### Clothing and boot fitting

Use `--stabilize` to adjust the motion. To also adapt the character, add `--fit-clothing` and choose a new output file. This experimental option can change positions, normals, skin weights or triangle indices in the copy.

~~~sh
kimodo-mlx animate --character hero.glb --clip jump.npz --foot-lock --stabilize --smooth --fit-clothing --output fitted.glb
~~~

For Unity, use the same GLB input and a single action. Supply the Blender executable and a fresh FBX output path.

~~~sh
kimodo-mlx animate --character hero.glb --clip run.npz --foot-lock --stabilize --smooth --fit-clothing --blender /path/to/blender --output running.fbx
~~~

Install both [Unity Editor scripts](../unity/Editor) before importing the FBX. Enable **Import BlendShapes**. For Humanoid, select **Assets → Kimodo → Configure Humanoid**. On a model with the generated `KimodoHem` shape this also disables animation compression for the selected FBX so the curve keeps its keys. For Generic, choose **Assets → Kimodo → Configure Generic** to preserve the transforms between baked keys. The import script restores linear tangents only for `blendShape.KimodoHem` on uncompressed FBX clips. Other blend shapes retain their existing interpolation. Inspect the result on your destination Avatar.

For `--actions`, enable stabilization on every entry. The exporter chooses one fit for the entire batch after selecting the takes. **All actions in the output share the resulting mesh.** Only the rest pose and the new actions are checked. Inspect existing animations separately. Action quality scores and intersection counts describe the motion before fitting.

The exporter selects the repair from the geometry and skin weights. It tries a bounded set of changes scaled to the character's hip-to-ankle height. The `clothing.part` field identifies the selected repair.

| Part | Change | What to inspect |
| --- | --- | --- |
| `soft_hem` | Raise and sweep back a loose coat or adjust a skirt around the thighs. The lower rim can follow the nearer thigh while the pelvis retains the largest influence. | Check the drape, texture stretch and hem height. This is a fixed shape with skinning, without cloth simulation. |
| `hem` | Hollow a closed, beveled hip panel with a flat bottom quad. For a long robe the exporter can animate the lower rim to clear a passing shin and trailing heel. | Check the peak lift and whether your viewer imports animated morph targets. |
| `boots` | Taper a pair of tall, rigid cuffs while preserving the soles and shin contact. | Check the calf silhouette and the lowest point of each boot. |
| `boot_bridge` | Replace a small strip of triangles joining opposite feet with two closed patches. Only the triangle indices change. | Check textures and shading on the new faces. This only handles a narrow class of accidentally fused shoes. |

When `clothing.animated` is true the GLB has one new morph target and a linear weight track on each new action. The rim rises smoothly around the stride and returns towards the long rest shape when there is room. Each action reports the mean and shortest front drop in centimetres under `front_cm`. At high knee lifts the rim can briefly rise above half its original length. Older clips and viewers that ignore these tracks use the rest shape. Check the motion in the destination application. If a moving hem cannot pass the checks, the exporter can still choose a verified static fit.

Use an upright GLB with one skin, one mesh and one triangle primitive. The input limits are 1,800 selected keys and 128 nodes. Hem and cuff fits allow up to 10,000 vertices and 48,000 indices. The shoe bridge check allows 100,000 vertices and 360,000 indices. Existing morph targets and unsupported attributes such as tangents prevent fitting. Rigid hems and cuffs need uniform texture coordinates on the affected parts. Soft hems support varying UVs and blended skinning. The exporter skips ambiguous shapes.

Check `clothing.applied` first. On rejection the export retains the original mesh and `clothing.skipped` explains why. The `before` and `after` counts cover keys and midpoints of the selected actions. For a rigid hem they count left and right shin or shoe crossings with that panel. For cuffs they count boot crossings with the torso or pelvis. For soft hems and fused shoes they count all 16 measured region pairs. These last two repairs require fewer crossings overall and no new pair at any sampled pose, including rest. Other surfaces and times can still intersect.

If a fitted hem still leaves leg crossings, the exporter can adjust the stride using two-bone inverse kinematics. It tries a constant lateral offset for a narrow stance or a short adjustment during swing for a foot passing the pelvis. It keeps the pelvis path and bone lengths, limits each local rotation correction to 7° and its change between keys to 3°, and rejects changes that move a sole vertically by more than 0.1 mm at a key. The swing adjustment skips planted keys. It checks affected intervals at every eighth of a frame and rejects a new measured pair at any sample.

When present, `clothing.stride` lists the counts over all 16 region pairs per new action at keys and midpoints, immediately before and after stride correction. `before_240hz` and `after_240hz` include all seven interior samples per original interval. Counts can remain nonzero. A skipped check is reported as `stride_skipped`. Review the shoes, ground and any intentional contacts between samples.

For soft hems, `max_edge_change` is the maximum fractional change in edge length at rest and `follows_thigh` indicates a skin weight edit. For cuffs and soft hems, `peak_shift_cm` gives the largest rest displacement. Static rigid hems report the rim rise, flare and depth changes in centimetres. A bridge repair reports triangle counts under `removed` and `added`.

`--smooth` applies a three-frame filter before these corrections. It uses 0.7 when given without a number, takes values from 0 to 1 and defaults to off. Fast rotations receive less smoothing. The filter leaves vertical hip motion unchanged.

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
