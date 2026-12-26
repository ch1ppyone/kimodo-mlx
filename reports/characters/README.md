# Character transfer tests

## Hanging arms and thigh-weighted clothing

We transferred three saved SOMA RP motions to three original test characters with 22 Mixamo-style joints each. Every action has 120 keys at 30 fps. The table shows the mean absolute angle from the torso vertical to the shoulder-to-elbow segment in the frontal plane. It measures lateral arm spread and ignores forward swing. The dance includes intentional raises.

| Character | Walk | Jump | Dance | Forearm or hand crossings |
| --- | ---: | ---: | ---: | ---: |
| Nova | 15.0° | 17.2° | 29.4° | 0 / 720 |
| Mira | 15.1° | 17.2° | 29.3° | 0 / 720 |
| Atlas | 15.1° | 17.2° | 29.5° | 0 / 720 |

All three walks preserved the original arm swing without an additional sleeve correction. These characters were designed for motion tests. They share a joint convention and do not represent the variety of imported bodies.

### Stabilization on saved jumps

We exported each jump with `--foot-lock --stabilize --smooth 0.7` on 72 files from 14 joint hierarchies. These include variants of the same meshes. One file had no forearm or hand triangles, leaving 71 measurable files for both jumps. We reopened the GLBs and counted one crossing per arm per sample against the torso, pelvis and upper thighs combined. Each action has 120 keys at 30 Hz and 119 midpoints. The baseline uses the previous shoulder and sleeve fit.

| Jump | Key crossings before → after | Midpoint crossings before → after | Files with arm-body crossings after |
| --- | ---: | ---: | ---: |
| SOMA RP | 0 → 0 of 17,040 | 0 → 0 of 16,898 | 0 / 71 |
| SOMA RP ArdyRep | 27 → 0 of 17,040 | 30 → 0 of 16,898 | 0 / 71 |

**Wider coverage.** The full check uses 16 pairs of body regions. The table counts a crossing once per pair per sample. A pose can contribute to multiple pairs. The before column is measured directly before the final triangle pass, after the initial limb guards and foot locking. This differs from the previous build used for the arm comparison.

| Jump | Pair crossings before | Pair crossings after | Files with residual crossings |
| --- | ---: | ---: | ---: |
| SOMA RP | 4,821 | 1,702 | 8 / 71 |
| SOMA RP ArdyRep | 6,182 | 1,713 | 9 / 71 |

With the same 142 measurable jumps, the previous 0.3.0 candidate had 3,599 residual pair crossings. The new one had 3,415. A separate checker reopened the exports and found no sampled crossings involving arms. The remaining pairs involved lower legs or shoes against the torso or pelvis (3,348), the opposite thigh (53) or each other (14). These counts include rigid clothing. One sample can count toward several pairs.

**Initial rigid hem experiment.** The table above uses animation changes only. With the additional [clothing option](../../docs/USAGE.md#clothing-and-boot-fitting), one of 72 input files passed the geometry and motion checks for a two-action export. On that file, lower leg or shoe crossings with the panel fell from 261 and 274 to zero. Seven crossings between lower legs remained on the first jump. Both the fitted file and a rejected fit retained the ten original actions and passed glTF validation. The fit changes the silhouette. Existing actions were retained without a clearance check.

### Follow-up on clothing and shoes

We repeated the two-jump fit on the same 72 inputs using saved motions. We regenerated clips with residual crossings and reused earlier clean exports. One file could not be measured. On 65 files neither jump had remaining lower-leg or shoe crossings with the trunk after stabilization. Of the six files that still did, **four** accepted a common hem for both jumps, up from one in the initial experiment. These four are two character designs with two joint hierarchies each. Two other files still need work.

We also checked a single shape for a walk and both jumps on twelve files with separate rigid parts. All eight high-boot files (four character designs) passed, removing 568 boot crossings with the trunk. Both versions of the shorter hem passed, removing 1,993 leg crossings with that hem. Each retained seven crossings between the lower legs on one jump. The longer hem passed both jumps together but reverted to the original geometry when the walk was included.

| Previously affected clips | Previous fit | New stabilization | With optional geometry fit | Clips still affected |
| --- | ---: | ---: | ---: | ---: |
| Walk, 24 clips | 3,753 | 3,480 | 1,986 | 12 |
| SOMA RP jump, 8 clips | 1,702 | 1,596 | 120 | 6 |
| ArdyRep jump, 9 clips | 1,713 | 1,623 | 120 | 4 |
| Total, 41 clips | 7,168 | 6,699 | 2,226 | 22 |

The table counts region pairs on reopened GLBs at keys and midpoints. It covers the 41 previously affected clips across 25 files. Jumps use the two-action export. Walks use the three-action fit where available. Each motion is counted once. Of those 41 clips, 27 improved and 19 reached zero sampled crossings. The Khronos validator found no errors or additional warnings on 47 exports including separate and combined actions. Some boots changed by as much as 8.04 cm at the cuff. A clean sampled count does not guarantee a good silhouette, clearance between samples or correct behavior in pre-existing actions. Check [fitting limits](../../docs/USAGE.md#clothing-and-boot-fitting).

### Skinned clothing, long robes and fused shoes

We repeated the comparison on the same 41 previously affected clips from 25 GLBs. For each of 18 fitted files we now use **one mesh for the walk and both jumps**. We reopened all 54 of those actions and reused previous counts for unchanged files. Each event represents one intersecting region pair at a key or midpoint. The same issue can contribute many events over time.

| Motion | Previous optional fit | Updated optional fit | Affected clips |
| --- | ---: | ---: | ---: |
| Walk | 1,986 | 173 | 5 / 24 |
| SOMA RP jump | 120 | 14 | 2 / 8 |
| ArdyRep jump | 120 | 0 | 0 / 9 |
| Total | 2,226 | 187 | 7 / 41 |

Five files with skinned clothing represent four designs. Their counts fell from 962 to one remaining lower-leg pair. Rest positions shifted by up to 9.14 cm. On the long robe, both joint hierarchies passed all three motions together. The front drop shrank from 41 to 20.9 cm and the back to 29.4 cm. Inspect the new silhouette before accepting the export.

A two-jump check across all 72 inputs reused saved motion. Of 71 measurable files, 63 already had no measured crossings after stabilization. Four rigid and four skinned fits reduced the remaining events to 14 between lower legs on two files. The other input had no usable measurement.

Only one of the 72 files matched the fused-shoe repair. On that Tripo example, 11 triangles connected the two feet. Seven replacement faces closed the shoes separately. The walk went from 122 events to zero. A second walk with ArdyRep went from 164 to zero.

**Additional runs outside the table.** On four files with skinned clothing, counts fell from 275 to 119, 315 to one, 148 to one and 16 to zero. On the long robe, no candidate cleared the run and the export retained all 478 events. The Khronos validator found zero errors and no new warnings on 31 exports covering the combined actions, paired jumps and additional accepted fits. These tests cover sampled poses and selected body regions. They do not measure free cloth dynamics or validate arbitrary imported animations.

### Running in a shared outfit

We fitted four actions together on seven GLBs. Two files use the same robe with different joint hierarchies. Five files cover four skinned clothing designs. We reopened all 28 clips, applied the exported morph weights before skinning and checked 16 region pairs at each of 120 keys and 119 midpoints.

| Motion | Stabilized | After mesh fitting | After stride correction |
| --- | ---: | ---: | ---: |
| Run | 1,856 | 12 | 0 |
| Walk | 1,692 | 1 | 0 |
| SOMA RP jump | 1,062 | 0 | 0 |
| ArdyRep jump | 1,076 | 0 | 0 |

Counts represent a region pair crossing at a sampled pose. In the run, nine samples hit the pelvis under the robe across two hierarchies. Three more were lower-leg pairs on a skinned outfit. A short change to the swing path cleared the pelvis. A constant offset widened the stance while preserving planted foot velocities. The same solver cleared the one walking sample. Two additional rigs of another design had seven lower-leg crossings each on the SOMA RP jump, reduced to zero.

We reopened the 28 clips above and six additional walk and jump clips on those two rigs. Sampling the 120 keys and three interior times per interval gave 477 poses per clip, or 16,218 across nine GLBs. We found no crossings in the measured pairs. This targeted set includes repeated designs. Subframe sampling can miss brief crossings.

Across 18 paired clips on the five affected rigs, six changed. Maximum ankle displacement was 17.06 mm. The largest local rotation correction was 5.35° and its largest change between keys was 2.60°. The change in mean planted sole drift was below 0.000003 cm/s. At this stage a floor test found penetration up to 6.16 mm between keys, also present before stride correction. See the [subframe follow-up](#floor-clearance-and-unity-playback). The Khronos validator found no errors or additional warnings on the nine GLBs.

On the two robes the original front drop was 41 cm. The previous fixed fit left 20.9 cm during walking and failed on the run. The new shape keeps 39.9 cm at rest. The front averages 28.3 cm while walking and 28.1 cm while running. At the highest lift it briefly drops to 17.3 cm. The moving rim needs animated morph target support in the destination viewer.

**Unity robe check.** Unity 6000.7.1f1 imported four actions through Blender FBX on both hierarchies. We tested the first in Generic and Humanoid and the second in Generic with its original hierarchy. On each of 2,868 samples (keys and midpoints), we read the weight and compared the maximum vertex displacement from `BakeMesh` with the shape enabled and disabled. With animation compression off and linear tangents on `KimodoHem`, the maximum absolute weight error was below 0.000002 on a 0–1 scale. Maximum displacement magnitude error was below 0.0003 mm. Default interpolation with compression off had differed by up to 3.35 mm on the pilot run. This checks morph playback through FBX. The triangle and ground checks above use GLB playback.

**Tripo controls.** Three verified Tripo exports shared the same 24-key walk segment, including 23 midpoints. Two additional characters came from one project with the same 70-joint rig convention. Their feet were already separate. Stabilization alone reduced their counts from 35 and 46 to zero. On the fused example stabilization reduced 47 to 28 and fitting reduced 28 to zero. The two controls also had no sampled crossings across four saved jumps (956 poses). Only one fused source has been verified. The repair still requires one primitive, so the two multi-primitive controls were also inspected one primitive at a time.

**Motion set.** Six original 22-joint test characters shared the same 17 actions, including running, squats, punches, kicks and jumps. A separate mesh checker found zero crossings for the tested pairs on 12,240 exported keys and 12,138 midpoints. These characters share a joint convention. The result cannot predict the outcome on a different asset.

**Method.** Each region includes faces whose mean combined skin weight exceeds 50%. The checker tests edges against triangle interiors in both directions, excluding shared welded vertices. It reconstructs midpoints by interpolating local bone rotations and translations before skinning. The check can miss touching, enclosed surfaces, shape keys and brief crossings between samples.

### Floor clearance and Unity playback

We reused the 34 actions across nine GLBs above, including variants of the same designs. We measured the lowest skinned sole vertex relative to each rig's standing floor. A separate GLB reader interpolated local rotations and translations at 128 subdivisions per original 30 Hz interval. That denser grid exposed a 6.57 mm dip during a walk. The earlier quarter-frame check had measured 6.16 mm.

| GLB playback, 517,922 poses per pass | Previous | With subframe foot lock |
| --- | ---: | ---: |
| Deepest penetration | 6.567 mm | 0 mm |
| Clips with penetration over 1 mm | 23 | 0 |
| Intervals with penetration over 1 mm | 494 | 0 |
| Samples with penetration over 1 mm | 37,537 | 0 |
| Mean drift across 4,777 planted intervals | 1.03353 cm/s | 1.03353 cm/s |

The smallest measured clearance was 0.020 mm rounded. The maximum height change at a planted key was 0.075 mm. The correction adds vertical translation keys at 120 Hz where needed. A separate triangle test checked 16 region pairs at 240 Hz. It caught brief crossings missed at quarter frames. After refining the stride, none were found in 32,402 GLB poses. Khronos validation matched the nine input files with zero errors and 15 existing warnings.

We also sampled the imported clips inside Unity 6000.7.1f1 with `AnimationClip.SampleAnimation`, baked the skinned mesh with `SkinnedMeshRenderer.BakeMesh` and tested the same 16 region pairs in world space. The 240 Hz check includes the midpoints of the 120 Hz FBX bake.

| Unity import | Clips | Poses | Poses with crossings | Poses below floor | Deepest penetration |
| --- | ---: | ---: | ---: | ---: | ---: |
| Generic, source hierarchy, nine rigs | 11 | 10,483 | 0 | 0 | 0 mm |
| Humanoid, one robe run | 1 | 953 | 11 | 38 | 0.809 mm |

In the Generic pilot, cubic interpolation still produced a 0.64 mm dip on the robe run at 120 Hz. The [Generic import setup](../../docs/USAGE.md) applies linear position and rotation tangents and disables compression. Its minimum measured clearance was 0.0197 mm across the 11 clips. Humanoid converts the motion to muscles and remains experimental. The robe run had shin–torso crossings. These sampled checks cover the tested meshes and clips only. Other Avatars, transitions, game IK and times between samples need separate validation.

### Humanoid contacts and Play Mode

We repeated the robe run in Unity 6000.7.1f1. The original Humanoid import reproduced 11 poses with shin–torso crossings, 38 below the floor and a 0.809 mm peak dip. The [calibrated clip and component](../../docs/USAGE.md#humanoid-contacts-in-unity) reduced both counts to zero on the same 953 poses. These results require the generated Humanoid clip and the runtime component together.

| Ten clips on five characters, sampled at 240 Hz | Previous Humanoid import | Calibrated playback |
| --- | ---: | ---: |
| Poses with crossings in 16 region pairs | 368 / 9,530 | 0 / 9,530 |
| Poses below the bind floor | 1,309 / 9,530 | 0 / 9,530 |
| Maximum penetration | 5.159 mm | 0 mm |

The old importer used the first pose of each action as the Avatar reference. The contact importer recovers a shared reference from the bind matrices. It compares a temporary Generic import against the Humanoid clip and records the axial rotation difference for eight limb segments. The runtime component restores that roll, makes small adjustments during transitions and narrow IK stances, then measures the skinned mesh and raises the hips if necessary. The source character is also the destination in every case below.

| Play Mode, 120 Hz | Scenarios | Poses | In transition | Crossing poses | Below floor |
| --- | ---: | ---: | ---: | ---: | ---: |
| Foot IK off, 0.30 s fades | 40 | 13,400 | 700 | 0 | 0 |
| Foot IK on, 0.30 s fades | 40 | 13,400 | 700 | 0 | 0 |
| Additional 0.20 s and 0.40 s fades, Foot IK off | 40 | 3,880 | 1,420 | 0 | 0 |

Each set pairs a plain run with a scripted `OnAnimatorIK` pass. The latter moved stance targets laterally by up to 8 mm before weighting and used a horizontal ground plane. We checked callbacks, applied goals, ankle motion and actual transition state. The first two sets include walks, runs and both directions of `CrossFadeInFixedTime` after 1.10 s. Extra fades began at 0.60 and 2.35 s. We advanced the Animator in fixed steps, invoked LateUpdate and tested the resulting world-space meshes. The 30,680 samples include repeated segments and 490,880 region-pair checks. The median of 80 per-scenario mean contact pass times in the first two sets was 0.077 ms on the test Mac in headless Editor, including message dispatch and excluding the independent triangle checker.

A separate fresh import ran 180 frames through Unity's own update loop at a simulated 60 Hz. The robe character went from run to walk with both IK paths enabled, 17 transition frames and zero measured dips. This last check measured floor clearance only. These tests cover level ground and the specified motions. They do not establish collision-free playback for arbitrary avatars, transition phases, terrain or game logic.

### Humanoid transfer, slopes and steps

Five different characters supplied a walk and a run each. With [the transfer or ground options](../../docs/USAGE.md#humanoid-contacts-in-unity) enabled, we tested all 20 directed transfers on level ground. On each of four surfaces we ran all 25 source and receiver combinations. The slopes were ±12° and the stairs used 10 cm rises and 32 cm treads, built from BoxColliders. A separate mesh checker compared vertices against the analytic surface, tested triangle edges across risers and counted crossings in 16 region pairs.

| Unity 6000.7.1f1 Play Mode at 60 Hz | Scenarios | Poses | Crossings | Below surface including edges | Median pass time |
| --- | ---: | ---: | ---: | ---: | ---: |
| Other Avatar, flat | 40 | 9,560 | 0 | 0 | 1.08 ms |
| Original Avatar, stairs and slopes | 40 | 9,560 | 0 | 0 | 0.50 ms |
| Other Avatar, stairs and slopes | 160 | 38,240 | 0 | 0 | 1.58 ms |

The previous flat-floor component had 6,893 crossing poses on those same 40 level transfers. When used unchanged on the 40 original-Avatar terrain scenarios, it put shoe vertices below the surface in 5,166 poses, rising to 5,169 with edge checks. The new options target clearance. In 542 of 23,900 stair poses the nearest measured shoe vertex was over 30 mm above its tread, with a maximum of 96.51 mm. A triangle edge or other part of the mesh can support the pose. Peak hip movement reached 147.11 mm in one frame including forward travel. Expect uneven motion on stairs. This is a visual correction to the skeleton. The game controls root height and collision physics.

These 57,360 fixed-step samples use root motion with state Foot IK off. Timings are medians of scenario means in headless Editor, including dispatch and excluding verification. Each character had one skinned mesh. The tests reuse motions and do not establish continuous clearance or cover arbitrary outfits. In a separate Unity update-loop check, three transfers ran for 180 frames each with Foot IK and scripted IK enabled. A 0.30 s run-to-walk fade produced 17 transition frames per character. We measured zero crossing or below-surface frames across an ascent, a descent and an uphill ramp.

### Per-foot stair placement

We replayed the same 100 stair scenarios at 60 Hz with the [regular stair setup](../../docs/USAGE.md#humanoid-contacts-in-unity). Five source characters × five receivers × two gaits × two directions gave 23,900 poses, including 23,800 consecutive frame pairs. A short lookahead estimates the next tread under each ankle. The component tries knee and ankle poses, checks the deformed triangles and can switch the supporting leg. The final pass checks clearance against the actual colliders.

| Measurement | Previous whole-pose pass | Per-foot pass |
| --- | ---: | ---: |
| Crossing poses / below-surface poses | 0 / 0 | 0 / 0 |
| Nearest measured shoe vertex over 30 mm above its tread | 542 | 0 |
| Maximum nearest-vertex gap | 96.51 mm | 4.52 mm |
| Absolute vertical hip displacement over 80 mm in one frame | 493 | 0 |
| Peak absolute vertical hip displacement | 143.32 mm | 33.46 mm |
| 99th percentile of absolute change in vertical displacement | 99.35 mm | 6.83 mm |

With shoe triangle edges included, the distance to the closest support stayed between 0.0778 and 0.0824 mm around a 0.08 mm clearance margin. The median of scenario mean CPU times went from 1.80 to 3.08 ms. This measures the contact pass in headless Editor. Horizontal motion remains a limitation. For shoe vertices within 3 mm of a tread in two successive samples, mean horizontal travel per qualifying interval had a median of 6.01 mm and a peak of 200.36 mm. This includes changes of tread and does not isolate a planted phase.

Another 20 scenarios used rotated flights with 8 × 28 cm steps at 30 Hz and 12 × 36 cm steps at 90 Hz. All 4,780 sampled poses cleared the surface and the 16 region-pair checks. Three separate 180-frame transfers with Foot IK and scripted IK in Unity’s update loop included two ascents, one descent and 51 frames transitioning from run to walk. No crossing or penetration was measured. Results cover these clips, five single-skin characters and regular stairs.

### Contact, posture and strike checks

![Drift before and after transfer corrections, and keys with sampled crossings](transfer.svg)

The six-character comparison held the source motion and target mesh fixed. The raw comparison used default transfer without foot locking, smoothing or stabilization. All 102 clips showed lower mean sole drift after enabling those three options. Each clip has equal weight. The independent sole probe follows the same vertices on adjacent support frames. The mean across clips fell from 3.13 to 0.90 cm/s, with a final maximum of 2.06 cm/s. We counted 180 transitions from flight to predicted support, including running. The largest absolute landing offset was 4.73 mm.

A separate check compared the greatest displacement of the striking wrist, elbow, knee or ankle from its initial position relative to the hips. Across 48 strikes, the complete correction changed median reach by −0.76%. Individual changes ranged from −6.37% to +17.80%. Peak timing stayed the same in 44 clips and moved one frame later in four. Isolating the last mesh pass, all 48 peak frames stayed the same. The largest change was an uppercut on Kai, where the wrist moved 8.78 cm at peak to clear the head. Impact force is outside the scope of this test.

**Walking on other bodies.** We compared two 0.3.0 candidates on one saved walk. The 72 files include related meshes and different rig hierarchies. Angles use the frontal projection relative to the downward torso axis at 120 keys on both arms. Peaks are taken per file, then averaged over the stated subset.

| Walk measure | Previous fit | Current fit |
| --- | ---: | ---: |
| Mean arm angle across 72 files | 24.81° | 23.43° |
| Files with a peak over 45° | 8 | 4 |
| Mean angle on one broad body, two hierarchies | 80.8° / 82.5° | 36.1° / 35.1° |
| Mean peak on six short-arm variants with a hand attachment | 55.5° | 40.9° |
| All sampled pair crossings on 71 measurable files | 4,057 | 3,753 |
| Files with any residual crossing | 27 | 24 |

The broad body required 16.75 cm of lateral attachment shift on each side. Its shoulder shells are separate from the torso. Both remained in contact with the torso across 239 samples per side in each walk. The mean shoulder height metric was unchanged across the cohort. There were no sampled forearm or hand crossings against the body in 33,938 side samples. Some poses still have large angles. Inspect collars, grip direction and transitions between actions when evaluating a new character.

### Additional rig checks

- **Rigify.** Two more Basic Human rigs were generated in Blender 5.3 from our test meshes. We reopened all four IK and FK walk outputs and checked 35 deformation bones over 120 frames each. This checks animation and finite transforms. Artist-customized control rigs remain experimental.
- **VRoid.** Four [sample exports](https://github.com/arkavo-org/VRMMetalKit/blob/main/LICENSE-MODELS.md) cover three avatars and two VRM versions. Credits go to the pixiv VRoid Project and the sample authors in VRMMetalKit. Eight walks and jumps retained their metadata. The final pass reduced 523 key and 512 midpoint pair hits to zero. No sample assets are bundled.
- **Numbered bipeds.** With identifying labels removed, accepted mappings rose from 18 to 21 of 22 inputs. All 461 reference roles on accepted inputs matched. One extra toe had no reference. On three anonymized Tripo rigs, the earlier jump test had no remaining hits. The updated SOMA RP walk check went from 145 pair hits to 122, all on one rig with shoe vertices influenced by both legs. On that same rig, the ArdyRep walk retained 164. The [UniRig examples](https://github.com/VAST-AI-Research/UniRig/tree/main/examples/skeleton) yielded 19 roles on the human skeleton and three rejected nonhumans. Those files lack skinned geometry.
- **Metadata only.** On official [Genesis 8.1](https://github.com/daz3d/DazToUnity/blob/main/Test/QA-Test-Scene-01.duf) and [Genesis 9](https://github.com/daz3d/DazToRoblox/blob/main/DazLibraryFiles/People/Genesis%209/Characters/Genesis%209%20for%20Roblox%2001.duf) scene hierarchies, 23 roles and 22 ancestor relationships matched per figure. We checked 23 labels against the [Reallusion G3 mapping](https://github.com/Reallusion/cc_blender_tools/blob/main/rigify_mapping_data.py#L95). Full skinned DAZ and CC4 exports remain untested. DUF is not an input format.

### Generation compared with 0.2.1

![Qwen generation on an M4 Max across both motion checkpoints and two precision settings](generation.svg)

We used 32 fresh processes with three calls each, two prompts, seed 42, 90 frames and 30 steps. The candidate and final wheel shared byte-identical generation modules and asset manifest. All 48 paired motion outputs matched exactly. Repeated timings varied in both directions. The compact profile reached a median peak process footprint of 0.947 GB in 0.3.0 across eight processes, with a range of 0.926–1.029 GB. File validation and imports preceded timing, and OS file caches were retained. Character transfer, GLB writing and Llama are outside this comparison.

### Earlier transfer and foot checks

Across the 216 SOMA RP walk, jump and dance exports, the three foot metrics stayed unchanged from the previous pass. The largest measured bone-length error was below 0.006 mm. The glTF validator found no new errors or warnings. The clavicle fit can widen a neckline and requires an importer that keeps joint translation tracks. See [usage](../../docs/USAGE.md#target-foot-lock).

## Earlier torso-only sleeve test

We compared the previous stabilizer with the first version of the skin profiles on the same saved motions. Each jump used 120 frames at 30 fps. There were 72 inputs with 14 joint hierarchies, including variations of the same characters. One had no triangles assigned to the forearm and hand regions. Each row covers 71 files × two arms × 120 frames. The ArdyRep jump was evaluated after the correction was tuned.

| Jump | Arm and frame pairs with a crossing before | After | Files with a crossing after |
| --- | ---: | ---: | ---: |
| SOMA RP | 9,782 / 17,040 | 0 / 17,040 | 0 / 71 |
| SOMA RP ArdyRep | 7,208 / 17,040 | 19 / 17,040 | 5 / 71 |

We reopened the GLBs, applied skin weights at every key and tested edges against triangles in both directions. A face belongs to a region when its mean combined weight for that region exceeds 50%. We compared each forearm and hand with the hips, spine and chest, skipping faces that shared a welded vertex. This check misses contacts between keys, tangencies, shape changes and other body parts. It counts crossings, without scoring the visual quality of a gesture.

On four development characters, the walk, jump and dance went from 2,352 flagged observations to zero out of 2,880. The additional wrist displacement averaged 6.75 cm and peaked at 29.18 cm. On a separate broad character and its Rigify variant, the first jump cleared on both rigs, while 64 of 480 dance observations and three of 480 walk observations still had crossings. Review wide characters and intentional hand contacts in the viewer.

In the 216 SOMA RP walk, jump and dance exports, all three foot metrics below were unchanged from the previous stabilizer on those same inputs. Median transfer and write time was 91.8 ms on an M4 Max. The glTF validator found no new errors or warnings. The four development GLBs also reopened in Blender 5.3 with 12 actions. Private meshes and generated clips are excluded.

## Earlier study with 777 exports on 72 skinned files

![Sole slip, mean gap, sampled arm collisions and bake time](rigs.svg)

The matched study replayed 20 saved 120-frame clips from both checkpoints on 33 inputs. We used 14 source files, 14 Rigify versions and five VRM 0.x avatars. Both passes enabled foot locking, stabilization and smoothing at 0.7. Each export contributes one value. Timing covers transfer and GLB writing on an M4 Max, excluding model inference and independent checks. [Aggregate data by motion](rigs.json) · [Input coverage](../../docs/USAGE.md#other-skeletal-conventions)

| Measurement on 660 matched exports | Earlier pass | Updated foot solver |
| --- | ---: | ---: |
| Mean drift of supporting sole vertices | 4.48 cm/s | 1.67 cm/s |
| Mean gap under the supporting foot | 1.42 cm | 0.022 cm |
| Exports with mean support gap above 2 cm | 184 | 0 |
| Largest mean support gap | 6.69 cm | 0.77 cm |
| Mean drift of joint markers | 2.53 cm/s | 2.20 cm/s |
| Mean change in angular speed | 1.023°/frame² | 1.105°/frame² |
| Median transfer and write time | 41.1 ms | 67.8 ms |

The [sole probe](../../scripts/sole_probe.py) follows weighted vertices at the bottom of each foot during predicted contact. The solver and the probe both use contact flags and mesh geometry. This comparison measures foot placement, with no human ratings. It cannot establish realism. Lower slip came with higher angular change and longer export times.

An additional 36 Auto-Rig Pro exports from one project and three skinned FBX files from a Tripo workflow each received a walk, jump and dance from SOMA RP. Across the 72 files we counted 14 distinct ordered joint-name and parent sequences. The test reuses meshes, skeletons and motions.

Blender 5.3 reopened 216 GLBs and sampled every frame. None of the 25,920 samples fell more than 1 cm below the corresponding rest mesh. Khronos glTF Validator produced the same error and warning lists before and after transfer. Two tangent errors on one source file remained. Private character files and their generated motions are excluded.

### Arm clearance

For six files and three actions, we sampled every eighth frame and tested up to 320 forearm and hand edges on each side against skinned torso triangles. Before foot locking, the number of arm samples with at least one intersection fell from 224 to 108 out of 540. The total number of crossing edges fell from 4,599 to 3,136. One file still had hits in 82 of 90 samples. Its wave got worse, from 936 to 980 crossing edges. Wrist displacement from the previous pass averaged 4.0 cm. These sparse triangle checks are separate from the solver's approximate contact counters.

### Ranking and editing

A model trained on 1,458 automatic sole comparisons selected the lowest-drift take in 29 of 42 four-seed groups. The default rule found 33, and selecting by the joint marker alone found 27. The learned score and default rule chose the same take in 34 groups. Average sole drift was 1.028 and 1.038 cm/s respectively. The 56 saved clips were reused on three other characters. Training used no human votes. The standard rule remains the default.

For editable Rigify output we compared 19 deformation joint positions per frame on two 120-frame walks, after reopening the .blend copies. Maximum hand and foot error was below 0.19 mm. On the full Human rig one knee differed by 33.22 mm in IK. Unity 6000.7.1f1 sampled 124 directed walk transfers between different avatar families across 12 FBX imports. The 14,880 poses had finite values. Neither check covers all actions or gameplay behavior.

## Earlier study on 13 files

The following measurements and charts describe earlier versions of the correction algorithms. Rerunning the current exporter will produce different values.

Kimodo MLX 0.3.0 · Apple M4 Max, 48 GiB · Blender 5.3 · Python 3.12 · MLX 0.32.5

[Usage](../../docs/USAGE.md#animate-a-character) · [Character and clip results](results.json) · [Blender geometry](blender.json) · [Validator diagnostics](validator.json) · [Generation timings and prompts](timing.json)

![Three passes on the same inputs and a separate four-seed study](gameplay.svg)

## Target corrections

We replayed the same 20 saved motions on the same 13 files with updated Foot Lock, limb stabilization and smoothing at 0.7. This adds 260 Blender imports to the original 520. No loops or seed selection were used for this comparison.

| Measurement | Earlier Foot Lock | Updated pass |
| --- | ---: | ---: |
| Mean contact speed per export | 2.74 cm/s | 2.71 cm/s |
| Frames deeper than 1 cm below rest height | 256 / 31,200 | 0 / 31,200 |
| Worst depth below rest height | 20.10 cm | 0.039 cm |
| Median export time | 23.71 ms | 40.44 ms |
| 95th percentile export time | 33.03 ms | 54.03 ms |

The new pass checks upper-body geometry during deep crouches and raises the hips as far as leg reach allows. Princess still crossed the floor by 0.39 mm. The ground is flat. Clearance on new rigs depends on skin weights, limb lengths and the motion. Comparing two passes cannot isolate the effect of smoothing.

At the arm correction stage, 2,876 out of 62,400 arm observations intersected a rounded torso volume before correction and zero after. Each arm counts once per frame. The test samples nine points from elbow to wrist. It does not check the actual body surface, the fingers or clothing. The guard stops at 20 degrees. No new glTF validator errors or warnings appeared.

[Updated timings and arm observations](polished/results.json) · [Blender geometry](polished/blender.json) · [Validator diagnostics](polished/validator.json)

## Motion loops

We reloaded 156 animation tracks from 13 multi-action GLBs for walking forward, running and walking backward. The files cover both checkpoints and both travel modes. All 78 in-place tracks had identical first and last hip positions. With travel enabled, the end position differs by the reported horizontal displacement.

Using serialized float32 keys and timestamps, the largest boundary difference was 0.00057 cm/s for hip velocity and 0.00065 degrees/s for local angular velocity. Median contact drift was 5.85 cm/s across these cycles. A continuous seam can still have sliding feet. Enable looping in the engine and accumulate travel or apply the matching ground speed. [Per-track measurements](cycles.json)

## Choosing a take

The [seven prompts](../../examples/game-actions.json) ran on both models with Qwen BF16, motion FP32, 30 steps and seeds 42–45. We reused those 56 motions on Test 53, Mixamo, Robot and Astronaut. The latter two share a skeleton. Each of the 56 four-way selections used the same target corrections. Idle, Walk and Run used in-place loops. Other actions used all 120 frames.

The rule selected a different seed than 42 in 43 of 56 groups. Compared with always using seed 42, average contact drift fell from 3.16 to 2.52 cm/s and mean angular speed fell from 2.33 to 2.13 degrees/frame. The rule directly optimizes drift and can prefer slower takes. These figures do not demonstrate better prompt alignment or human preference.

The [score](../../kimodo_mlx/quality.py) adds contact speed in cm/s, twice the mean change in angular velocity in degrees/frame², and a penalty up to 20 for speeds below half the median moving take. A missing contact measurement costs one more than the highest measured drift in the group. With no measured contacts, this term is zero. Loops also include 0.1 times the hip velocity discontinuity in cm/s and 0.01 times the angular discontinuity in degrees/s. It is an uncalibrated ranking within one action. [All 224 candidate measurements](ranking.json)

![Baseline contact speed, floor crossings and export time by motion and rig](comparison.svg)

## Baseline before the crouch correction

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

**Floor.** Blender reimported every output and evaluated the skinned mesh at every frame at 30 fps. The floor is the lowest vertex of that character in its rest pose. All five residual cases were squats on four files (Wizard, Princess, CHAR-02 and Mixamo). The deepest remaining intersection was 20.1 cm. The test includes clothing and other skinned geometry. This baseline only used lower-leg and foot vertices. Check deep squats visually. Peak clearance in the locked jump clips ranged from 0.68 to 1.45 cm for SOMA RP and 6.77 to 13.76 cm for ArdyRep. These are two specific samples.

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
python benchmarks/characters.py outputs/rigs outputs/inputs outputs/exports --polish
python benchmarks/cycles.py outputs/rigs outputs/inputs outputs/cycles.json
blender -b --factory-startup --disable-autoexec --python-exit-code 1 \
  --python scripts/check_character_blender.py -- outputs/exports
npm install --prefix outputs/validator --ignore-scripts gltf-validator@2.0.0-dev.3.10
NODE_PATH="$PWD/outputs/validator/node_modules" node benchmarks/validate_characters.cjs outputs/rigs outputs/exports
~~~

Omit `--polish` to compare raw and locked exports on the current code. The archived baseline used the earlier Foot Lock implementation. For a fresh ranking run, use `kimodo-mlx animate --character hero.glb --actions examples/game-actions.json --text-encoder qwen --steps 30 --seed 42 --best-of 4 --foot-lock --stabilize --smooth --output hero-actions.glb` and repeat with the second model and the other characters. Redirect stdout to JSON to retain candidate scores.

The validator compares every error and warning with the input, including its message and location. The Node package is only needed for that independent check. To verify the chart from the committed results offline, run `python benchmarks/figures/characters.py --check` and `python benchmarks/figures/gameplay.py --check`. The latter also recomputes all rankings. The full benchmark requires access to the original files. You can run the same procedure with a single character.
