using System.Collections.Generic;
using UnityEngine;

// Add to the Animator before it binds a Kimodo contact clip.
[DefaultExecutionOrder(900), DisallowMultipleComponent, RequireComponent(typeof(Animator))]
public sealed class KimodoContacts : MonoBehaviour
{
    [Tooltip("World Y of the level floor, in metres.")]
    public float floor;
    [Tooltip("Walking and running only. Select walkable layers, or leave empty for a fixed floor.")]
    public LayerMask groundLayers;
    [Tooltip("Fit a walk or run from another Avatar to this rig. Requires readable skins.")]
    public bool adaptAvatar;
    KimodoGround ground;
    float supportY;
    int[][] faces;
    float length;

    // Animated by the calibrated clip. Only roll around each segment is restored.
    [HideInInspector] public Vector4 arms, legs;
    [HideInInspector] public Vector2 reach;

    public static HumanBodyBones[] Chains() => new[] {
        HumanBodyBones.LeftUpperArm, HumanBodyBones.LeftLowerArm, HumanBodyBones.LeftHand,
        HumanBodyBones.RightUpperArm, HumanBodyBones.RightLowerArm, HumanBodyBones.RightHand,
        HumanBodyBones.LeftUpperLeg, HumanBodyBones.LeftLowerLeg, HumanBodyBones.LeftFoot,
        HumanBodyBones.RightUpperLeg, HumanBodyBones.RightLowerLeg, HumanBodyBones.RightFoot
    };

    Transform[] joints;
    Transform hips;
    Animator actor;
    SkinnedMeshRenderer[] skins;
    Mesh mesh;
    readonly List<Vector3> points = new List<Vector3>();
    float footWeight;
    bool sampled;

    void OnAnimatorIK(int layer)
    {
        if (layer != 0) return;
        if (!actor) actor = GetComponent<Animator>();
        if (actor.isHuman)
            footWeight = Mathf.Max(actor.GetIKPositionWeight(AvatarIKGoal.LeftFoot),
                                   actor.GetIKPositionWeight(AvatarIKGoal.RightFoot));
    }

    // Avoid accumulating roll on culled frames or between fixed animation updates.
    void OnDidApplyAnimationProperties() => sampled = true;

    void LateUpdate()
    {
        if (sampled) Apply();
    }

    // For manual AnimationClip.SampleAnimation, call once after sampling.
    public void Apply()
    {
        sampled = false;
        if (!hips)
        {
            actor = GetComponent<Animator>();
            if (!actor.isHuman) return;
            hips = actor.GetBoneTransform(HumanBodyBones.Hips);
            joints = System.Array.ConvertAll(Chains(), actor.GetBoneTransform);
            skins = GetComponentsInChildren<SkinnedMeshRenderer>(true);
            faces = new int[skins.Length][];
            length = Vector3.Distance(joints[6].position, joints[7].position) + Vector3.Distance(joints[7].position, joints[8].position);
            supportY = floor;
            if (!mesh) mesh = new Mesh { hideFlags = HideFlags.HideAndDontSave };
        }

        for (int i = 0; !adaptAvatar && i < 8; ++i)
        {
            float roll = i < 4 ? arms[i] : legs[i - 4];
            if (Mathf.Abs(roll) < .0001f) continue;
            int j = i + i / 2;
            var bone = joints[j];
            var end = joints[j + 1];
            var rotation = end.rotation;
            bone.rotation = Quaternion.AngleAxis(roll, end.position - bone.position) * bone.rotation;
            end.rotation = rotation;
        }
        ProtectBlendAndIK();
        footWeight = 0;
        if (adaptAvatar)
        {
            if (surfaces == null) PrepareTransfer();
            Adapt();
            Resolve();
        }
        if (groundLayers.value == 0 || !Terrain())
        {
            steps?.Reset();
            LiftSoles();
        }
    }

    void ProtectBlendAndIK()
    {
        var lateral = joints[9].position - joints[6].position;
        var right = lateral.normalized;
        var forward = Vector3.Cross(right, Vector3.up).normalized;
        if (actor.runtimeAnimatorController && actor.IsInTransition(0))
        {
            // A crossfade can cut across the torso even with clear endpoints.
            float t = Mathf.Clamp01(actor.GetAnimatorTransitionInfo(0).normalizedTime);
            float blend = Mathf.Sin(t * Mathf.PI);
            for (int j = 0; j < 6; j += 3)
            {
                var direction = (joints[j + 1].position - joints[j].position).normalized;
                float down = Mathf.InverseLerp(.15f, .6f, -direction.y);
                float amount = (j == 0 ? -1 : 1) * blend * down;
                joints[j].rotation = Quaternion.AngleAxis(3.5f * amount, forward) * joints[j].rotation;
                var hand = joints[j + 2];
                hand.rotation = Quaternion.AngleAxis(-13f * amount * reach[j / 3], forward) * hand.rotation;
            }
        }
        if (footWeight <= 0 || lateral.sqrMagnitude < 1e-8f) return;
        float span = Vector3.Dot(right, joints[11].position - joints[8].position) / lateral.magnitude;
        float narrow = Mathf.InverseLerp(1.05f, .65f, span);
        for (int j = 6; j < 12; j += 3)
        {
            var old = joints[j + 2].rotation;
            float angle = (j == 6 ? -1 : 1) * footWeight * narrow * 1.35f;
            joints[j].rotation = Quaternion.AngleAxis(angle, forward) * joints[j].rotation;
            joints[j + 2].rotation = old;
        }
    }

    Transform[] shoulders;
    Vector3[] bases;
    void PrepareTransfer()
    {
        shoulders = new[] {
            actor.GetBoneTransform(HumanBodyBones.LeftShoulder) ?? joints[0],
            actor.GetBoneTransform(HumanBodyBones.RightShoulder) ?? joints[3]
        };
        bases = System.Array.ConvertAll(shoulders, t => t.localPosition);
        surfaces = new KimodoSurface[skins.Length];
        for (int i = 0; i < skins.Length; ++i)
        {
            if (!skins[i] || !skins[i].sharedMesh || skins[i].bones.Length == 0) continue;
            if (skins[i].sharedMesh.isReadable)
                surfaces[i] = new KimodoSurface(actor, skins[i]);
            else
                Debug.LogWarning("Enable Read/Write on the receiving skin for Kimodo self-contact checks.", skins[i]);
        }
        FindProps();
    }

    readonly Vector3[] props = new Vector3[2];

    void FindProps()
    {
        foreach (var skin in skins)
        {
            if (!skin) continue;
            var m = skin.sharedMesh;
            if (!m || !m.isReadable || skin.bones.Length == 0) continue;
            var weights = m.boneWeights;
            var verts = m.vertices;
            for (int i = 0; i < 2; ++i)
            {
                var hand = joints[3 * i + 2];
                int bi = System.Array.IndexOf(skin.bones, hand);
                if (bi < 0) continue;
                var bind = m.bindposes[bi];
                for (int v = 0; v < weights.Length; ++v)
                {
                    if (weights[v].boneIndex0 != bi || weights[v].weight0 <= .5f) continue;
                    var point = bind.MultiplyPoint3x4(verts[v]);
                    if (point.sqrMagnitude > props[i].sqrMagnitude) props[i] = point;
                }
            }
        }
    }

    // Transfer only the gait. Source roll, clothing and prop curves belong to a different skin.
    void Adapt()
    {
        var across = joints[9].position - joints[6].position;
        var right = Vector3.ProjectOnPlane(across, Vector3.up).normalized;
        var forward = Vector3.Cross(right, Vector3.up).normalized;
        var chest = (joints[3].position - joints[0].position).normalized;
        foreach (var skin in skins)
        {
            if (!skin || !skin.sharedMesh) continue;
            var id = skin.sharedMesh.GetBlendShapeIndex("KimodoHem");
            // The receiving hem was fitted on this skin. Foreign morph curves cannot drive it.
            if (id >= 0) skin.SetBlendShapeWeight(id, 100f);
        }
        for (int i = 0; i < 2; ++i)
        {
            int j = i * 3;
            float sign = i == 0 ? -1 : 1;
            shoulders[i].localPosition = bases[i];
            var arm = joints[j];
            var elbow = joints[j + 1];
            var hand = joints[j + 2];
            float reach = Vector3.Distance(hand.position, elbow.position);
            var outer = sign * chest;
            var armDir = (elbow.position - arm.position).normalized;
            var desired = armDir + outer * Mathf.Max(0, .27f - Vector3.Dot(armDir, outer));
            arm.rotation = Quaternion.FromToRotation(armDir, desired) * arm.rotation;
            var fore = (hand.position - elbow.position).normalized;
            var away = Vector3.Dot(outer, fore);
            if (away < -.08f)
            {
                var wanted = fore - away * outer - .08f * outer;
                elbow.rotation = Quaternion.FromToRotation(fore, wanted) * elbow.rotation;
            }
            var prop = hand.TransformVector(props[i]);
            if (prop.magnitude > reach * 1.6f)
            {
                var dot = Vector3.Dot(prop.normalized, outer);
                if (dot < .32f)
                    hand.rotation = Quaternion.FromToRotation(prop, prop + (.32f - dot) * prop.magnitude * outer) * hand.rotation;
            }
            var leg = joints[j + 6];
            var knee = joints[j + 7];
            var foot = joints[j + 8];
            var old = foot.rotation;
            var thigh = (knee.position - leg.position).normalized;
            var shin = (foot.position - knee.position).normalized;
            var bend = Vector3.Angle(thigh, shin);
            if (bend > 95)
                knee.rotation = Quaternion.RotateTowards(Quaternion.identity, Quaternion.FromToRotation(shin, thigh), bend - 95f) * knee.rotation;
            var dir = foot.position - leg.position;
            var x = Vector3.Dot(dir, right);
            var pad = .04f * length;
            leg.rotation = Quaternion.FromToRotation(dir, dir + (sign * pad - x) * right) * leg.rotation;
            var pole = foot.position - leg.position;
            var turn = Vector3.SignedAngle(Vector3.ProjectOnPlane(knee.position - leg.position, pole),
                                        Vector3.ProjectOnPlane(forward, pole), pole);
            leg.rotation = Quaternion.AngleAxis(Mathf.Clamp(turn, -35, 35) * Mathf.InverseLerp(15, 50, bend), pole) * leg.rotation;
            foot.rotation = old;
        }
    }

    KimodoSurface[] surfaces;

    int Crossings(int mask)
    {
        int bits = 0;
        for (int i = 0; i < skins.Length; ++i)
        {
            if (surfaces[i] == null || !skins[i] || !skins[i].enabled || !skins[i].gameObject.activeInHierarchy) continue;
            skins[i].BakeMesh(mesh, false);
            mesh.GetVertices(points);
            bits |= surfaces[i].Check(points, mask);
        }
        return bits;
    }

    // Prefer swivelling the knee around the hip-ankle line to moving the planted shoe.
    static readonly float[] angles = { 3, 8, 16, 26 };

    // Release a successful correction over several samples, checking the result again.
    readonly Quaternion[] thighOffset = { Quaternion.identity, Quaternion.identity };
    readonly Quaternion[] shinOffset = { Quaternion.identity, Quaternion.identity };
    readonly float[] shift = new float[2];

    void Resolve()
    {
        var across = joints[9].position - joints[6].position;
        var right = Vector3.ProjectOnPlane(across, Vector3.up).normalized;
        var forward = Vector3.Cross(right, Vector3.up).normalized;
        var wide = (joints[3].position - joints[0].position).normalized;
        for (int i = 0; i < 2; ++i)
        {
            var j = 6 + 3 * i;
            var old = joints[j + 2].rotation;
            thighOffset[i] = Quaternion.RotateTowards(thighOffset[i], Quaternion.identity, 3f);
            shinOffset[i] = Quaternion.RotateTowards(shinOffset[i], Quaternion.identity, 3f);
            joints[j].rotation = thighOffset[i] * joints[j].rotation;
            joints[j + 1].localRotation *= shinOffset[i];
            joints[j + 2].rotation = old;
            shift[i] = Mathf.Max(0, shift[i] - .015f * length);
            shoulders[i].position += (i == 0 ? -1 : 1) * wide * shift[i];
        }
        var all = Crossings(KimodoSurface.All);
        if (all == 0) return;
        for (int i = 0; i < 2; ++i)
        {
            int j = i * 3;
            var outer = i == 0 ? -1f : 1f;
            int armMask = KimodoSurface.Arm(i);
            if ((all & armMask) != 0)
            {
                var joint = shoulders[i];
                var pos = joint.position;
                var len = Vector3.Distance(joints[j].position, joints[j + 1].position)
                            + Vector3.Distance(joints[j + 1].position, joints[j + 2].position);
                for (int trial = 1; trial <= 9; trial++)
                {
                    float extra = .045f * len * trial;
                    if (shift[i] + extra > .41f * len)
                    {
                        joint.position = pos;
                        break;
                    }
                    joint.position = pos + outer * wide * extra;
                    if (Crossings(armMask) == 0)
                    {
                        shift[i] += extra;
                        break;
                    }
                    if (trial == 9) joint.position = pos;
                }
            }
            int mask = KimodoSurface.Leg(i);
            if ((all & mask) == 0) continue;
            var upper = joints[j + 6];
            var knee = joints[j + 7];
            var foot = joints[j + 8];
            var qu = upper.rotation;
            var qk = knee.rotation;
            var local = knee.localRotation;
            var qf = foot.rotation;
            var axis = (foot.position - upper.position).normalized;
            bool clear = false;
            foreach (float amount in angles)
            {
                for (int mode = 0; mode < 9; mode++)
                {
                    upper.rotation = qu;
                    knee.rotation = qk;
                    switch (mode)
                    {
                        case 0: upper.rotation = Quaternion.AngleAxis(amount * 2, axis) * qu; break;
                        case 1: upper.rotation = Quaternion.AngleAxis(-amount * 2, axis) * qu; break;
                        case 2: knee.rotation = Quaternion.AngleAxis(-amount, right) * qk; break;
                        case 3: upper.rotation = Quaternion.AngleAxis(-amount, right) * qu; break;
                        case 4: upper.rotation = Quaternion.AngleAxis(amount * outer, forward) * qu; break;
                        case 5: upper.rotation = Quaternion.AngleAxis(-amount * outer, forward) * qu; break;
                        case 6: upper.rotation = Quaternion.AngleAxis(amount, right) * qu; break;
                        case 7: knee.rotation = Quaternion.AngleAxis(amount, right) * qk; break;
                        case 8: knee.rotation = Quaternion.AngleAxis(amount * outer, forward) * qk; break;
                    }
                    foot.rotation = qf;
                    // The last correction is decaying. Bound the total, including that history.
                    if (Quaternion.Angle(upper.rotation, Quaternion.Inverse(thighOffset[i]) * qu) > 55f ||
                        Quaternion.Angle(knee.localRotation, local * Quaternion.Inverse(shinOffset[i])) > 35f) continue;
                    if (Crossings(mask) == 0)
                    {
                        clear = true;
                        break;
                    }
                }
                if (clear) break;
            }
            if (clear)
            {
                thighOffset[i] = upper.rotation * Quaternion.Inverse(qu) * thighOffset[i];
                shinOffset[i] *= Quaternion.Inverse(local) * knee.localRotation;
            }
            else
            {
                upper.rotation = qu;
                knee.rotation = qk;
                foot.rotation = qf;
            }
        }
    }

    KimodoSteps steps;
    float phase;
    int state;

    // Manual Animator.Update calls can advance several samples in one editor frame.
    float SampleInterval()
    {
        float dt = Time.deltaTime;
        if (actor.runtimeAnimatorController)
        {
            var current = actor.GetCurrentAnimatorStateInfo(0);
            float seconds = (current.normalizedTime - phase) * current.length;
            if (state == current.fullPathHash && seconds > 0 && seconds < .1f) dt = seconds;
            state = current.fullPathHash;
            phase = current.normalizedTime;
        }
        float frames = dt * 60;
        return frames > .99f && frames < 1.01f || frames <= 0 ? 1f : Mathf.Clamp(frames, .25f, 3f);
    }

    bool Terrain()
    {
        // Turn the full pose with a slope so the contact pass stays valid.
        float radius = Mathf.Max(.65f, length * 1.65f);
        var center = hips.position;
        center.y = supportY;
        ground ??= new KimodoGround();
        if (!ground.Probe(center, radius, groundLayers)) return false;
        bool Sample(Vector3 p, out RaycastHit hit)
        {
            p.y = supportY + radius;
            return Physics.Raycast(p, Vector3.down, out hit, radius * 2, groundLayers, QueryTriggerInteraction.Ignore);
        }
        var upright = hips.rotation;
        bool onSteps = false;
        if (Sample(joints[8].position, out var left) && Sample(joints[11].position, out var right))
        {
            if (skins.Length == 1 && skins[0] && skins[0].enabled && skins[0].gameObject.activeInHierarchy &&
                skins[0].sharedMesh && skins[0].sharedMesh.isReadable &&
                (ground.Flight(left, out var flight) || ground.Flight(right, out flight)))
            {
                if (surfaces == null) PrepareTransfer();
                if (surfaces[0] != null)
                {
                    var skin = skins[0];
                    int hem = skin.sharedMesh.GetBlendShapeIndex("KimodoHem");
                    float original = hem >= 0 ? skin.GetBlendShapeWeight(hem) : 0;
                    // The flat-ground hem curve does not anticipate a raised shin.
                    if (hem >= 0) skin.SetBlendShapeWeight(hem, 100);
                    skin.BakeMesh(mesh, false);
                    mesh.GetVertices(points);
                    faces[0] ??= mesh.triangles;
                    steps ??= new KimodoSteps(surfaces[0].soles, faces[0], joints, hips);
                    onSteps = steps.Place(flight, points, surfaces[0], skin, mesh, SampleInterval());
                    if (!onSteps && hem >= 0) skin.SetBlendShapeWeight(hem, original);
                }
            }
            var normal = (left.normal + right.normal).normalized;
            if (normal.y > .7f && normal.y < .9999f)
            {
                var swing = Quaternion.FromToRotation(Vector3.up, normal);
                hips.rotation = swing * hips.rotation;
            }
        }
        float low = float.PositiveInfinity;
        for (int i = 0; i < skins.Length; ++i)
        {
            var skin = skins[i];
            if (!skin || !skin.enabled || !skin.gameObject.activeInHierarchy || !skin.sharedMesh) continue;
            skin.BakeMesh(mesh, false);
            mesh.GetVertices(points);
            faces[i] ??= mesh.triangles;
            var rotation = skin.transform.rotation;
            var position = skin.transform.position;
            for (int j = 0; j < points.Count; ++j) points[j] = position + rotation * points[j];
            low = Mathf.Min(low, ground.Clearance(points, faces[i]));
        }
        if (!float.IsFinite(low))
        {
            hips.rotation = upright;
            return false;
        }
        // Margin in metres for float error at tread edges.
        var delta = .00008f - low;
        hips.position += Vector3.up * delta;
        steps?.Commit(onSteps);
        supportY = transform.position.y + delta;
        return true;
    }

    void LiftSoles()
    {
        float low = float.PositiveInfinity;
        foreach (var skin in skins)
        {
            if (!skin || !skin.enabled || !skin.gameObject.activeInHierarchy || !skin.sharedMesh) continue;
            // BakeMesh(false) already includes renderer scale. Reuse the buffers.
            skin.BakeMesh(mesh, false);
            mesh.GetVertices(points);
            var up = Quaternion.Inverse(skin.transform.rotation) * Vector3.up;
            float y = skin.transform.position.y;
            for (int i = 0; i < points.Count; ++i)
                low = Mathf.Min(low, y + Vector3.Dot(up, points[i]));
        }
        const float margin = .00003f;
        if (float.IsFinite(low) && (adaptAvatar || low < floor + margin))
            hips.position += Vector3.up * (floor + margin - low);
    }

    void OnDestroy()
    {
        if (!mesh) return;
        if (Application.isPlaying) Destroy(mesh);
        else DestroyImmediate(mesh);
    }
}
