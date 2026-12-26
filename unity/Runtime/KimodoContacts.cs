using System.Collections.Generic;
using UnityEngine;

// Add to the Animator before it binds a Kimodo contact clip.
[DefaultExecutionOrder(900), DisallowMultipleComponent, RequireComponent(typeof(Animator))]
public sealed class KimodoContacts : MonoBehaviour
{
    [Tooltip("World Y of the level floor, in metres.")]
    public float floor;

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
            if (!mesh) mesh = new Mesh { hideFlags = HideFlags.HideAndDontSave };
        }

        for (int i = 0; i < 8; ++i)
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
        LiftSoles();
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
        if (low < floor + margin)
            hips.position += Vector3.up * (floor + margin - low);
    }

    void OnDestroy()
    {
        if (!mesh) return;
        if (Application.isPlaying) Destroy(mesh);
        else DestroyImmediate(mesh);
    }
}
