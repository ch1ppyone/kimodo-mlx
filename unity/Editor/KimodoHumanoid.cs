using System;
using System.Linq;
using UnityEditor;
using UnityEngine;

// Select a Kimodo FBX in the Project window. Only the selected import settings change.
public static class KimodoHumanoid
{
    [MenuItem("Assets/Kimodo/Configure Humanoid")]
    static void ConfigureSelected()
    {
        Configure(AssetDatabase.GetAssetPath(Selection.activeObject));
    }

    public static void Configure(string path) => Configure(path, false);

    internal static void Configure(string path, bool contacts)
    {
        var importer = AssetImporter.GetAtPath(path) as ModelImporter;
        if (importer == null || !path.EndsWith(".fbx", StringComparison.OrdinalIgnoreCase))
            throw new ArgumentException("Select a Kimodo FBX in the Project window.");

        var model = AssetDatabase.LoadAssetAtPath<GameObject>(path);
        var transforms = model.GetComponentsInChildren<Transform>(true);
        var names = transforms.ToLookup(t => t.name);
        var bones = HumanTrait.BoneName;
        for (int i = 0; i < bones.Length; i++)
            if (HumanTrait.RequiredBone(i) && names[bones[i]].Count() != 1)
                throw new ArgumentException("Expected one Kimodo bone named " + bones[i]);

        importer.animationType = ModelImporterAnimationType.Human;
        importer.avatarSetup = ModelImporterAvatarSetup.CreateFromThisModel;
        importer.importAnimation = true;
        // Key reduction can lower a lifted hem into a moving shin.
        if (model.GetComponentsInChildren<SkinnedMeshRenderer>(true).Any(r =>
            r.sharedMesh && r.sharedMesh.GetBlendShapeIndex(KimodoHemImport.Shape) >= 0))
            importer.animationCompression = ModelImporterAnimationCompression.Off;
        var description = importer.humanDescription;
        description.skeleton = transforms.Select(t => new SkeletonBone
        {
            name = t.name,
            position = t.localPosition,
            rotation = t.localRotation,
            scale = t.localScale
        }).ToArray();
        description.human = bones.Where(n => names[n].Count() == 1).Select(n => new HumanBone
        {
            boneName = n,
            humanName = n,
            limit = new HumanLimit { useDefaultValues = true }
        }).ToArray();
        if (contacts) ContactPose(model, importer, ref description);
        importer.humanDescription = description;
        importer.SaveAndReimport();
    }

    static void ContactPose(GameObject model, ModelImporter importer, ref HumanDescription description)
    {
        importer.importBlendShapes = true;
        importer.isReadable = true;
        importer.resampleCurves = true;
        importer.animationCompression = ModelImporterAnimationCompression.Off;
        var clips = importer.clipAnimations;
        if (clips.Length == 0) clips = importer.defaultClipAnimations;
        foreach (var clip in clips)
        {
            clip.lockRootHeightY = true;
            clip.keepOriginalPositionY = true;
        }
        importer.clipAnimations = clips;

        // Different actions start in different poses. Share a reference from the skin.
        var bind = new System.Collections.Generic.Dictionary<Transform, Matrix4x4>();
        foreach (var renderer in model.GetComponentsInChildren<SkinnedMeshRenderer>(true))
        {
            if (!renderer.sharedMesh) continue;
            var skin = renderer.bones;
            var matrices = renderer.sharedMesh.bindposes;
            for (int i = 0; i < skin.Length; ++i)
                if (skin[i]) bind[skin[i]] = renderer.transform.localToWorldMatrix * matrices[i].inverse;
        }
        var transforms = model.GetComponentsInChildren<Transform>(true);
        var names = transforms.ToLookup(t => t.name);
        Transform Joint(string name) => names[name].Single();
        Vector3 Position(string name) => bind[Joint(name)].GetColumn(3);
        var axis = Position("LeftUpperArm") - Position("RightUpperArm");
        description.upperArmTwist = description.lowerArmTwist = 0;
        description.upperLegTwist = description.lowerLegTwist = .25f;
        description.armStretch = description.legStretch = 0;
        description.hasTranslationDoF = true;
        for (int i = 0; i < transforms.Length; ++i)
        {
            var t = transforms[i];
            if (!t.parent || !bind.TryGetValue(t, out var matrix)) continue;
            var parent = bind.TryGetValue(t.parent, out var b) ? b.inverse : t.parent.worldToLocalMatrix;
            var local = parent * matrix;
            var bone = description.skeleton[i];
            bone.position = local.GetColumn(3);
            bone.rotation = local.rotation;
            if (t.name == "LeftUpperArm" || t.name == "RightUpperArm")
            {
                // Some characters are bound with arms down. Build a common T pose.
                bool left = t.name == "LeftUpperArm";
                var direction = Position(left ? "LeftLowerArm" : "RightLowerArm") - Position(t.name);
                var align = Quaternion.FromToRotation(direction, left ? axis : -axis);
                bone.rotation = parent.rotation * align * matrix.rotation;
            }
            description.skeleton[i] = bone;
        }
    }
}

// Keep the generated hem's linear glTF weights through the FBX import.
sealed class KimodoHemImport : AssetPostprocessor
{
    internal const string Shape = "KimodoHem";

    void OnPostprocessAnimation(GameObject _, AnimationClip clip)
    {
        if (!assetPath.EndsWith(".fbx", StringComparison.OrdinalIgnoreCase) ||
            !(assetImporter is ModelImporter importer) ||
            importer.animationCompression != ModelImporterAnimationCompression.Off) return;

        foreach (var binding in AnimationUtility.GetCurveBindings(clip))
        {
            if (binding.type != typeof(SkinnedMeshRenderer) ||
                binding.propertyName != "blendShape." + Shape) continue;

            var curve = AnimationUtility.GetEditorCurve(clip, binding);
            for (int i = 0; i < curve.length; i++)
            {
                AnimationUtility.SetKeyLeftTangentMode(curve, i, AnimationUtility.TangentMode.Linear);
                AnimationUtility.SetKeyRightTangentMode(curve, i, AnimationUtility.TangentMode.Linear);
            }
            AnimationUtility.SetEditorCurve(clip, binding, curve);
        }
    }
}
