using System;
using System.Linq;
using UnityEditor;
using UnityEngine;

// The label persists across reimports and leaves other tools' importer.userData intact.
public sealed class KimodoGeneric : AssetPostprocessor
{
    const string Label = "KimodoGenericLinear";

    [MenuItem("Assets/Kimodo/Configure Generic")]
    static void ConfigureSelected()
    {
        Configure(AssetDatabase.GetAssetPath(Selection.activeObject));
    }

    public static void Configure(string path)
    {
        if (!(AssetImporter.GetAtPath(path) is ModelImporter importer) ||
            !path.EndsWith(".fbx", StringComparison.OrdinalIgnoreCase))
            throw new ArgumentException("Select a Kimodo FBX in the Project window.");

        var asset = AssetDatabase.LoadMainAssetAtPath(path);
        var labels = AssetDatabase.GetLabels(asset);
        if (!labels.Contains(Label))
            AssetDatabase.SetLabels(asset, labels.Append(Label).ToArray());

        importer.animationType = ModelImporterAnimationType.Generic;
        importer.avatarSetup = ModelImporterAvatarSetup.CreateFromThisModel;
        importer.importAnimation = true;
        importer.importBlendShapes = true;
        importer.animationCompression = ModelImporterAnimationCompression.Off;
        importer.SaveAndReimport();
    }

    void OnPostprocessAnimation(GameObject _, AnimationClip clip)
    {
        if (!assetPath.EndsWith(".fbx", StringComparison.OrdinalIgnoreCase) ||
            !(assetImporter is ModelImporter importer) ||
            importer.animationType != ModelImporterAnimationType.Generic ||
            importer.animationCompression != ModelImporterAnimationCompression.Off ||
            !AssetDatabase.GetLabels(AssetDatabase.GUIDFromAssetPath(assetPath)).Contains(Label)) return;

        // Unity's cubic interpolation can push a sole through the floor between baked poses.
        var bindings = AnimationUtility.GetCurveBindings(clip).Where(b =>
            b.type == typeof(Transform) && (b.propertyName.StartsWith("m_LocalRotation.") ||
            b.propertyName.StartsWith("m_LocalPosition."))).ToArray();
        if (bindings.Length == 0) return;
        var curves = bindings.Select(b => AnimationUtility.GetEditorCurve(clip, b)).ToArray();
        foreach (var curve in curves)
        {
            var keys = curve.keys;
            for (int i = 1; i < keys.Length; i++)
            {
                float slope = (keys[i].value - keys[i - 1].value) / (keys[i].time - keys[i - 1].time);
                keys[i - 1].outTangent = keys[i].inTangent = slope;
            }
            curve.keys = keys;
        }
        AnimationUtility.SetEditorCurves(clip, bindings, curves);
    }
}
