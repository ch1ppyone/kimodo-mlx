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

    public static void Configure(string path)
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
        importer.humanDescription = description;
        importer.SaveAndReimport();
    }
}
