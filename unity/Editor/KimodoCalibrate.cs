using System;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEngine;
using Object = UnityEngine.Object;

public static class KimodoCalibrate
{
    [MenuItem("Assets/Kimodo/Create Humanoid Contact Clip")]
    static void Selected() => Selection.activeObject = Create(AssetDatabase.GetAssetPath(Selection.activeObject));

    static AnimationClip Clip(string path) => AssetDatabase.LoadAllAssetsAtPath(path)
        .OfType<AnimationClip>().Single(c => !c.name.StartsWith("__preview__"));

    public static AnimationClip Create(string path)
    {
        if (!path.StartsWith("Assets/", StringComparison.Ordinal) ||
            !path.EndsWith(".fbx", StringComparison.OrdinalIgnoreCase) ||
            !(AssetImporter.GetAtPath(path) is ModelImporter importer) ||
            importer.defaultClipAnimations.Length != 1)
            throw new ArgumentException("Select a single-action Kimodo FBX under Assets.");

        KimodoHumanoid.Configure(path, true);
        var source = Clip(path);
        if (!source.humanMotion) throw new ArgumentException("Expected a valid Humanoid clip.");
        var temp = AssetDatabase.GenerateUniqueAssetPath("Assets/KimodoReference.fbx");
        GameObject target = null, reference = null;
        File.Copy(path, temp);
        try
        {
            // Recover the source roll from the same FBX without skinning it at runtime twice.
            AssetDatabase.ImportAsset(temp, ImportAssetOptions.ForceSynchronousImport);
            KimodoGeneric.Configure(temp);
            var raw = Clip(temp);
            target = Object.Instantiate(AssetDatabase.LoadAssetAtPath<GameObject>(path));
            reference = Object.Instantiate(AssetDatabase.LoadAssetAtPath<GameObject>(temp));
            var actor = target.GetComponent<Animator>();
            var hips = actor.GetBoneTransform(HumanBodyBones.Hips);
            Transform Find(Transform t)
            {
                var joint = reference.transform.Find(AnimationUtility.CalculateTransformPath(t, target.transform));
                if (!joint) throw new InvalidOperationException("Missing reference joint " + t.name);
                return joint;
            }
            var bind = Find(hips);
            var bones = Array.ConvertAll(KimodoContacts.Chains(), actor.GetBoneTransform);
            var refs = Array.ConvertAll(bones, Find);
            int steps = Mathf.RoundToInt(source.length * source.frameRate);
            var keys = Enumerable.Range(0, 8).Select(i => new Keyframe[steps + 1]).ToArray();
            for (int frame = 0; frame <= steps; ++frame)
            {
                float time = frame / source.frameRate;
                source.SampleAnimation(target, time);
                raw.SampleAnimation(reference, time);
                var align = hips.rotation * Quaternion.Inverse(bind.rotation);
                for (int i = 0; i < 8; ++i)
                {
                    int j = i + i / 2;
                    var delta = align * refs[j].rotation * Quaternion.Inverse(bones[j].rotation);
                    var axis = (bones[j + 1].position - bones[j].position).normalized;
                    float sin = Vector3.Dot(new Vector3(delta.x, delta.y, delta.z), axis);
                    float roll = 2 * Mathf.Rad2Deg * Mathf.Atan2(sin, delta.w);
                    float previous = frame == 0 ? 0 : keys[i][frame - 1].value;
                    keys[i][frame] = new Keyframe(time, previous + Mathf.DeltaAngle(previous, roll));
                }
            }

            var clip = Object.Instantiate(source);
            var bindings = new EditorCurveBinding[10];
            var curves = new AnimationCurve[10];
            for (int i = 0; i < 10; ++i)
            {
                string field = i < 4 ? "arms." : i < 8 ? "legs." : "reach.";
                bindings[i] = EditorCurveBinding.FloatCurve("", typeof(KimodoContacts), field + "xyzw"[i % 4]);
                curves[i] = i < 8 ? new AnimationCurve(keys[i]) :
                    AnimationCurve.Constant(0, source.length, PropReach(reference, refs, (i - 8) * 3));
            }
            AnimationUtility.SetEditorCurves(clip, bindings, curves);
            clip.name = Path.GetFileNameWithoutExtension(path) + " Contacts";
            string dest = AssetDatabase.GenerateUniqueAssetPath(Path.ChangeExtension(path, ".anim"));
            AssetDatabase.CreateAsset(clip, dest);
            return clip;
        }
        finally
        {
            if (target) Object.DestroyImmediate(target);
            if (reference) Object.DestroyImmediate(reference);
            AssetDatabase.DeleteAsset(temp);
        }
    }

    // Only steer a wrist during a blend if something extends well beyond the hand.
    static float PropReach(GameObject root, Transform[] bones, int start)
    {
        var hand = bones[start + 2];
        float length = Vector3.Distance(bones[start + 1].position, hand.position);
        float extent = 0;
        foreach (var renderer in root.GetComponentsInChildren<SkinnedMeshRenderer>(true))
        {
            var mesh = renderer.sharedMesh;
            int index = Array.IndexOf(renderer.bones, hand);
            if (!mesh || index < 0) continue;
            var weights = mesh.boneWeights;
            var points = mesh.vertices;
            var matrix = hand.localToWorldMatrix * mesh.bindposes[index];
            for (int i = 0; i < weights.Length; ++i)
                if (weights[i].boneIndex0 == index && weights[i].weight0 > .5f)
                    extent = Mathf.Max(extent, Vector3.Distance(hand.position, matrix.MultiplyPoint3x4(points[i])));
        }
        return Mathf.InverseLerp(1.5f * length, 2.5f * length, extent);
    }
}
