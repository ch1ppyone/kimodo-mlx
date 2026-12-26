using System;
using System.Collections.Generic;
using UnityEngine;
using Bone = UnityEngine.HumanBodyBones;

// One readable skinned mesh. The hierarchy is built once in the bind pose and
// refitted to BakeMesh vertices on each trial. Pair bits follow crossings.py.
sealed class KimodoSurface
{
    enum Part { Torso, Head, LFore, RFore, LUpper, RUpper, LThigh, RThigh, LLow, RLow, Body, LArm, RArm, Skip }

    static readonly (Part a, Part b)[] Pairs = {
        (Part.LFore, Part.Body), (Part.RFore, Part.Body),
        (Part.LFore, Part.Head), (Part.RFore, Part.Head),
        (Part.LFore, Part.RFore), (Part.LFore, Part.RUpper), (Part.RFore, Part.LUpper),
        (Part.LLow, Part.RLow), (Part.LLow, Part.RThigh), (Part.RLow, Part.LThigh),
        (Part.LLow, Part.Torso), (Part.RLow, Part.Torso),
        (Part.LLow, Part.LArm), (Part.LLow, Part.RArm),
        (Part.RLow, Part.LArm), (Part.RLow, Part.RArm)
    };

    public const int All = 0xffff;
    // Bits in Pairs order, including lower leg against either arm.
    public static int Arm(int side) => side == 0 ? 0x5035 : 0xa05a;
    public static int Leg(int side) => side == 0 ? 0x3580 : 0xca80;

    // Internal nodes have their left child immediately after them in the array.
    struct Node
    {
        public int right, face, parts;
        public Vector3 min, max;
    }

    readonly Node[] tree;
    readonly int[] triangles, weld;
    List<Vector3> points;

    public readonly int[] soles;

    public KimodoSurface(Animator actor, SkinnedMeshRenderer skin)
    {
        var mesh = skin.sharedMesh;
        if (!mesh || !mesh.isReadable) throw new ArgumentException("Expected a readable skin mesh.");
        triangles = mesh.triangles;
        var rest = mesh.vertices;
        var seam = new Dictionary<Vector3Int, int>();
        weld = new int[rest.Length];
        for (int i = 0; i < rest.Length; ++i)
        {
            var key = Vector3Int.RoundToInt(skin.transform.TransformVector(rest[i]) * 1e6f);
            if (!seam.TryGetValue(key, out weld[i])) seam[key] = weld[i] = i;
        }

        var role = Roles(actor, skin.bones);
        var weights = mesh.boneWeights;
        if (weights.Length != rest.Length) throw new ArgumentException("Missing skin weights.");
        soles = new int[weights.Length];
        for (int i = 0; i < soles.Length; ++i)
        {
            var w = weights[i];
            var part = role[w.boneIndex0];
            if (part != Part.LLow && part != Part.RLow) continue;
            if ((w.weight1 > 0 && role[w.boneIndex1] != part) ||
                (w.weight2 > 0 && role[w.boneIndex2] != part) ||
                (w.weight3 > 0 && role[w.boneIndex3] != part)) continue;
            soles[i] = part == Part.LLow ? 1 : 2;
        }
        var ids = new List<int>();
        var parts = new int[triangles.Length / 3];
        var centers = new Vector3[parts.Length];
        var sums = new double[(int)Part.Skip + 1];
        for (int f = 0; f < parts.Length; ++f)
        {
            Array.Clear(sums, 0, sums.Length);
            for (int j = 0; j < 3; ++j)
            {
                int i = triangles[3 * f + j];
                centers[f] += rest[i];
                var w = weights[i];
                sums[(int)role[w.boneIndex0]] += w.weight0;
                sums[(int)role[w.boneIndex1]] += w.weight1;
                sums[(int)role[w.boneIndex2]] += w.weight2;
                sums[(int)role[w.boneIndex3]] += w.weight3;
            }
            sums[(int)Part.Body] = sums[(int)Part.Torso] + sums[(int)Part.LThigh] + sums[(int)Part.RThigh];
            for (int side = 0; side < 2; ++side)
            {
                double fore = sums[(int)Part.LFore + side];
                int upper = (int)Part.LUpper + side;
                sums[(int)Part.LArm + side] = fore + sums[upper];
                sums[upper] = fore > 1.5 ? 0 : fore + sums[upper];
            }
            for (int p = 0; p < (int)Part.Skip; ++p)
                if (sums[p] > 1.5) parts[f] |= 1 << p;
            if (parts[f] != 0) ids.Add(f);
        }

        tree = new Node[Math.Max(0, 2 * ids.Count - 1)];
        if (ids.Count == 0) return;
        var order = ids.ToArray();
        var comparers = new IComparer<int>[3];
        for (int k = 0; k < 3; ++k)
        {
            int axis = k;
            comparers[k] = Comparer<int>.Create((a, b) => centers[a][axis].CompareTo(centers[b][axis]));
        }
        void Build(int n, int start, int count)
        {
            if (count == 1)
            {
                int face = order[start];
                tree[n].face = 3 * face;
                tree[n].parts = parts[face];
                return;
            }
            var lo = centers[order[start]];
            var hi = lo;
            for (int i = start + 1; i < start + count; ++i)
            {
                var c = centers[order[i]];
                lo = Vector3.Min(lo, c);
                hi = Vector3.Max(hi, c);
            }
            var size = hi - lo;
            int k = size.x > size.y ? 0 : 1;
            if (size.z > size[k]) k = 2;
            Array.Sort(order, start, count, comparers[k]);
            int half = count / 2, right = n + 2 * half;
            Build(n + 1, start, half);
            Build(right, start + half, count - half);
            tree[n].right = right;
            tree[n].parts = tree[n + 1].parts | tree[right].parts;
        }
        Build(0, 0, ids.Count);
    }

    static Part[] Roles(Animator actor, Transform[] bones)
    {
        var map = new Dictionary<Transform, Part>();
        void Mark(Part part, params Bone[] group)
        {
            foreach (var bone in group)
            {
                var t = actor.GetBoneTransform(bone);
                if (t) map[t] = part;
            }
        }
        Mark(Part.Torso, Bone.Hips, Bone.Spine, Bone.Chest, Bone.UpperChest);
        Mark(Part.Head, Bone.Neck, Bone.Head);
        Mark(Part.Skip, Bone.LeftShoulder, Bone.RightShoulder);
        Mark(Part.LUpper, Bone.LeftUpperArm);
        Mark(Part.RUpper, Bone.RightUpperArm);
        Mark(Part.LFore, Bone.LeftLowerArm, Bone.LeftHand);
        Mark(Part.RFore, Bone.RightLowerArm, Bone.RightHand);
        Mark(Part.LThigh, Bone.LeftUpperLeg);
        Mark(Part.RThigh, Bone.RightUpperLeg);
        Mark(Part.LLow, Bone.LeftLowerLeg, Bone.LeftFoot, Bone.LeftToes);
        Mark(Part.RLow, Bone.RightLowerLeg, Bone.RightFoot, Bone.RightToes);
        // Twist and finger weights follow their closest mapped ancestor.
        return Array.ConvertAll(bones, bone =>
        {
            for (var t = bone; t; t = t.parent)
                if (map.TryGetValue(t, out var part)) return part;
            return Part.Skip;
        });
    }

    public int Check(List<Vector3> world, int mask)
    {
        if (world.Count != weld.Length) throw new ArgumentException("Unexpected vertex count.");
        if (tree.Length == 0 || (mask & All) == 0) return 0;
        points = world;
        for (int i = tree.Length - 1; i >= 0; --i)
        {
            ref Node n = ref tree[i];
            if (n.right == 0)
            {
                int j = n.face;
                var a = world[triangles[j]];
                var b = world[triangles[j + 1]];
                var c = world[triangles[j + 2]];
                n.min = Vector3.Min(a, Vector3.Min(b, c));
                n.max = Vector3.Max(a, Vector3.Max(b, c));
            }
            else
            {
                n.min = Vector3.Min(tree[i + 1].min, tree[n.right].min);
                n.max = Vector3.Max(tree[i + 1].max, tree[n.right].max);
            }
        }
        int result = 0;
        for (int p = 0; p < Pairs.Length; ++p)
            if ((mask & (1 << p)) != 0 && Hit(0, 0, 1 << (int)Pairs[p].a, 1 << (int)Pairs[p].b))
                result |= 1 << p;
        return result;
    }

    bool Hit(int i, int j, int first, int second)
    {
        ref Node a = ref tree[i];
        ref Node b = ref tree[j];
        if ((a.parts & first) == 0 || (b.parts & second) == 0 ||
            a.min.x >= b.max.x || a.min.y >= b.max.y || a.min.z >= b.max.z ||
            b.min.x >= a.max.x || b.min.y >= a.max.y || b.min.z >= a.max.z) return false;
        if (a.right != 0)
            return Hit(j, i + 1, second, first) || Hit(j, a.right, second, first);
        if (b.right != 0)
            return Hit(i, j + 1, first, second) || Hit(i, b.right, first, second);
        return Pierces(a.face, b.face) || Pierces(b.face, a.face);
    }

    // Use double precision for signed volumes near seams and tangential contact.
    readonly struct Delta
    {
        readonly double x, y, z;
        public Delta(Vector3 a, Vector3 b)
        {
            x = (double)a.x - b.x;
            y = (double)a.y - b.y;
            z = (double)a.z - b.z;
        }
        public double Volume(Delta a, Delta b) =>
            x * (a.y * b.z - a.z * b.y) + y * (a.z * b.x - a.x * b.z) + z * (a.x * b.y - a.y * b.x);
    }

    bool Pierces(int edge, int face)
    {
        int i = triangles[face], j = triangles[face + 1], k = triangles[face + 2];
        var a = points[i];
        var ab = new Delta(points[j], a);
        var ac = new Delta(points[k], a);
        for (int l = 0; l < 3; ++l)
        {
            int p = triangles[edge + l], q = triangles[edge + (l + 1) % 3];
            if (weld[p] == weld[i] || weld[p] == weld[j] || weld[p] == weld[k] ||
                weld[q] == weld[i] || weld[q] == weld[j] || weld[q] == weld[k]) continue;
            var d = new Delta(points[q], points[p]);
            double det = d.Volume(ab, ac);
            if (Math.Abs(det) <= 1e-12) continue;
            var ap = new Delta(points[p], a);
            double t = -ap.Volume(ab, ac) / det;
            if (t <= 1e-5 || t >= 1 - 1e-5) continue;
            double u = d.Volume(ap, ac) / det;
            double v = d.Volume(ab, ap) / det;
            if (u > 0 && v > 0 && u + v < 1) return true;
        }
        return false;
    }
}
