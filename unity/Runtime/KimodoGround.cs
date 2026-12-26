using System.Collections.Generic;
using UnityEngine;

// One instance per actor. Pass the deformed vertices in world space.
sealed class KimodoGround
{
    readonly Collider[] hits = new Collider[96];
    int count;
    float ceiling, height;
    Vector3[] projected = System.Array.Empty<Vector3>();
    byte[] outside = System.Array.Empty<byte>();

    public bool Probe(Vector3 center, float radius, LayerMask mask)
    {
        ceiling = center.y + radius;
        height = radius * 2;
        count = Physics.OverlapBoxNonAlloc(center, Vector3.one * radius, hits,
            Quaternion.identity, mask, QueryTriggerInteraction.Ignore);
        return count != 0;
    }

    // A regular flight has neighbouring horizontal treads sharing an edge.
    public bool Flight(RaycastHit hit, out KimodoSteps.Flight flight)
    {
        flight = default;
        if (!(hit.collider is BoxCollider box) || hit.normal.y < .9999f) return false;
        var origin = box.bounds.center;
        origin.y = box.bounds.max.y;
        for (int i = 0; i < count; ++i)
        {
            if (!(hits[i] is BoxCollider next) || next == box ||
                Mathf.Abs(next.transform.up.y) < .9999f) continue;
            var bounds = next.bounds;
            float dy = bounds.max.y - origin.y;
            if (Mathf.Abs(dy) < .002f) continue;
            var delta = Vector3.ProjectOnPlane(bounds.center - origin, Vector3.up);
            var axis = delta.normalized;
            float run = delta.magnitude;
            if (run < .04f || Mathf.Abs(dy) > run) continue;
            bool Fits(BoxCollider b)
            {
                var t = b.transform;
                var size = Vector3.Scale(b.size, t.lossyScale);
                return Mathf.Abs(Vector3.Dot(t.forward, axis)) > .9999f && Mathf.Abs(Mathf.Abs(size.z) - run) < .001f ||
                       Mathf.Abs(Vector3.Dot(t.right, axis)) > .9999f && Mathf.Abs(Mathf.Abs(size.x) - run) < .001f;
            }
            if (!Fits(box) || !Fits(next)) continue;
            flight = new KimodoSteps.Flight(origin, axis * Mathf.Sign(dy), run, Mathf.Abs(dy));
            return true;
        }
        return false;
    }

    public float Clearance(List<Vector3> world, int[] triangles)
    {
        if (world.Count > projected.Length)
        {
            projected = new Vector3[world.Count];
            outside = new byte[world.Count];
        }
        float low = float.PositiveInfinity;
        for (int h = 0; h < count; ++h)
        {
            var hit = hits[h];
            if (!hit) continue;
            if (hit is BoxCollider box)
            {
                low = Top(box, world, triangles, low);
                continue;
            }

            // Non-box surfaces have no known tread edges. Probe vertices vertically.
            var bounds = hit.bounds;
            var min = bounds.min;
            var max = bounds.max;
            for (int i = 0; i < world.Count; ++i)
            {
                var p = world[i];
                if (p.y - max.y >= low || p.x < min.x || p.x > max.x || p.z < min.z || p.z > max.z) continue;
                var ray = new Ray(new Vector3(p.x, ceiling, p.z), Vector3.down);
                if (hit.Raycast(ray, out var surface, height) && surface.normal.y > 0)
                    low = Mathf.Min(low, p.y - surface.point.y);
            }
        }
        return low;
    }

    float Top(BoxCollider box, List<Vector3> world, int[] triangles, float low)
    {
        var local = box.transform.worldToLocalMatrix;
        var up = local.MultiplyVector(Vector3.up);
        if (Mathf.Abs(up.y) < 1e-8f) return low;
        var half = box.size * .5f;
        var top = box.center + Vector3.up * (up.y > 0 ? half.y : -half.y);
        float minY = float.PositiveInfinity;
        int any = 0, common = 15;
        for (int i = 0; i < world.Count; ++i)
        {
            // Project vertically onto the local top plane. Keep y in world metres.
            var p = local.MultiplyPoint3x4(world[i]) - top;
            float y = p.y / up.y;
            float x = p.x - up.x * y, z = p.z - up.z * y;
            int bits = (x < -half.x ? 1 : x > half.x ? 2 : 0) |
                       (z < -half.z ? 4 : z > half.z ? 8 : 0);
            projected[i] = new Vector3(x, y, z);
            outside[i] = (byte)bits;
            common &= bits;
            any |= bits;
            minY = Mathf.Min(minY, y);
            if (bits == 0) low = Mathf.Min(low, y);
        }
        if (any == 0 || common != 0 || minY >= low) return low;
        for (int i = 0; i < triangles.Length; i += 3)
        {
            int a = triangles[i], b = triangles[i + 1], c = triangles[i + 2];
            if ((outside[a] & outside[b] & outside[c]) != 0 || (outside[a] | outside[b] | outside[c]) == 0) continue;
            low = Edge(a, b, half, low);
            low = Edge(b, c, half, low);
            low = Edge(c, a, half, low);
        }
        return low;
    }

    float Edge(int i, int j, Vector3 half, float low)
    {
        if ((outside[i] & outside[j]) != 0 || (outside[i] | outside[j]) == 0) return low;
        var a = projected[i];
        var b = projected[j];
        if (a.y >= low && b.y >= low) return low;
        var d = b - a;
        float lo = 0, hi = 1;
        if (!Clip(a.x, d.x, half.x, ref lo, ref hi) ||
            !Clip(a.z, d.z, half.z, ref lo, ref hi)) return low;
        return Mathf.Min(low, a.y + d.y * (d.y < 0 ? hi : lo));
    }

    static bool Clip(float start, float delta, float extent, ref float lo, ref float hi)
    {
        if (delta == 0) return Mathf.Abs(start) <= extent;
        float a = (-extent - start) / delta, b = (extent - start) / delta;
        lo = Mathf.Max(lo, Mathf.Min(a, b));
        hi = Mathf.Min(hi, Mathf.Max(a, b));
        return lo <= hi;
    }
}
