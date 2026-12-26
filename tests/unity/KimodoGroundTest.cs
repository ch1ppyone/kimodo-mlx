#if UNITY_EDITOR
using System.Collections.Generic;
using UnityEngine;

// Copy beside KimodoGround.cs in an empty test project. Run -executeMethod KimodoGroundTest.Run.
public static class KimodoGroundTest
{
    public static void Run()
    {
        var tread = new GameObject("Test tread") { layer = 8 };
        try
        {
            var box = tread.AddComponent<BoxCollider>();
            var ground = new KimodoGround();
            var points = new List<Vector3>();
            var triangles = new[] { 0, 1, 2 };
            foreach (float pitch in new[] { 0f, 12f, -12f })
            {
                tread.transform.rotation = Quaternion.Euler(pitch, 35, 0);
                box.center = new Vector3(0, -.05f, .16f);
                box.size = new Vector3(1, .10f, .32f);
                Physics.SyncTransforms();
                if (ground.Probe(Vector3.zero, 1, 0) || !ground.Probe(Vector3.zero, 1, 1 << 8))
                    throw new System.Exception("Unexpected ground layer");

                // Both vertices over the tread are clear. The edge cuts into its leading lip.
                Vector3 Point(float x, float y, float z) =>
                    tread.transform.TransformPoint(x, 0, z) + Vector3.up * y;
                points.Clear();
                points.Add(Point(0, -.08f, -.10f));
                points.Add(Point(.02f, .02f, .10f));
                points.Add(Point(-.02f, .02f, .10f));
                float error = ground.Clearance(points, triangles) + .03f;
                if (!float.IsFinite(error) || Mathf.Abs(error) > 1e-5f)
                    throw new System.Exception($"Tread edge error {error} at {pitch} degrees");
            }
            CheckFlight(tread, ground);
            Debug.Log("Kimodo tread checks passed");
        }
        finally
        {
            Object.DestroyImmediate(tread);
        }
    }

    static void CheckFlight(GameObject tread, KimodoGround ground)
    {
        tread.transform.rotation = Quaternion.Euler(0, 35, 0);
        var next = Object.Instantiate(tread);
        try
        {
            Vector3 axis = tread.transform.forward;
            foreach (float rise in new[] { -.12f, 0, .08f })
            {
                next.transform.position = axis * .32f + Vector3.up * rise;
                Physics.SyncTransforms();
                if (!ground.Probe(Vector3.zero, 1, 1 << 8) ||
                    !Physics.Raycast(axis * .16f + Vector3.up, Vector3.down, out var hit, 2, 1 << 8))
                    throw new System.Exception("Missing stair collider");
                bool found = ground.Flight(hit, out var f);
                if (found != (rise != 0) || found &&
                    (Mathf.Abs(f.rise - Mathf.Abs(rise)) > 1e-5f ||
                     Mathf.Abs(f.run - .32f) > 1e-5f ||
                     Vector3.Dot(f.axis, axis) * Mathf.Sign(rise) < .9999f))
                    throw new System.Exception($"Incorrect flight at rise {rise}");
            }
        }
        finally
        {
            Object.DestroyImmediate(next);
        }
    }
}
#endif
