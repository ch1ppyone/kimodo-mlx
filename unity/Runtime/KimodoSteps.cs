using System.Collections.Generic;
using UnityEngine;

// One readable skin on a regular flight. Final clearance still uses the real colliders.
sealed class KimodoSteps
{
    public readonly struct Flight
    {
        public readonly Vector3 origin, axis;
        public readonly float run, rise;
        public Flight(Vector3 origin, Vector3 axis, float run, float rise)
        {
            this.origin = origin;
            this.axis = axis;
            this.run = run;
            this.rise = rise;
        }
    }

    sealed class Leg
    {
        readonly Transform upper, knee, foot;
        readonly List<int> vertices = new List<int>();
        readonly List<int> edges = new List<int>();
        readonly Vector2[] profile, original;
        Vector2 center;
        float angle;
        Quaternion qu, qk, qf;
        Vector3 ankle, pole;
        Vector3 last, placed;
        float hipY, travelLimit;

        public void Remember() => placed = foot.position;
        float a, b;
        public float height, forecast, gap;
        float shift;

        public Leg(int side, int[] tags, int[] tri, Transform[] joints)
        {
            upper = joints[6 + 3 * side];
            knee = joints[7 + 3 * side];
            foot = joints[8 + 3 * side];
            profile = new Vector2[tags.Length];
            original = new Vector2[tags.Length];
            for (int i = 0; i < tags.Length; ++i)
                if (tags[i] == side + 1) vertices.Add(i);
            for (int i = 0; i < tri.Length; i += 3)
                for (int j = 0; j < 3; ++j)
                {
                    int u = tri[i + j], v = tri[i + (j + 1) % 3];
                    if (tags[u] == side + 1 && tags[v] == side + 1)
                    {
                        edges.Add(u);
                        edges.Add(v);
                    }
                }
        }

        public bool Measure(Flight f, List<Vector3> points, Transform skin, Vector3 hips, bool fresh, float dt)
        {
            if (vertices.Count == 0) return false;
            qu = upper.rotation;
            qk = knee.rotation;
            qf = foot.rotation;
            ankle = foot.position;
            pole = knee.position - upper.position;
            a = pole.magnitude;
            b = Vector3.Distance(knee.position, ankle);
            if (a < .0001f || b < .0001f) return false;
            center = new Vector2(Vector3.Dot(ankle - f.origin, f.axis) + .5f * f.run, ankle.y - hips.y);
            height = Actual(f, points, skin, hips, out gap);
            foreach (int i in vertices) original[i] = profile[i];
            if (fresh)
            {
                previousShift = 0;
                previousPitch = 0;
            }
            hipY = hips.y;
            travelLimit = fresh ? float.PositiveInfinity : Mathf.Max(.040f, (a + b) * .13f) * dt;
            angle = 0;
            float travel = fresh ? 0 : Vector3.Dot(ankle - last, f.axis);
            last = ankle;
            shift = 0;
            // Look 50 ms ahead using the uncorrected ankle, limited to half a tread.
            forecast = Contact(f, Mathf.Clamp(3 * travel / dt, -.55f * f.run, .55f * f.run), out _);
            return true;
        }

        float Contact(Flight f, float shift, out float gap)
        {
            float y = float.NegativeInfinity;
            foreach (int i in vertices)
            {
                var p = profile[i];
                y = Mathf.Max(y, Mathf.Floor((p.x + shift) / f.run) * f.rise - p.y);
            }
            // A sloping edge can intersect the lip with both end vertices above ground.
            float low = y;
            for (int j = 0; j < edges.Count; j += 2)
            {
                var p = profile[edges[j]];
                var q = profile[edges[j + 1]];
                if (p.x > q.x) { var temp = p; p = q; q = temp; }
                if (p.y >= q.y) continue;
                // Clearance at successive lips is linear, so one endpoint is the worst.
                int first = Mathf.FloorToInt((p.x + shift) / f.run) + 1;
                int last = Mathf.FloorToInt((q.x + shift) / f.run);
                if (last < first || p.x == q.x) continue;
                int index = (q.y - p.y) * f.run > (q.x - p.x) * f.rise ? first : last;
                float x = index * f.run - shift;
                y = Mathf.Max(y, index * f.rise - p.y - (q.y - p.y) * ((x - p.x) / (q.x - p.x)));
            }
            gap = y - low;
            return f.origin.y + y;
        }

        float previousShift, previousPitch;
        // Search the projected shoe profile first. Skin and check only promising poses.
        public void Choose(Flight f, float pelvis, bool planted)
        {
            float best = 1e6f;
            float limit = a + b;
            float step = Mathf.Min(.011f * limit, .024f * f.run);
            float bestShift = 0, bestY = 0, bestGap = 0, bestAngle = 0;
            for (int t = 0; t <= 10; ++t)
            {
                float pitch = 4 * ((t + 1) / 2) * (t % 2 == 0 ? 1 : -1);
                float turnCost = (Mathf.Abs(pitch) * .0024f + Mathf.Abs(pitch - previousPitch) * .0012f) * limit;
                if (t > 0 && (best < turnCost || (bestGap < .0005f && Mathf.Abs(bestY - pelvis) < .03f))) break;
                Project(pitch);
                for (int j = 0; j <= 22; ++j)
                {
                    float dz = step * ((j + 1) / 2) * (j % 2 == 0 ? 1 : -1);
                    float cost = turnCost + Mathf.Abs(dz) * .34f + Mathf.Abs(dz - previousShift) * .34f;
                    if (cost >= best) continue;
                    float y = Contact(f, dz, out float error);
                    float dy = y - pelvis;
                    float action = planted ? dy : Mathf.Max(0, dy);
                    var dir = ankle - upper.position + f.axis * dz + Vector3.up * action;
                    float excess = Mathf.Max(0, dir.magnitude - limit);
                    var estimated = ankle + f.axis * dz + Vector3.up * (pelvis - hipY + action);
                    float over = Mathf.Max(0, Vector3.Distance(estimated, placed) - travelLimit);
                    float score = cost + over * .8f + Mathf.Abs(action) * .33f + Mathf.Max(0, action) * .22f +
                        6 * excess + ((planted || dy >= -.002f) ? 16 * error : 0);
                    if (score >= best) continue;
                    best = score;
                    bestShift = dz;
                    bestY = y;
                    bestGap = error;
                    bestAngle = pitch;
                }
            }
            angle = bestAngle;
            shift = bestShift;
            height = bestY;
            gap = bestGap;
            previousShift = shift;
            previousPitch = angle;
        }

        void Project(float pitch)
        {
            float sn = Mathf.Sin(pitch * Mathf.Deg2Rad);
            float cs = Mathf.Cos(pitch * Mathf.Deg2Rad);
            foreach (int i in vertices)
            {
                var v = original[i] - center;
                profile[i] = center + new Vector2(cs * v.x - sn * v.y, sn * v.x + cs * v.y);
            }
        }

        public float Actual(Flight f, List<Vector3> points, Transform skin, Vector3 hips, out float error)
        {
            var position = skin.position;
            var rotation = skin.rotation;
            foreach (int i in vertices)
            {
                var p = position + rotation * points[i];
                profile[i] = new Vector2(Vector3.Dot(p - f.origin, f.axis) + .5f * f.run, p.y - hips.y);
            }
            return Contact(f, 0, out error);
        }

        public float Over(float y)
        {
            return Mathf.Max(0, Vector3.Distance(foot.position + Vector3.up * (y - hipY), placed) - travelLimit);
        }

        public void Restore()
        {
            upper.rotation = qu;
            knee.rotation = qk;
            foot.rotation = qf;
        }

        Quaternion bestThigh, bestKnee, bestFoot;
        public void Save()
        {
            bestThigh = upper.rotation;
            bestKnee = knee.rotation;
            bestFoot = foot.rotation;
        }

        public void Accept()
        {
            upper.rotation = bestThigh;
            knee.rotation = bestKnee;
            foot.rotation = bestFoot;
        }

        public void Roll(float degrees)
        {
            var old = knee.rotation;
            upper.rotation = Quaternion.AngleAxis(degrees, knee.position - upper.position) * upper.rotation;
            knee.rotation = old;
            var shoe = foot.rotation;
            knee.rotation = Quaternion.AngleAxis(-degrees, foot.position - knee.position) * knee.rotation;
            foot.rotation = shoe;
        }

        public void Fit(Flight f, float pelvis, bool support, float weight, float swivel, float slide, float tilt)
        {
            Restore();
            float dy = height - pelvis;
            if (slide != 0 || tilt != 0)
            {
                Project(angle + tilt);
                dy = Contact(f, shift + slide, out _) - pelvis;
            }
            if (!support) dy = Mathf.Max(0, Mathf.Max(dy, Mathf.Lerp(height, forecast, .6f) - pelvis));
            Vector3 goal = ankle + weight * (f.axis * (shift + slide) + Vector3.up * dy);
            // Two-bone IK around the original knee plane, with the ankle limited by reach.
            var dir = goal - upper.position;
            if (dir.sqrMagnitude < 1e-10f) return;
            float d = Mathf.Clamp(dir.magnitude, Mathf.Abs(a - b) + .0001f, a + b - .00001f);
            var n = dir.normalized;
            float x = (a * a + d * d - b * b) / (2 * d);
            var bend = Vector3.ProjectOnPlane(Vector3.ProjectOnPlane(pole, ankle - upper.position), n).normalized;
            if (bend.sqrMagnitude < .5f) bend = Vector3.ProjectOnPlane(f.axis, n).normalized;
            bend = Quaternion.AngleAxis(swivel, n) * bend;
            var desired = x * n + Mathf.Sqrt(Mathf.Max(0, a * a - x * x)) * bend;
            upper.rotation = Quaternion.FromToRotation(pole, desired) * qu;
            knee.rotation = Quaternion.FromToRotation(foot.position - knee.position, upper.position + n * d - knee.position) * knee.rotation;
            foot.rotation = Quaternion.AngleAxis(weight * (angle + tilt), Vector3.Cross(f.axis, Vector3.up)) * qf;
        }
    }

    static readonly float[] rollChanges = { 10, -20, 30 };
    readonly Leg left, right;
    readonly Transform hips;
    bool tracking;
    Vector3 previous;
    float speed, elapsed;
    public KimodoSteps(int[] tags, int[] tri, Transform[] joints, Transform hips)
    {
        left = new Leg(0, tags, tri, joints);
        right = new Leg(1, tags, tri, joints);
        this.hips = hips;
    }

    // dt is the sample duration in 60 Hz frame units.
    public bool Place(Flight f, List<Vector3> points, KimodoSurface surface, SkinnedMeshRenderer skin, Mesh mesh, float dt)
    {
        var t = skin.transform;
        var p = hips.position;
        bool fresh = !tracking || Vector3.ProjectOnPlane(p - previous, Vector3.up).magnitude > f.run;
        elapsed = dt;
        if (!left.Measure(f, points, t, p, fresh, dt) || !right.Measure(f, points, t, p, fresh, dt)) return false;
        float raw = Mathf.Max(left.height, right.height);
        float target = Mathf.Lerp(raw, Mathf.Max(left.forecast, right.forecast), .45f);
        if (!fresh)
        {
            float move = Vector3.Dot(p - previous, f.axis) * f.rise / f.run;
            float wanted = .37f * (target - previous.y) + .4f * move / dt;
            target = previous.y + dt * Mathf.Clamp(Mathf.MoveTowards(speed, wanted, .006f * dt), -.030f, .030f);
        }
        else target = raw;
        bool support = left.height > right.height;
        left.Choose(f, target, support);
        right.Choose(f, target, !support);
        if ((support ? left.gap : right.gap) > .005f && (support ? right.height : left.height) > target - .04f)
        {
            support = !support;
            left.Choose(f, target, support);
            right.Choose(f, target, !support);
        }
        int bits = 0;
        float best = float.PositiveInfinity;
        float verticalError = best;
        left.Save();
        right.Save();

        // Rank the re-skinned pose by pelvis error, unsupported shoe vertices and ankle travel.
        bool Test(bool initial = false)
        {
            skin.BakeMesh(mesh, false);
            mesh.GetVertices(points);
            float a = left.Actual(f, points, t, p, out float g1);
            float b = right.Actual(f, points, t, p, out float g2);
            float y = Mathf.Max(a, b);
            float error = y - Mathf.Max(a - g1, b - g2);
            float motion = Mathf.Max(left.Over(y), right.Over(y));
            float loss = Mathf.Abs(y - target) + 7 * error + .20f * Mathf.Max(0, motion - .025f * dt);
            if (loss >= best && !initial) return false;
            int hit = surface.Check(points, KimodoSurface.All);
            if (initial) bits = hit;
            if (hit != 0 || loss >= best) return false;
            best = loss;
            verticalError = Mathf.Abs(y - target) + error;
            left.Save();
            right.Save();
            return best < .0044f;
        }
        bool Try(float swivel = 0, float tilt = 0, float slide = 0, float weight = 1, bool initial = false)
        {
            bool adjustLeft = (bits & KimodoSurface.Leg(0)) != 0 || support;
            bool adjustRight = (bits & KimodoSurface.Leg(1)) != 0 || !support;
            left.Fit(f, target, support, weight, adjustLeft ? swivel : 0, adjustLeft ? slide : 0, adjustLeft ? tilt : 0);
            right.Fit(f, target, !support, weight, adjustRight ? -swivel : 0, adjustRight ? slide : 0, adjustRight ? tilt : 0);
            if (Test(initial)) return true;
            if (bits == 0 || !(initial || (swivel != 0 && best > .012f))) return false;
            // Relative rolls of +10, -10 and +20 degrees leave both ankles in place.
            foreach (float change in rollChanges)
            {
                left.Roll(change);
                right.Roll(-change);
                if (Test()) return true;
            }
            return false;
        }

        void Search()
        {
            if (Try(initial: true)) return;
            if (bits != 0)
            {
                for (int i = 1; i <= 2; ++i)
                    if (Try(-10 * i) || Try(10 * i)) return;
            }
            for (int i = 1; i <= 4; ++i)
                if (Try(tilt: -5 * i) || Try(tilt: 5 * i)) return;
            for (int i = 1; i <= 4; ++i)
                if (Try(slide: -f.run * .032f * i) || Try(slide: f.run * .032f * i)) return;
            for (int i = 1; i <= 4; ++i)
                if (Try(0, 6, -f.run * .012f * i) || Try(0, -6, f.run * .012f * i)) return;
            for (int i = 1; i <= 3; ++i)
                if (Try(0, 10, -f.run * .05f * i) || Try(0, -10, f.run * .05f * i)) return;
            for (float w = .5f; w >= .0625f; w *= .5f)
                if (Try(weight: w)) return;
        }
        Search();
        // On a support change the trailing leg can be the limiting one.
        if (verticalError > .005f)
        {
            support = !support;
            left.Choose(f, target, support);
            right.Choose(f, target, !support);
            Search();
        }
        left.Accept();
        right.Accept();
        return float.IsFinite(best);
    }

    public void Reset() => tracking = false;

    public void Commit(bool active)
    {
        var p = hips.position;
        left.Remember();
        right.Remember();
        speed = tracking && active ? Mathf.Clamp((p.y - previous.y) / elapsed, -.025f, .025f) : 0;
        previous = p;
        tracking = active;
    }
}
