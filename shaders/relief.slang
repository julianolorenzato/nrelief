// Relief search shared by the fragment shader (gfx.slang) and the dataset kernel (dataset.slang),
// so both run exactly the same code.
//
// The bake works in box-normalized space q = (p - boxMin) / (boxMax - boxMin), in [0, 1]^3.
// For each axis a the bake looked along a; texel (s, t) covers (q[(a + 1) % 3], q[(a + 2) % 3]).
//   depthMaps (layer = axis): RGBA = depths q[a] of hits 0..3, sorted ascending; inf = no hit.

float3 boxMin;   // mesh bounding box, object space
float3 boxMax;
int linearSteps; // number of uniform steps of the ray search
Texture2DArray<float4> depthMaps;

// Profiling (src/nrelief/profiler/core.py). The relief path stops after stage `profileStage`
// (0 box, 1 linear search, 2 refine, 3 bestLayer, 4 sampleHit, >= 5 full shading) and outputs
// something that depends on that stage's result, so the work is not optimized away. When
// `profileCounters` != 0, per-fragment work counts are accumulated into `stats` (see STAT_*).
int profileStage;
int profileCounters;
RWStructuredBuffer<uint> stats;

static const int STAT_FRAGMENTS = 0;      // relief fragments shaded
static const int STAT_BOX_MISS = 1;       // ray missed the box
static const int STAT_LINEAR_CALLS = 2;   // insideSolid calls in the uniform search
static const int STAT_REFINE_CALLS = 3;   // insideSolid calls in the bisection
static const int STAT_MARCH_MISS = 4;     // uniform search found no hit
static const int STAT_LAYER_FAIL = 5;     // bestLayer returned -1
static const int STAT_SAMPLE_HITS = 6;    // sampleHit calls
static const int STAT_SAMPLE_TEXELS = 7;  // texels accepted by the bilinear blend (color+normal loads each)
static const int STAT_SAMPLE_FALLBACK = 8; // sampleHit used the nearest-texel fallback
// Hybrid mode (gfx.slang): what happened to each ray that entered the box.
static const int STAT_HYBRID_REJECT = 9;   // logit below the threshold: discarded, no search
static const int STAT_HYBRID_WINDOW = 10;  // surface found in the window around the guess
static const int STAT_HYBRID_BEFORE = 11;  // window began inside the solid: searched before it
static const int STAT_HYBRID_FALLBACK = 12; // window empty, confident logit: full search
static const int STAT_HYBRID_EMPTY = 13;   // window empty, unsure logit: discarded
static const int STAT_COUNT = 14;

void count(int slot, uint n)
{
    if (profileCounters != 0)
        InterlockedAdd(stats[slot], n);
}

static const int HITS = 4;
static const int REFINE_STEPS = 10; // bisections after the uniform search

/// Integer texel of the axis' depth map that holds `q`.
int2 texelOf(int axis, float3 q)
{
    uint w, h, layers;
    depthMaps.GetDimensions(w, h, layers);
    float2 st = float2(q[(axis + 1) % 3], q[(axis + 2) % 3]);
    return clamp(int2(st * float2(w, h)), int2(0), int2(w, h) - 1);
}

/// Depths (along `axis`) of the surfaces the axis-aligned ray through `q` hits.
float4 sampleHits(int axis, float3 q)
{
    return depthMaps.Load(int4(texelOf(axis, q), axis, 0));
}

/// `q` is inside the solid when, along every axis, an odd number of hits lie before it.
bool insideSolid(float3 q)
{
    for (int axis = 0; axis < 3; axis++)
    {
        float4 hits = sampleHits(axis, q);
        int before = 0;
        for (int k = 0; k < HITS; k++)
            before += hits[k] < q[axis] ? 1 : 0; // inf (no hit) never counts
        if ((before & 1) == 0)
            return false;
    }
    return true;
}

/// Ray / bounding box slab test in object space. Returns (tNear, tFar); tFar < tNear means a miss.
float2 intersectBox(float3 origin, float3 dir)
{
    float3 inv = 1.0 / dir;
    float3 t0 = (boxMin - origin) * inv;
    float3 t1 = (boxMax - origin) * inv;
    float3 tmin = min(t0, t1);
    float3 tmax = max(t0, t1);
    return float2(max(max(tmin.x, tmin.y), tmin.z), min(min(tmax.x, tmax.y), tmax.z));
}

/// Uniform search in `steps` steps for the first ray parameter in [tStart, tEnd] whose point is
/// inside the solid, then a binary refinement between it and the previous (outside) step, so the
/// hit lands on the surface instead of up to one step inside it.
/// Returns the index of that step (0: `tStart` itself is inside, nothing to refine), or -1 if
/// the whole segment is outside.
int marchSegment(float3 origin, float3 dir, float tStart, float tEnd, int steps, out float hitT)
{
    float dt = (tEnd - tStart) / float(steps);
    float prevT = tStart;
    for (int i = 0; i <= steps; i++)
    {
        float t = tStart + dt * float(i);
        if (insideSolid(origin + dir * t))
        {
            count(STAT_LINEAR_CALLS, uint(i + 1));
            // At i == 0 the ray starts inside (camera inside the solid): nothing to refine.
            float lo = (i == 0) ? t : prevT;
            float hi = t;
            int refineSteps = profileStage >= 2 ? REFINE_STEPS : 0;
            count(STAT_REFINE_CALLS, uint(refineSteps));
            for (int k = 0; k < refineSteps; k++)
            {
                float mid = 0.5 * (lo + hi);
                if (insideSolid(origin + dir * mid))
                    hi = mid;
                else
                    lo = mid;
            }
            hitT = hi;
            return i;
        }
        prevT = t;
    }
    count(STAT_LINEAR_CALLS, uint(steps + 1));
    hitT = tEnd;
    return -1;
}

/// The full search of Relief mode: marchSegment over the whole in-box segment, `linearSteps`
/// steps.
bool marchLinear(float3 origin, float3 dir, float tStart, float tEnd, out float hitT)
{
    if (marchSegment(origin, dir, tStart, tEnd, max(linearSteps, 1), hitT) >= 0)
        return true;
    count(STAT_MARCH_MISS, 1);
    return false;
}

/// Layer (axis * HITS + hit) whose stored depth is closest to `q` along its axis; -1 if none.
int bestLayer(float3 q)
{
    int best = -1;
    float bestErr = 1e9;
    for (int axis = 0; axis < 3; axis++)
    {
        float4 hits = sampleHits(axis, q);
        for (int k = 0; k < HITS; k++)
        {
            float err = abs(q[axis] - hits[k]); // inf for a missing hit
            if (err < bestErr)
            {
                bestErr = err;
                best = axis * HITS + k;
            }
        }
    }
    return best;
}
