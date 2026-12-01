// Labels rays for the neural network dataset (src/nrelief/network/dataset.py) with the same relief
// search the fragment shader runs (relief.slang). The glue below mirrors the relief case of
// fragmentMain in gfx.slang: keep them in sync.

import relief;

uint rayCount;
StructuredBuffer<float4> origins;    // xyz: ray origin, object space
StructuredBuffer<float4> dirs;       // xyz: unit ray direction, object space
RWStructuredBuffer<float4> results;  // (hit, tStart, tEnd, hitT); hit = 1 if the search found the solid
RWStructuredBuffer<float4> hitPoints; // (q.xyz, layer): box-space hit point and bestLayer(q) (-1 if none)

[shader("compute")]
[numthreads(64, 1, 1)]
void datasetMain(uint3 tid: SV_DispatchThreadID)
{
    uint i = tid.x;
    if (i >= rayCount)
        return;

    float3 origin = origins[i].xyz;
    float3 dir = dirs[i].xyz;
    float2 tt = intersectBox(origin, dir);
    float tStart = max(tt.x, 0.0);
    float tEnd = tt.y;
    if (tEnd < tStart)
    {
        results[i] = float4(0.0, tStart, tEnd, tEnd);
        hitPoints[i] = float4(0.0, 0.0, 0.0, -1.0);
        return;
    }

    // Same ray in box-normalized space: q(t) = q0 + dq * t, with the same t as in object space.
    float3 extent = max(boxMax - boxMin, float3(1e-9));
    float3 q0 = (origin - boxMin) / extent;
    float3 dq = dir / extent;

    float hitT;
    bool hit = marchLinear(q0, dq, tStart, tEnd, hitT);
    float3 q = saturate(q0 + dq * hitT);
    int layer = hit ? bestLayer(q) : -1;
    results[i] = float4(hit ? 1.0 : 0.0, tStart, tEnd, hitT);
    hitPoints[i] = float4(q, float(layer));
}
