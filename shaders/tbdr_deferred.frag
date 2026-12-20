#version 460
/*
 * Reference Template — Single-Pass Tile-Resident Deferred Lighting + FoW
 * Target: Vulkan 1.4 / VK_KHR_dynamic_rendering_local_read (or legacy subpass).
 *
 * All G-buffer attachments are created with:
 *   usage      = COLOR_ATTACHMENT_BIT | INPUT_ATTACHMENT_BIT | TRANSIENT_ATTACHMENT_BIT
 *   storeOp    = VK_ATTACHMENT_STORE_OP_DONT_CARE
 *   barrier    = VK_DEPENDENCY_BY_REGION_BIT (rendering local read)
 *
 * Result: Albedo + OctNormal/Roughness + Depth NEVER leave on-chip tile SRAM on TBDR!
 */

layout(input_attachment_index = 0, set = 0, binding = 0) uniform subpassInput uGBufAlbedo;
layout(input_attachment_index = 1, set = 0, binding = 1) uniform subpassInput uGBufNormalRough;
layout(input_attachment_index = 2, set = 0, binding = 2) uniform subpassInput uGBufDepth;

layout(set = 0, binding = 3) uniform FrameParams {
    vec2  invResolution;
    float mapW;
    float mapH;
    vec4  sunDirAndIntensity;
    vec4  sunColor;
    vec4  ambientColor;
    mat4  invViewProj;
} uFrame;

/* Same 2 KB uint64/uint32 bitsets produced by core/monokernel.c */
layout(std430, set = 0, binding = 4) readonly buffer FoWVisible {
    uint visibleWords[];
};
layout(std430, set = 0, binding = 5) readonly buffer FoWExplored {
    uint exploredWords[];
};

layout(location = 0) out vec4 outColor;

vec3 decodeOct(vec2 e) {
    e = e * 2.0 - 1.0;
    vec3 v = vec3(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
    if (v.z < 0.0) {
        vec2 s = vec2(v.x >= 0.0 ? 1.0 : -1.0, v.y >= 0.0 ? 1.0 : -1.0);
        v.xy = (1.0 - abs(v.yx)) * s;
    }
    return normalize(v);
}

bool testBit(uint idx, uint mode) {
    uint word = (mode == 0u) ? visibleWords[idx >> 5u] : exploredWords[idx >> 5u];
    return ((word >> (idx & 31u)) & 1u) != 0u;
}

void main() {
    /* On-chip tile SRAM reads (zero DRAM bandwidth) */
    vec4 albedo = subpassLoad(uGBufAlbedo);
    vec4 nr     = subpassLoad(uGBufNormalRough);
    float depth = subpassLoad(uGBufDepth).r;

    vec3 N = decodeOct(nr.xy);
    float ndl = max(dot(N, normalize(uFrame.sunDirAndIntensity.xyz)), 0.0);

    vec2 uv = gl_FragCoord.xy * uFrame.invResolution;
    vec4 clip = vec4(uv * 2.0 - 1.0, depth, 1.0);
    vec4 world = uFrame.invViewProj * clip;
    world.xyz /= max(world.w, 1e-5);

    int tx = clamp(int(world.x), 0, int(uFrame.mapW) - 1);
    int ty = clamp(int(world.y), 0, int(uFrame.mapH) - 1);
    uint tidx = uint(ty) * uint(uFrame.mapW) + uint(tx);

    float fow = 0.08;
    if (testBit(tidx, 0u))      fow = 1.0;   /* Live line-of-sight */
    else if (testBit(tidx, 1u)) fow = 0.34;  /* Explored shroud */

    vec3 lit = albedo.rgb * (uFrame.ambientColor.rgb + uFrame.sunColor.rgb * uFrame.sunDirAndIntensity.w * ndl);
    lit *= fow;

    /* Fast branchless ACES-ish filmic curve */
    lit = (lit * (2.51 * lit + 0.03)) / (lit * (2.43 * lit + 0.59) + 0.14);
    outColor = vec4(lit, 1.0);
}
