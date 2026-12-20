# Reference GPU Shaders (Monokernel → TBDR Mapping)

These shaders are **Stage 1 reference templates** showing how the `core/monokernel.h` data layout maps directly to mobile TBDR GPUs (Adreno/Mali/Apple) and low-end PC iGPUs (Intel N100 UHD).

> Note: `glslc` / `glslangValidator` are not installed in this container yet, so these files have **not** been compiled into SPIR-V yet.

1. **`tbdr_deferred.frag`** — Single-pass **tile-resident deferred lighting + fog-of-war + tonemap** using `VK_KHR_dynamic_rendering_local_read` (Vulkan 1.4 core; fallback: Vulkan subpasses or GLES3 `EXT_shader_pixel_local_storage`).
   - G-buffer attachments stay **transient in on-chip SRAM** (`STORE_OP_DONT_CARE`, `VK_DEPENDENCY_BY_REGION_BIT`).
   - Zero DRAM round-trips for albedo/normal/depth/roughness between geometry and lighting.
   - Fog-of-war reads the exact same **2 KB 1-bit bitset** packed by `mk_step_fused_soa()` (`visible_bits[]` / `explored_bits[]`).

2. **`sim_cull_emit.comp`** — Optional GPU-side bounded **fused compute dispatch** for high-entity action modes:
   - Frustum culls entities, tests fog-of-war bitset, computes Y-sort key, and appends coalesced 32-byte `MK_Instance` structs + increments `VkDrawIndexedIndirectCommand.instanceCount` atomically via subgroup ballot reduction (1 atomic per wavefront instead of 1 per thread!).
