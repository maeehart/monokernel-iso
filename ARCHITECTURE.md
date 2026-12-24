# Monokernel Iso Engine — Architecture & Design Notes

> **Hobby Project:** Personal experimental engine written for learning and fun — not production software and not affiliated with any employer.

Hyper-optimized, zero-allocation **3D top-down / angled-camera** game engine foundation targeting **mobile TBDR GPUs (Android/iOS)** and **low-end PCs (integrated graphics)**, inspired by persistent monokernel design from GPU LLM inference.

Designed for **both**:
- **Turn-based tactical RPGs** (e.g., *Wasteland 3*, *XCOM*, *Fallout 1/2*): cover, elevation-aware DDA line-of-sight, bitset fog-of-war, AP/turn state, dirty-bit cached terrain mesh.
- **Real-time 3D action games** (e.g., *Hades*/*Diablo*/twin-stick): high entity counts, flat spatial-grid separation, projectiles, instanced rendering, predictable frame pacing with zero heap stalls.

---

## 1. Should We Implement This in Rattle?

**Short answer: No for the engine core or renderer; optionally yes later for isolated x86-64 CPU hot kernels.**

Anthropic released **Rattle** (`anthropics/rattle`, Apache-2.0) on **December 17, 2026** as an explicitly **unmaintained research preview** combining a Rust-like language with dependently-typed verification (`AnTT`) down to x86-64 machine bytes.

| Requirement for This Engine | Rattle (Dec 2026) | Verdict |
|---|---|---|
| **Mobile phones (ARM64 Android/iOS)** | x86-64 Linux (AVX2, musl) only; ARM64/Android is only a community request | Blocker |
| **Low-end PCs (Windows / Linux / WASM)** | Linux x86-64 only (no Windows/macOS/WASM official target) | Blocker |
| **GPU / shaders (Vulkan / SPIR-V / WGSL / GLES3)** | CPU x86-64 model only; no GPU backend or shader compilation | Blocker |
| **Platform / window / audio FFI** | No verified FFI (`repr(C)` enums, `repr(packed)`, unions, `asm!` missing; C calls are unverified axioms) | Friction |
| **Fast iteration & maintenance** | Unmaintained preview; full source bootstrap takes hours on 32 GiB RAM | Risk |
| **SIMD + contract-elided hot CPU math** | Strong (`Simd<T, N>`, verified raytracer & AVX-512 zlib beating `libdeflate`) | Great niche |

**Where Rattle *could* fit later:** behind a clean C ABI boundary for pure, deterministic x86-64 CPU microkernels (e.g., custom asset decompression, fixed-point tactical math/LOS verifier). It should **not** be the engine foundation.

---

## 2. Language Choice: C99 Core Now vs Rust vs Zig

| Option | Vibe-Coding Safety | Binary Size / Startup | Cross-Platform (Android/PC/WASM) | Iteration Speed |
|---|---|---|---|---|
| **C99 Core + Thin Platform Backend** | Lower unless disciplined (sanitizers + strict arena + invariants) | **Tiny** (~40–80 KB total) | **Universal** (NDK, GCC/Clang, Emscripten, direct Vulkan/GLES3/JNI/Rust FFI) | **< 0.2 s rebuild** |
| **Rust (`wgpu` / `ash`)** | **Highest** (borrow checker catches bugs at compile time) | Small–Medium | Excellent (`aarch64-linux-android`, `wasm32`, desktop) | Slower incremental compiles |
| **Zig** | High (explicit allocator, safety checks, comptime SoA) | **Tiny** | **Excellent** (built-in cross-compile) | Fast |

**Decision:** Start the **simulation & culling core in freestanding C99** (zero `malloc`, zero OS headers, caller-owned arena) because:
1. It compiles and benchmarks in **< 0.2 s** with zero external dependencies.
2. The C99 ABI lets us wrap it cleanly in **Rust (`wgpu`/Android)**, **Kotlin/JNI**, **Swift**, **WASM**, or even link a future **Rattle** x86-64 microkernel — zero lock-in.
3. Every performance optimization (hot/cold SoA split, alignment, branchless updates, exact cache footprint) is 100% transparent.

---

## 3. Translating Persistent Monokernels → Mobile TBDR & Low-End PCs

On datacenter GPUs running LLM decode, persistent monokernels win by:
- Eliminating dozens/hundreds of kernel launch bubbles.
- Keeping tensors/activations resident in on-chip SRAM/LDS/registers with producer-consumer handoffs.

On **mobile TBDR GPUs (Adreno, Mali, Apple Silicon)**, running a literal infinite persistent compute megakernel *fights* the hardware:
- Smaller register files crush occupancy if you cram all shading/material/queue logic into one shader.
- Hardware schedulers, thermal power-gating, and Android/iOS GPU watchdogs kill long-running unyielding kernels.
- Raw compute bypasses the **on-chip tile buffer** — mobile's biggest hardware superpower.

### The Right Translation (Same Core Win, Zero Hardware Fight)

```mermaid
flowchart LR
    subgraph CPU["CPU Persistent Slab (Zero Heap Allocs)"]
        A["Hot 3D SoA Entities + Tile Heights + 2 KB FoW Bitsets"] --> B["mk_step_fused_soa()\n(Move + Collide + CSR Grid + 3D LoS/FoW + Combat + 6-Plane Cull)"]
    end
    B -->|"1 contiguous upload:\nMK_Instance[] (32B aligned, no mat4)"| C["GPU Compute (Optional)\n1 Bounded Subgroup Cull/Indirect Dispatch"]
    C -->|"Instanced / Indirect Draw"| D["GPU Single-Pass Render\n(GLES 3.0+ / Vulkan 1.4 local_read / Subpass)"]
    subgraph SRAM["On-Chip Tile SRAM (Zero DRAM G-Buffer Traffic)"]
        D --> E["Lighting + AO + Soft FoW + Haze + ACES Tonemap"]
    end
    E -->|"1 color store only"| F["Display Swapchain"]
```

1. **Single-Pass On-Chip Render "Monokernel"**
   - Current backend: single-pass **GLES 3.0+** (zero G-buffer DRAM writes).
   - Planned Vulkan path: **Vulkan 1.4 / `VK_KHR_dynamic_rendering_local_read`** (fallback: subpasses or GLES3 `EXT_shader_pixel_local_storage`) with `STORE_OP_DONT_CARE` transient G-buffer attachments.
2. **Bounded Fused Compute / CPU Sim "Monokernel"**
   - **Never** spin infinitely (watchdog/thermal safe). Run a deterministic, bounded per-frame tick.
   - Fuse **movement + terrain snap + map collision + cover + counting-sort CSR spatial grid + elevation-aware DDA LoS/FoW + neighbor separation + combat + 6-plane 3D frustum cull + 32B `MK_Instance` emit** over one pre-allocated arena.
3. **Dirty-Bit Cached Static 3D Terrain Mesh**
   - Top-down maps are mostly static geometry. Track an `atlas_dirty_bits` bitset (2 KB for 128×128 tiles!) so terrain/walls/barricades only re-bake when mutated — never on camera rotation.
4. **Hot/Cold SoA Split + 32-Byte Coalesced 3D Instances**
   - Hot tick arrays stay compact and 64-byte aligned. Cold RPG stats stay separate so combat/UI fields never pollute L1 during movement/culling.
   - Vertex shader reconstructs yaw rotation directly from quantized `yaw_u16` — half the bandwidth of uploading a 64-byte `mat4` per instance.

---

## 4. Target Hardware Envelope

| Target Class | Typical GPU Architecture | Goal |
|---|---|---|
| **Mobile ARM64 (Android/iOS)** | Adreno / Mali / Apple TBDR (GLES 3.x / Vulkan 1.3+) | 60 fps sustained, minimal DRAM BW & thermals |
| **Low-end mini-PC / laptop** | Intel N100 UHD / older iGPU (shared RAM) | 1080p60+ with minimal memory bandwidth |
| **Discrete desktop GPU** | RDNA / GeForce / Arc (Vulkan 1.4) | Shader dev, profiling, stress tests |

---

## 5. Roadmap

- [x] **Stage 0:** Freestanding C99 persistent-arena SoA sim core (`core/`), fused `mk_step_fused_soa()` vs `mk_step_baseline_aos()` benchmark (`bench/`), determinism/invariant tests (`tests/`), and reference Vulkan/compute shaders (`shaders/`).
- [x] **Stage 1 (3D + live GLES3/EGL/X11):** Right-handed Z-up 3D with full 360° orbit camera (`yaw`/`pitch`/`zoom`/camera-relative pan), 6-plane frustum culling, exact ground ray picking, elevation-aware LoS/FoW, 32-byte 3D `MK_Instance`, live GLES 3.0+ renderer (`render/`) with unified mega VBO/IBO, dirty-bit cached terrain mesh, single-pass lighting + soft FoW + ACES tonemap, interactive X11 window, and headless EGL 1.5 surfaceless FBO mode.
- [x] **Stage 2 (Android ARM64 / Mali TBDR):** Zero-Gradle `android/` APK wrapper (`GLSurfaceView` + JNI + multi-touch orbit/pinch-zoom/pan/tap-pick + live telemetry HUD; `93 KB` APK / `76 KB` `.so` at Stage 2, now `157 KB` APK / `136 KB` `.so` with edge-to-edge cutouts, `120 Hz` mode, shadows, and A* slab). Verified on MediaTek Dimensity 6300 (`MT6835`) + ARM Mali-G57 MC2 (`fb_fetch=1 pls=1`): **10.80×** CPU speedup at 32k entities.
- [x] **Stage 3 (Dynamic Lights + On-Chip Mali PLS Deferred + Cluster Grid):** Added inline 2 KB `MK_Light[64]` pool (static world lights + auto projectile lights), `GL_EXT_shader_pixel_local_storage` single-pass deferred (`12 B/px` tile SRAM, **zero G-buffer DRAM**), and `12.8 KB` top-8 world-space light cluster grid with `mediump` FP16 ALU. Real Mali-G57 MC2 `48L / 152int @ 2276×1080` benchmark: `FWD 50.3 ms` → `PLS 47.6 ms` → **`PLS+GRID 18.5 ms` (`2.71×`, `err=0x0`)**.
- [x] **Stage 3.5 (Specialized Profiles, AO/Shadows, CI & Tactical Core):** Dedicated `mali_g57/`, `intel_uhd/`, and `amd_igpu/` Forward+ kernels (`7.05 ms` Mali @ `2388×1080` edge-to-edge `120 Hz`, `5.862 ms` Intel N100 @ `1080p` pre-`#8`/`#9`, `1.920 ms` AMD Raphael @ `1080p`), auto Z-prepass (`INTEL_UHD`/`AMD_IGPU`), opt-in `G4` top-4 cluster tier, light-grid rebuild cache, dirty-checked `512×512` `DEPTH_COMPONENT16` hardware-PCF directional sun shadows (`MK_RF_SHADOWS`), zero-cost baked corner/contact AO, headless Mesa `llvmpipe` GitHub Actions CI, and zero-alloc cold-slab A* pathfinding / 3D LoS / deterministic tactical combat ruleset + enemy AI (`core/`).
- [x] **Stage 3.6 (Resident light-grid cache + opt-in dispatch fusion):** Cached static light-grid base + incremental dynamic-light merge (`--bench48-live`: `10.44 → 9.76 ms` / `-0.68 ms`, `95.8 → 102.4 fps` on N100 — the real performance win), per-instance mesh id packed into tint alpha (no ABI change), hoisted cold projectile metadata in the fused CPU tick, and **opt-in** single-call `glMultiDrawElementsIndirectEXT` instanced pass (`MK_RF_MULTI_DRAW` / `--mdi`: `32 → 6` draws in ASTRAL BREACH, `10 → 4` in `BENCH-48L`, automatic fallback; N100 Mesa measured frame-time neutral with `+0.02–0.03 ms` submit, so default off until high-draw-overhead mobile drivers are measured).
- [x] **Stage 3.7 (Specialized fidelity/throughput kernels):** Added an Intel G4+residual+PCF+fidelity program pair, so the lower-light path no longer disables shadows. Added cheap material variation and sun/shadow-gated rim/color grading (G4 only), plus a verified G8+shadow fallback when the specialized variant is unavailable. Astral Breach selects this only for Intel UHD; `--g8` remains the comparison path. See `docs/KERNEL_STRATEGY.md` for the audit and measurement limits.
- [ ] **Stage 4:** Vulkan 1.3/1.4 (`VK_KHR_dynamic_rendering_local_read`) backend + subgroup compute cull (`sim_cull_emit.comp`, `#6`), additional hardware profiles (Adreno `#3`, Apple Silicon `#5`), instanced-mesh animation parity on `amd_igpu`/`mali_g57` kernels, ramps, glTF meshes, audio, and optional Rust/Rattle microkernel interop.


---

## 6. Monokernel Design Audit — MI325X vLLM Mono-Kernel Reference (2026-12-23)

Design reference: the **AMD Instinct MI325X/MI300X DeepSeek-V4.1 mono decode kernels** (vLLM `#60731` / `#67540`: each decoder layer fused from 32 kernels to 2, producer-consumer handoff keeping intermediates in LDS/registers instead of DRAM) and the **FlyDSL large-step MoE** path (`#68033`: load each expert's weights far fewer times per step). The engine translates those ideas to TBDR / low-end GPUs; this audit tracks how closely each principle is followed.

| Monokernel principle (MI325X vLLM reference) | iso-engine implementation | Status |
|---|---|---|
| **Fuse the layer to minimal dispatches (32 kernels → 2)** | One bounded CPU fused tick (`mk_step_fused_soa`: move + collide + cover + LoS/FoW + CSR grid + combat + cull + 32B emit). Renderer offers an **opt-in** single `glMultiDrawElementsIndirectEXT` pass (`MK_RF_MULTI_DRAW`/`--mdi`: `BENCH-48L` 10 → 4 draws, ASTRAL BREACH 32 → 6, pixel-identical) — measured frame-time neutral on N100 Mesa so default stays per-bucket until measured on a high-draw-overhead mobile driver. | **Partial / opt-in** |
| **Keep intermediates on-chip (zero DRAM round-trips)** | Single-pass Forward+ / on-chip Mali PLS deferred (12 B/px tile SRAM, zero G-buffer); terrain+FoW+light grid+tonemap fused in one FS; GPU limb animation derived in VS from packed `height_q8` (no CPU skinning or bone matrix uploads). | **Followed** (Vulkan `local_read` path still reference-only) |
| **Read weights / data far fewer times (large-step MoE)** | Dirty-bit cached terrain mesh; dirty-checked FoW & shadow map; **cached static light-grid base + incremental per-frame merge of moving dynamic lights** (Stage 3.6, `-0.6 ms` live on N100); hoisted cold projectile metadata out of the 3x3 neighbor loop in the core tick. | **Followed** (new in Stage 3.6) |
| **Precision specialization per architecture (FP8/FP16 mono kernels)** | Per-profile kernels: `mali_g57` & `amd_igpu` mediump FP16 FS ALU (`v_pk_*_f16`), `intel_uhd` mediump ALU + highp only for tile/shadow coordinates, packed `uvec4` half2 light fetch, FP32 CPU physics. | **Mostly followed** — `MK_INST_ANIM_GLSL` is highp and only linked on `intel_uhd`/generic/PLS, not yet `amd_igpu`/`mali_g57` instanced programs |
| **Persistent pre-allocated workspaces, zero per-op allocation** | Single caller-owned 64B-aligned CPU slab; renderer staging arrays (`sorted_inst`, overlay, light-grid base/scratch, mdi command buffer) allocated once at create; zero malloc per frame. | **Followed** |
| **Bounded persistent work (watchdog/thermal safe)** | No infinite GPU compute kernel; deterministic bounded per-frame CPU tick + per-frame GLES passes (per ARCHITECTURE §3 TBDR translation). | **Followed by design** |
| **Specialized kernels per hardware configuration (TP4/TP8 variants)** | `mali_g57/`, `intel_uhd/`, `amd_igpu/` profiles + auto-detect + `--profile` override, G8 / G4+RES quality tiers. | **Partial** — Adreno (`#3`) & Apple (`#5`) profiles not yet written |
| **Multi-stage GPU pipeline with producer-consumer handoff** | CPU tick → 32B `MK_Instance` buffer → VS animation/yaw reconstruction → single-pass FS; GPU compute cull/indirect (`sim_cull_emit.comp`) remains an optional reference template for high-entity action modes. | **Partial** — CPU emit is still authoritative (fine at current entity counts; GPU cull is `#6`) |

**Remaining gaps to close next:** (1) link `MK_INST_ANIM_GLSL` into the `amd_igpu` / `mali_g57` instanced kernels (measured on Raphael / Mali-G57 first per CONTRIBUTING), (2) Vulkan 1.4 `VK_KHR_dynamic_rendering_local_read` backend + subgroup compute cull (`#6`), (3) Adreno & Apple TBDR kernels (`#3`, `#5`), (4) tile-resident shadow-map split so static terrain shadow depth is not redrawn when only dynamic casters change.
