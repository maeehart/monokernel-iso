# Hardware Profiles & Verified Benchmarks

Each GPU architecture gets a dedicated kernel module under `render/kernels/<family>/` selected automatically from `GL_RENDERER` (or overridden via `--profile` on Linux).

## Standard Benchmark Scene (`BENCH-48L`)

- **Map:** `40×40` 3D compound with elevated sniper platform, bunker walls, low-cover barricades, rubble lane
- **Entities:** `152` active/drawn 3D instanced units + cover shield markers + tracers
- **Lighting:** `48` overlapping live dynamic point lights + directional sun + hemisphere ambient + FoW shroud + ACES tonemap
- **Camera:** `pitch = 0.42 rad`, `distance = 17.5` (high 3D wall/unit overdraw)
- **Timing:** `4` warmup frames + `40` frames with `glFinish()` per frame; must report `err=0x0`

---

## Active Profiles

| Profile | Directory | Target Hardware | Key Hardware Techniques |
|---|---|---|---|
| `GENERIC_FWD` | `render/renderer_gles3.c` | Any GLES 3.0+ GPU | Single-pass forward 48-light baseline (reference & fallback) |
| `MALI_G57` | `render/kernels/mali_g57/` | ARM Mali Valhall (`Mali-G57 MC2`, `pls=1`) | On-chip `EXT_shader_pixel_local_storage` (12 B/px, zero G-buffer DRAM), world-space light cluster grid, FP16 `mediump` ALU, view-ray reconstruction |
| `AMD_IGPU` | `render/kernels/amd_igpu/` | AMD RDNA 2/3 iGPU (`radeonsi`, `pls=0`) | Forward+ clustered world-space light grid, wave32/ACO-friendly scalar flow, early-Z / depth prepass |

## Verified `BENCH-48L` Results

| GPU Profile | Device / Driver | Resolution | Baseline (`FWD-48L`) | Specialized Kernel | Speedup | Draws | GL err |
|---|---|---:|---:|---:|---:|---:|---:|
| `MALI_G57` | ARM Mali-G57 MC2 (`GLES 3.2 v1.r38p1`) | `2276×1080` | `50.3 ms` (~19.9 fps) | `18.5 ms` (~54 fps, `PLS+G8`) | **2.71×** | 7 | `0x0` |
| `AMD_IGPU` | AMD Raphael 2-CU iGPU (`radeonsi, Mesa 26.2.2`) | `1920×1080` | `17.726 ms` (56.4 fps) | `7.871 ms` (127.0 fps, `AMD+G8`) | **2.25×** | 5 | `0x0` |
| `AMD_IGPU` | AMD Raphael 2-CU iGPU (`radeonsi, Mesa 26.2.2`) | `2276×1080` | `18.831 ms` (53.1 fps) | `8.500 ms` (117.6 fps, `AMD+G8`) | **2.22×** | 5 | `0x0` |

## Wanted Community Profiles (see GitHub Issues)

- **Qualcomm Adreno 6xx / 7xx** (`render/kernels/adreno/`)
- **Intel N100 / UHD / Arc iGPU** (`render/kernels/intel_uhd/`)
- **Apple Silicon A/M-series TBDR** (Metal imageblock / MoltenVK)
- **Vulkan 1.3/1.4 `local_read` + subgroup compute cull** (`render/renderer_vk.c`)
