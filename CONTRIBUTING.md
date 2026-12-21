# Contributing — Hardware Profiles & Benchmarks

**Monokernel Iso Engine** is a personal hobby project exploring hardware-specialized rendering & simulation kernels for **phones and low-end PCs**. Rather than one lowest-common-denominator shader, each GPU family gets its own clean kernel module under `render/kernels/<family>/`.

Community contributions (especially **new GPU/SoC hardware profiles and measured optimizations**) are very welcome!

---

## Rigor Rules (Required for Optimization PRs)

Every optimization commit and PR must include:

1. **One hypothesis per commit** — small, atomic commits so gains and regressions stay attributable.
2. **Exact benchmark numbers in the commit message**, including:
   - Device / GPU / driver string (`GL_RENDERER`, `GL_VERSION`)
   - Resolution, light count, instance count, camera pitch (`48L 152int @ WxH, pitch=0.42`)
   - Before vs after GPU frame time (`glFinish()` over 40 frames) and speedup ratio
   - `err=0x0` (zero GL errors)
3. **Visual parity check** — attach or commit a screenshot verifying no missing geometry, banding, or lighting breakage.
4. **No resolution/quality cheating** — unless explicitly labeled as a separate quality tier (e.g. half-res), compare apples-to-apples at the same resolution and live light count.
5. **No personal identifiers** — scrub device serials, hostnames, and LAN IPs before committing.

### Example Commit Message

```text
mali_g57: use linear view-ray unproject + zero-pow FP16 resolve

Device: ARM Mali-G57 MC2 (GLES 3.2 v1.r38p1, 2276x1080)
Scene:  48 dynamic lights, 152 instances, pitch=0.42, 40 frames glFinish
Before: PLS+G8 18.5 ms (2.71x vs FWD 50.3 ms)
After:  MALI_G57 12.1 ms (4.16x vs FWD 50.3 ms, 1.53x vs PLS+G8)
GL err: 0x0
```

---

## Adding a New Hardware Profile

1. Run the existing baseline on your hardware:
   - **Linux:** `make all test && ./build/iso_app --headless --bench48 --size 1920x1080` *(optional flags: `--profile <name>`, `--pitch <rad>`, `--zpre` / `--no-zpre`, `--top4`, `--shadows`, `--shadows-high`, `--shadows-inst`)*
   - **Android:** `make apk`, install, launch with `adb shell am start -n dev.monokernel.iso/.MainActivity --ez bench true`, and read `adb logcat -d -s MonokernelIso`.
2. Add your specialized shaders/kernel under `render/kernels/<gpu_family>/` (e.g., `adreno/`, `apple/`, `mali_g78/`).
3. Wire auto-detection in `render/renderer_gles3.c` via `MK_GpuProfile` (matching `GL_RENDERER`).
4. Add your device row and verified numbers to [docs/HARDWARE_PROFILES.md](docs/HARDWARE_PROFILES.md).
5. Open a PR referencing the corresponding `hardware-profile` issue!
