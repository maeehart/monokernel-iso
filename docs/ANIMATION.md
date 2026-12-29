# Shared Biomechanical Animation

The engine has one procedural animation controller for both `MK_World` entities and overlay-only characters. Games do not need separate time-based walk cycles: the same CPU state produces the legacy `height_q8` packet and the extended 32-bit pose consumed by the GLES vertex shader.

## Capabilities

- Two-bone analytical leg IK (`mkLegIK`) with grounded feet and scale-aware stride length.
- Two-bone analytical arm IK (`mkArmIK`) keeping shoulders rigidly anchored to the clavicle while hands stay locked on weapon grips/tablets across idle, aim, fire, crouch, and vault poses.
- Dense lumbar-to-thorax spine lofting with rigid upper-thorax bone weighting so ribcages, armor plates, backpacks, pauldrons, and arms rotate as one inseparable unit even under large aim twists.
- Distance-locked gait phase: `gait_phase += distance / (stride_cycle * visual_scale)`.
- Walk, jog, sprint, strafe, and backpedal selection from actual displacement and aim direction.
- Independent lower-body heading and upper-body aim, including a standing aim deadzone and step-pivot outside it.
- Deep cover crouch (`MK_ANIM_CROUCH`), crouched combat locomotion (`action2 == 1` on walk/jog/sprint/strafe/backpedal/aim/fire clips so units move low while tracking threats), and automatic damage flinch.
- Eighteen clips: calm idle, combat idle, walk, jog, sprint, strafe, backpedal, crouch, aim, snap fire, burst fire, melee, throw, flinch, heal/use, plus three acrobatic clips sharing wire `clip == 15` via `action2`:
  - `MK_ANIM_DASH` (`action2 == 3`): headfirst flying dive -> 360° diagonal judo ukemi shoulder roll -> crouched recovery.
  - `MK_ANIM_DIVE_COVER` (`16`, `action2 == 1`): headfirst leap straight into a deep cover crouch.
  - `MK_ANIM_VAULT` (`17`, `action2 == 2`): one-hand athletic parkour vault over waist-high `MK_TILE_VAULTABLE` cover (`mk_can_vault_between()` / `mk_find_path()`).
- Desynchronized per-actor tempo and macro idle rhythm (`MK_AnimState.seed` preserved across `mk_anim_state_snap()`), driving contrapposto weight shifts, saccadic look-and-hold idle glances, asymmetric breathing, live cover-crouch peering, relaxed asymmetric unarmed arm hang, and natural foot toe-out.
- Damped natural head/torso follow (`smooth_aim_yaw`), vestibular head stabilization during forward strides, centripetal turn-in banking packed into unused locomotion byte 3, and clean double-support foot-plant settling on stops.
- Baked per-vertex anatomical crevice AO (`aJoint.z`), material-aware skin/cloth/armor/weapon VS shading with true-emissive gating, soft FoW-aware analytical ground contact shadows (`draw_contact_shadows`), and exact per-bucket attribute-8 (`aInstAnim2`) offset binding on non-MDI GPUs (Mali-G57 / GLES 3.0).
- Explicit one-shot triggers for game actions and clean pose reset for teleports, save loads, and entity-pool reuse.
- Standalone `MK_AnimState` API for games whose characters are rendered through `mk_renderer_set_overlay()` rather than emitted by `MK_World`.

This is procedural low-poly animation, not motion capture. “Zero slip” refers to the planted-foot planar stance invariant shared by the CPU and shader; heel/toe roll and swing-foot lift are intentional.

## World entities

`mk_step_fused_soa()` updates animation after movement and before instance emission. A game only needs to supply intent:

```c
mk_anim_set_aim(&world, unit_id, target_yaw);
mk_anim_set_stance(&world, unit_id, MK_STANCE_COMBAT);
mk_anim_trigger(&world, unit_id, MK_ANIM_FIRE_SNAP, 0.24f);
/* Acrobatic transitions: */
mk_anim_trigger(&world, unit_id, MK_ANIM_DASH, 0.46f);       /* headfirst ukemi roll */
mk_anim_trigger(&world, unit_id, MK_ANIM_DIVE_COVER, 0.40f); /* headfirst dive into cover */
mk_anim_trigger(&world, unit_id, MK_ANIM_VAULT, 0.44f);      /* parkour vault over MK_TILE_VAULTABLE cover */
```

Mark waist-high obstacles that characters may climb/vault over with `MK_TILE_VAULTABLE | MK_TILE_LOW_COVER` (leaving prison bars, railings, and walls without `MK_TILE_VAULTABLE` so pathfinding never vaults through bars). `mk_find_path()` emits 2-tile cardinal vault edges wherever `mk_can_vault_between()` succeeds.

Use `mk_anim_set_scale()` whenever a game changes a rigged mesh's visual scale. The same scale must be used by the CPU stride calculation and the GPU instance or feet will slide. Use `mk_anim_snap_pose()` after a teleport, save restore, or recycled entity-slot reuse; intentional scale and stance are preserved while transient action, crouch, speed, and gait history are cleared.

## Overlay characters

Initialize and update a standalone state, then write its two pose channels into the overlay instance:

```c
MK_AnimState rig;
mk_anim_state_init(&rig, x, y, hp, yaw, entity_seed);
mk_anim_state_set_scale(&rig, rendered_mesh_scale);
mk_anim_state_set_aim(&rig, target_yaw);
mk_anim_state_update(&rig, MK_MESH_RANGER, MK_TEAM_ENEMY,
                     MK_ENT_ACTIVE | MK_ENT_ALIVE,
                     x, y, hp, yaw, dt);

MK_Instance *overlay = /* next overlay slot */;
mk_anim_state_write_instance(&rig, overlay);
overlay->yaw_u16 = pack_yaw_u16(rig.legs_yaw); /* game-local yaw packer */
```

`mk_anim_state_write_instance()` intentionally does not overwrite position, tint, mesh ID, or scale. Overlay attachments that are separate instances are not bone-attached; games needing rigid attachment to a hand/head must transform those attachments themselves.

## Packing and compatibility

- `height_q8` retains the original phase/amplitude/action layout for backward compatibility and non-humanoid meshes.
- The renderer's upload scratch reuses `MK_Instance.entity_id` for `MK_AnimState.packed_ext`; CPU-side `MK_World.instances[]` retains the real entity ID for game logic and tint lookup.
- Extended pose bytes carry torso twist, local travel angle, clip, stride bucket, and normalized action time.
- Non-rigged props and organic nest pulses can continue using the legacy packet.
- Shadow-cache hashing includes quantized twist/travel/action progress and the complete clip+stride byte, preventing stale poses when strafing or changing stride bucket.

## Verification

The core suite checks all 16 stride buckets and clip IDs, exact planted-foot stance math at walk/jog/sprint speeds, strafe/backpedal selection, independent aim, step-pivot, crouch, action triggers, automatic flinch, standalone overlay packing, scale-aware distance locking, and full pose-reset behavior.

For the standalone-API refactor (baseline `7254668`), the following checks passed:

- Strict C99 `-Wall -Wextra -Werror -Wpedantic` builds.
- Core, Astral Breach, Snowball, and Maskward logic tests.
- ASan + UBSan with leak detection for core, Astral Breach, and Snowball.
- Headless GLES renders on generic, forced Mali G57, forced Intel UHD, and forced AMD iGPU profiles, all `err=0x0`.
- Astral Breach: seven demo scenes, all `err=0x0`.
- Snowball: four demo scenes, all `err=0x0`; close-up frames checked for grounded feet and coherent poses.

Same-host paired CPU A/B against `7254668`, five alternating runs per binary, median 3D SoA tick time (shared host, so small deltas are noise rather than a performance claim):

| Entities | Baseline | Refactored | Delta |
|---:|---:|---:|---:|
| 4,096 | 0.931 ms | 0.941 ms | +1.07% |
| 16,384 | 4.704 ms | 4.725 ms | +0.45% |
| 32,768 | 13.079 ms | 12.734 ms | -2.64% |

No N100 or live TV session was paused or used for this A/B.
