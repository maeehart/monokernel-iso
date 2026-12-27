# Directional Cover and Detail-Preserving Character Color

## Directional cover rules

Cover is evaluated per cardinal edge, not as an omnidirectional badge:

| Situation | Rule |
|---|---|
| Low cover between target and shooter | Shot remains valid; hit chance receives the low-cover penalty (`-25%` in Maskward). |
| Full cover between target and shooter | Direct fire is blocked. A shooter adjacent to that full cover may lean around it when a valid route exists. |
| Shot from another side | The target is flanked; the cover penalty does not apply. |
| No adjacent cover | Normal direct fire. |

`mk_cover_direction_mask()` reports adjacent cover as `MK_COVER_EAST`, `WEST`, `NORTH`, and `SOUTH`. `mk_cover_tier_toward()` evaluates the tier and direction from the target toward the actual shot origin. Thus a wall on the target's west side does not protect it from northern or southern attackers.

### Lean-out is not shooting through walls

`mk_shot_los()` keeps the original direct-ray fast path. Only when that ray is blocked **and the shooter is adjacent to full cover** does it try sideways muzzle candidates:

- Left/right perpendicular to the target direction.
- `0.70` and `1.10` world-unit reaches.
- Candidate tiles must be walkable and must not be the target tile.
- Every candidate still uses the normal elevation-aware `mk_has_los_3d()` ray.

A long or surrounding wall therefore remains blocked. The successful candidate is returned as `muzzle_x/muzzle_y` and `lean_dir`; Maskward uses that exact origin for aiming, muzzle flash, and tracers instead of drawing a shot through the wall from the character's center.

`MK_ShotPreview` carries `cover_dir`, `lean_dir`, and the muzzle origin. Maskward's cursor and sight lines expose these as `FULL W`, `LOW E`, `FLANK S`, `LEAN L`, and similar tags. Nameplates pack the adjacent cover mask into `FULL N+E`-style badges. Real-time projectile damage uses the same target-to-shooter direction in both SoA and baseline AoS paths instead of applying an omnidirectional cover flag.

## Detail-preserving character palette

The old shader computed `aColor * aInstTint.rgb`, which multiplied every material by one saturated color and made characters look monochrome. The shared `mkDetailTint()` vertex helper now:

- Normalizes the requested character hue without darkening the whole mesh.
- Applies the strongest hue to armor regions.
- Keeps dark suits, boots, and weapons mostly neutral.
- Adds a restrained complementary accent to secondary humanoid armor panels.
- Preserves natural head/skin/hair colors for civilian, medic, and trader meshes.
- Preserves weapon/datapad colors and bright visor/trim/emissive details.
- Leaves creature accent behavior more restrained than humanoid armor.

The helper is shared by generic, Mali G57, Intel UHD, and AMD iGPU vertex paths, so Maskward, Astral Breach, Snowball, and the engine demo all retain material contrast instead of receiving a game-specific color hack.

## Verification

- Engine tests cover western cover masks, low-cover directional penalties, full-cover flanking, a single tile that permits lean-out, a long wall that blocks every candidate, and real-time projectile damage from covered versus flank directions.
- Maskward integration tests verify the actual shot origin, `LEAN … FULL W` cursor text, `FLANK S`, sight-line metadata, and nameplate cover masks.
- Strict C99 builds and full engine/Maskward/Astral/Snowball tests pass.
- ASan/UBSan passes for all four projects.
- Generic/Mali/Intel/AMD shader paths and all game demo scenes render with `err=0x0`; close-up frames are used to check armor accents, natural heads, weapons, and grounding.
