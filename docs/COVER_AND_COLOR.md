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
- Applies the strongest hue to primary armor plates, jackets, and coats.
- Uses a harmonious desaturated slate-trim accent on secondary panels instead of complementary color bands.
- Preserves natural material color on any vertex tagged with `aJoint.w` bit 2 (`flags |= 4u`), including skin, hair, bare hands, boots, leather belts/holsters/satchels, hats, and packs.
- Preserves weapon/datapad colors and bright visor/trim/emissive details.
- Leaves creature accent behavior more restrained than humanoid armor.

The helper is shared by generic, Mali G57, Intel UHD, and AMD iGPU vertex paths, so Maskward, Astral Breach, Snowball, and the engine demo all retain material contrast instead of receiving a game-specific color hack.

## Realistic 7.3-head humanoid models

All five humanoid meshes (`MK_MESH_RANGER`, `MK_MESH_ENEMY`, `MK_MESH_CIVILIAN`, `MK_MESH_MEDIC`, `MK_MESH_TRADER`) share an anatomical ~1.68 m adult skeleton (`hip=0.840`, `knee=0.460`, `ankle=0.080`, `L1=L2=0.380 m`, `waist=0.890`, `shoulder=1.260`, `neck=1.390`, `head=1.42..1.66`):

- Sculpted 9-ring×14-seg human heads (`add_sculpted_head`) with warm off-white sclera, colored iris + pupil, upper/lower eyelids, continuous 2-segment arched brows, 3-part anatomical nose (bridge, tip, flared nostrils, underside shadow), sculpted Cupid's-bow upper/lower lips + parting crease, 4-part ears (`add_sculpted_ear`: outer helix rim, recessed dark concha bowl, earlobe, tragus), and seamless sculpted hair dome with sideburns, banded bun, or beard/mustache.
- Articulated 5-fingered bare and gloved hands (`add_sculpted_hand`, ~114 tris per hand with 4-vertex shared quads): tapered palm, armored glove knuckle bars, 4 clearly separated 2-segment fingers (index/middle/ring/pinky with dorsal nail/tip shading), and opposable 2-segment thumb, in relaxed open and rifle/tablet grip poses across all five humanoids.
- Contoured elliptical waist belts (`add_contoured_belt`) with buckles, closed-lip rolled canvas cuffs, fitted wristwatch, multi-part lugged boots, and lean single-ring limb segments (`add_limb_seg`) that eliminate hidden buried joint spheres to keep total humanoid triangle counts lean (~2,608–3,302 tris, +3% to +11% net).
- Open-front split field trenchcoats and harbor dusters (`add_open_coat_loft`) on Medic and Trader so striding legs and boots remain visible during motion.
- FAST ballistic helmet + chinstraps + contoured neck gaiter + SAPI plate carrier + mag pouches + modern carbine (Ranger) and faceted riot helmet + crown crest + ear comm pods + respirator vocalizer/canisters/hoses + ceramic cuirass + breaching pulse rifle (Enemy).

## Architectural cover styles (`MK_TSTYLE_*`)

Games can encode an explicit architectural cover style in the upper alpha byte of `tile_colors[]` using `MK_TILE_RGBA_STYLE(r, g, b, MK_TSTYLE_*)` while remaining 100% backward-compatible (`0xFF = MK_TSTYLE_AUTO`):

- `MK_TSTYLE_BUNK`, `MK_TSTYLE_DRAIN_STASH`, `MK_TSTYLE_PUMP`, `MK_TSTYLE_SANDBAG_WALL`, `MK_TSTYLE_PALLET`, `MK_TSTYLE_STEAM_VALVE`, `MK_TSTYLE_FORGE_MACH`, `MK_TSTYLE_STALL` (paired bazaar awning or standalone wheeled merchant handcart), `MK_TSTYLE_SALVAGE`, `MK_TSTYLE_BLAST_SHIELD`, `MK_TSTYLE_SERVER_RACK`, `MK_TSTYLE_ARCHON_CORE`, `MK_TSTYLE_CONTAINER` (multi-tile unified corrugated steel ISO container), `MK_TSTYLE_PILLAR`, `MK_TSTYLE_BARS`, `MK_TSTYLE_CONSOLE`, `MK_TSTYLE_MEDCHEST`.
- Under every cover prop, `sample_neighbor_floor_rgb()` inherits the surrounding walkable floor color so props sit naturally on stone/deck instead of glowing colored squares.
- Even untagged `MK_TSTYLE_AUTO` maps automatically upgrade standalone low-cover tiles to slatted cargo pallets, 2D low-cover clusters to unified corrugated containers, and isolated full-cover columns to steel-flanged pillars.

## Verification

- Engine tests cover western cover masks, low-cover directional penalties, full-cover flanking, a single tile that permits lean-out, a long wall that blocks every candidate, and real-time projectile damage from covered versus flank directions.
- Maskward integration tests verify the actual shot origin, `LEAN … FULL W` cursor text, `FLANK S`, sight-line metadata, and nameplate cover masks.
- Strict C99 builds and full engine/Maskward/Astral/Snowball tests pass.
- ASan/UBSan passes for all four projects.
- Generic/Mali/Intel/AMD shader paths and all game demo scenes render with `err=0x0`; close-up frames are used to check armor accents, natural heads, weapons, and grounding.
