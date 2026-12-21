# TruVoxel — Engine Plan

A from-scratch Vulkan voxel engine targeting **4 million visible voxels at 2.5 mm per voxel**,
whose world representation *is* the acceleration structure for path tracing.

---

## 1. Goals and what the numbers imply

| Requirement | Consequence |
|---|---|
| 2.5 mm voxels | 400 voxels per metre. 1 m² of surface ≈ 160 k surface voxels. A 100 m × 100 m × 10 m scene stored densely would be ~6.4 × 10¹² voxels, so storage **must be sparse and hierarchical**. |
| 4 M voxels on screen | That is about one voxel per pixel at 1440p (3.7 M px), so the image is close to pixel-dense. Per-voxel geometry (cubes as triangles = 48 M+ tris) is the wrong primitive; **ray traversal of a sparse grid** scales with pixels, not voxels. |
| Path-traceable data | The same structure used for primary visibility must answer arbitrary incoherent ray queries (bounces, shadow rays) fast, so it must support **empty-space skipping at every level**. |
| From scratch on Vulkan | No engine, no voxel library. Allowed external pieces: windowing (GLFW or SDL3), the Vulkan loader (volk), a GLSL/Slang → SPIR-V compiler at build time. Memory allocation, render graph, voxel structures, denoiser are all ours. |

**Performance targets (first-class, measured in CI-able benchmarks):**
- Reference GPUs: Intel Arc A770M (16 GB; compute about RTX 4070 class, so the compute
  backend is the default and is tuned for it) and NVIDIA RTX 3060 12 GB (faster hardware ray
  tracing; the candidate for the hw backend and `auto`). Both are benchmarked in M14.
- Floor on both: ≥ 60 fps at 720p and ≥ 30 fps at 1080p, primary visibility + 1 spp,
  2-bounce path tracing. Goal: ≥ 60 fps at 1440p (headroom at the lower resolutions).
- ≥ 4 M *unique* voxels hit by primary rays in the benchmark scene (measured, not estimated — see §8).
  Unique voxels cannot exceed hit pixels, so this is checked at 2160p (8.3 M pixels; the
  benchmark's `unique_4m` scenario); at 1440p (3.7 M pixels) the equivalent is close to one
  distinct voxel per pixel.
- World size: at least 160 m × 160 m × 40 m addressable; ≥ 1 billion stored voxels streamed.
- Edit latency: a 10 k-voxel edit visible within the next frame.

---

## 2. Core data structure: sparse 64-tree with bitmask bricks

One structure serves rasterization-free primary rendering, path tracing and editing.

### 2.1 Hierarchy

A **64-tree**: every node covers 4 × 4 × 4 children and stores a 64-bit occupancy mask
(one bit per child). Levels at 2.5 mm:

| Level | Covers (voxels) | Size |
|---|---|---|
| L0 voxel | 1 | 2.5 mm |
| L1 leaf brick | 4³ | 1 cm |
| L2 | 16³ | 4 cm |
| L3 | 64³ | 16 cm |
| L4 | 256³ | 64 cm |
| L5 | 1024³ | 2.56 m |
| L6 | 4096³ | 10.24 m |
| L7 | 16384³ | 40.96 m |
| L8 root | 65536³ | 163.84 m |

Why a 64-tree rather than an octree or flat brickmap:
- 3 bits per axis per level → half the depth of an octree, so fewer dependent memory loads per ray.
- A 64-bit mask fits in two registers; "is anything in this direction" is a mask AND + `findLSB`.
- `bitCount(mask & ((1 << i) - 1))` gives a child's index in a densely packed child array, so empty children cost **zero** bytes.

### 2.2 GPU memory layout

```
struct Node {            // 12 bytes, stored as 3 × uint32 (16 B aligned option for speed)
    uint64 childMask;    // bit i set → child i exists
    uint32 childBase;    // index of first child in node pool (or leaf pool at L2)
};
struct LeafBrick {       // L1: 4³ voxels
    uint64 voxelMask;    // which voxels are solid
    uint32 attrBase;     // index into attribute pool, packed by popcount
};
struct VoxelAttr {       // 4 bytes per solid voxel
    uint16 material;     // index into material table
    uint16 normalOct;    // octahedral-encoded normal (optional; else derived from neighbours)
};
```

- **Node pool**, **leaf pool**, **attribute pool**, **material table**: four storage buffers
  with buffer device addresses, suballocated by our own allocator.
- Only surface voxels are stored by default (interior is implied solid via a per-node
  "interior" flag), which keeps 4 M visible voxels at ≈ 16 MB of attributes.
- Memory estimate for 1 B stored surface voxels: ≈ 4 GB attributes + ≈ 0.6 GB nodes/leaves.
  Above VRAM, sectors stream (§6).

### 2.3 Chunks and sectors (nested)

Two nested units, both aligned to tree levels (a level-L node is 4^L voxels per side, so
sizes are powers of 4 voxels; 1 m = 400 voxels would straddle two levels):
- **Chunk = L4 node (256³ voxels, 0.64 m).** The unit of editing. Each chunk keeps the
  nodes and attributes below its root in its own block of the pools, so an edit rebuilds
  one chunk (a few ms for surface terrain) and replaces only that block; its root node
  lives in its parent's child run and is rewritten in place.
- **Sector = L7 node (64³ chunks, 40.96 m).** The unit of streaming and of the world
  grid. A top-level hashed grid maps sector coordinates → sector root node. World coordinates are `int32` voxel units
(±5,300 km range); rendering is camera-relative to avoid float precision loss.

---

## 3. Rendering architecture

### 3.1 Two traversal backends behind one interface

1. **Compute traversal (baseline, runs on every Vulkan 1.3 GPU).**
   Hierarchical DDA through the 64-tree in a compute shader. Steps: descend while the
   child bit is set, otherwise advance the ray to the exit of the current empty cell at
   the *coarsest* empty level (this is the empty-space skip). Stack-free: a short
   restart-from-ancestor scheme using the integer voxel position keeps register use low.
2. **Hardware ray tracing (`VK_KHR_ray_tracing_pipeline` / `VK_KHR_ray_query`).**
   Each non-empty **L2 node (4 cm, 16³ voxels)** becomes a procedural AABB in its
   chunk's BLAS. The intersection shader runs the same DDA, but only over the 16³ interior.
   TLAS = one instance per resident chunk and dynamic object. HW handles the coarse levels; we handle the fine ones.

Both backends share the GLSL traversal code (`voxel_traverse.glsl`) so results are
bit-identical, and the benchmark can compare them. Choosing which backend to use is a
runtime capability check.

As built (M11, src/voxel/hw_boxes.hpp, src/render/hw_scene.hpp, shaders/common/hw_traverse.glsl):
`VK_KHR_ray_query` from the existing compute passes (no ray tracing pipeline or SBT): the
"hw" variants of primary, shade, pathtrace and cache_refresh are the same shaders compiled with
`TV_HW_RT`. The world is cut into boxes: every non-empty L2 node (16³, "walk" boxes) and,
for LOD, every non-empty group or node larger than 16 below the root ("cell" boxes, because a
LOD leaf can be larger than an L2 node and cover empty space). One BLAS of AABBs per chunk
(L4, 256³; rebuilt when an edit changes the chunk), one BLAS for the cell boxes (cached per
chunk plus the few larger than a chunk; rebuilt when they change), and a TLAS per frame slot
(kept storage) with the chunks, the cell boxes (masked off while LOD is off) and one
instance per active object. Memory (M14d, `render/hw_scene.hpp` has the contract): the AABB inputs are
transient (one Upload staging buffer per frame holds all the builds' AABBs and is released
through the DeletionQueue; a BLAS does not need its input after the build); the prims (`GpuHwPrim`)
live in one GpuOnly buffer with a range per chunk and one for the cell boxes from a best-fit
range allocator (`render/hw_ranges.hpp`; a range is reused when the new boxes fit, the buffer
grows 1.5x GPU-side with offsets unchanged), and an edit writes only its chunks' ranges
(Upload staging, `vkCmdCopyBuffer`, barriers; an instance's custom index is its range offset);
chunk BLASes are built with ALLOW_COMPACTION and compacted (at most 64 per frame, from the
compacted sizes queried when they were built, read back by the slot's next frame; only when it saves
at least max(10 %, 4 KiB), `--hw-compact-min KiB` overrides, 0 = whenever not larger; the original goes
to the DeletionQueue); the cell BLAS is rebuilt on every coarse change and is never compacted; a frame's
BLAS builds share one scratch buffer per slot in batched build calls (<= 8 MiB each; kept, released after
120 slot-frames without a BLAS build, shrunk when the need stays under 1/4 for 120); each slot's TLAS is built with ALLOW_UPDATE and refitted (UPDATE, src = dst)
while its instance list keeps its signature (BLAS addresses, custom indices, masks, SBT offsets:
moving objects only change transforms), with a full BUILD every 64th update and whenever the
signature changes (chunk rebuilt or compacted); a slot whose instances (transforms included) and BLAS
contents are unchanged records nothing (static frames). `--hw-expect updates,compaction` (with `--hw-compact-min 0` on lavapipe) fails a run
that never refitted (with the periodic rebuild) or compacted; test `gpu_hw_accel`. Measured on
lavapipe (which reports a compacted size equal to the original: the path runs, nothing is
saved): terrain 1024 with LOD (6784 fine + 2081 cell boxes), host-visible 286 KiB (AABBs 208 KiB,
prims 69 KiB, instances 2.6 KiB) to 2.6 KiB and +80 KiB device-local (prims buffer incl. spare
capacity); streamed terrain 2048 (8533 + 8563 boxes) 538 KiB to 3.5 KiB host-visible, +152 KiB
device-local; the BLAS/TLAS storage is as before (0.9 and 1.6 MiB), compaction savings 0 there.
For each candidate box the ray query loop runs the compute DDA
restricted to that box (`tvTraceRayBox`, mirrored on the CPU by `voxel::raycastInBox`), or the
object's own DDA, and keeps the nearest hit with an order-independent rule. Results equal the
compute backend except where a ray grazes a cell edge or corner (a walk that starts at a box
face can round into the neighbouring cell); `--verify` checks the hw frame against the CPU
with the same grazing rules, and `--backend-check` compares the two backends. Water stays a
DDA after the query. `--backend compute|hw|auto` (default auto: hw on NVIDIA RTX GPUs, compute elsewhere, Intel Arc included until a benchmark there says otherwise; F9 toggles). The box sets
are only kept up to date while the hw backend is in use (a switch rebuilds them once); a tree
of root level < 2 cannot be cut into boxes and renders with compute. Check runs that ask for
hw fail unless the hw path ran (`--hw-expect coarse,objects` also requires hits on cell boxes
or objects) and exit 77 (skipped) when the device has no ray queries.

### 3.2 Frame graph (per frame)

1. **Upload**: apply edit/stream deltas from staging ring buffer; update node masks upward; mark dirty sectors.
2. **AS maintenance (HW path)**: rebuild BLAS of dirty sectors (budgeted N per frame), refit TLAS.
3. **Primary visibility**: one ray per pixel → visibility buffer
   (`voxel id`, `hit t`, `face/normal`, `material`, motion vector). Ray start can be
   accelerated with a low-res "beam" pre-pass (one start distance per 8×8 tile, see "Beam pre-pass (M14b)" below).
4. **Path tracing**: from the visibility buffer, 1 spp, N bounces (default 2),
   next-event estimation against an emissive-voxel light list + sun/sky,
   all shadow and bounce rays through the same traversal.
5. **Light cache** (§4.2): primary hits read their voxel face's cached light; bounce rays
   stop at faces whose cache entry has converged; a per-frame budget of samples refreshes
   visible entries and detects lighting changes.
6. **Denoise**: temporal reprojection keyed by voxel id (a pixel that still sees the same
   voxel face keeps its history) + variance-guided à-trous (SVGF-style), written by us.
7. **TAA / upscale, tonemap, UI, present.**

A small render-graph layer handles barriers (synchronization2), transient image aliasing,
and timestamps for every pass.

**Beam pre-pass (M14b).** On the compute backend a pre-pass `beam` (`shaders/beam.comp`, one invocation per 8×8
pixel tile, before `primary`) writes one float per tile, `tBeam`, such that no primary ray of the tile meets a solid
cell of the world before it; `primary` starts each ray's *world* walk at `t >= tBeam` (`tvTraceRayBoxFrom`,
`tvTraceSceneFrom`; objects and water are traced from t = 0 as before, so they need no handling here). All rays of a
tile share the camera origin, so a tile is a pyramid: the direction components `d_a = forward + right·sx + up·sy` over the
tile's pixel rectangle (clipped to the image, ±1 px of slack for the TAA jitter and rounding) lie in per-axis intervals,
and at a given t a ray's coordinate on axis a lies in `[o_a + t·dlo_a, o_a + t·dhi_a]`. A ray can be inside an aligned
box only at t where that interval meets the box's slab on every axis: two linear inequalities per axis, i.e. an interval
of t, whose lower end maximised over the axes is a lower bound of the entry t of any ray of the tile (a slab test with
interval directions, no per-ray work). `tBeam` is the minimum of that bound over the occupied boxes, found by a
front-to-back depth-first walk of the 64-tree with pruning by the best so far: a set child is a candidate once it is at
most 16 voxels wide. LOD (lod.hpp) and truncation are handled by widening the candidates to every cell the traversal can
report: with LOD on, a set child whose 2×2×2 group is a leaf by the same `tvLodIsLeaf` (distance from the camera, detail
floor `minCell`) contributes the group's box, one that is itself a leaf its own box (a group or collapsed child is hit
as a whole, also where its children are empty); a truncated node (M12, level >= 2) is a candidate as a whole. The leaf rule
depends on the camera, not on the ray start, so starting later cannot change which cell is hit. A margin of 2 voxels plus
1e-4 of the distance covers the float rounding of the walk; no candidate gives `TV_FAR` (the walk is skipped: a miss
with 0 steps), a full DFS stack gives 0 (no skipping). The hardware backend does not take a beam start: its ray query
already skips empty space in the TLAS, and the per-candidate box walks start at their box entry. The pass is a graph pass
named `beam` (GPU timing like the others). `--beam on|off|check` (process-wide, default on): `check` additionally renders
`primary_ref` (the same pass without the beam) and `beam_compare` counts the pixels whose visibility texel differs, steps
excluded (`FrameStats::beamMismatch`); the renderer logs `beam-check: ... PASSED|FAILED` at exit, and the run exits 1 on a
mismatch (`VoxelRenderer::beamCheckFailed()`, read after the final `waitIdle`). `FrameStats::beamOverflow` counts the tiles
whose walk ran out of its 96-entry stack (start 0, still correct; counted when counting is on; logged as `overflow tiles N`).
Measured with `--beam check --count`: no overflow on terrain 4096 (camera near the ground at the centre and in a tree corner,
also streamed), nor on the models scene (streamed and verified). The `gpu_beam_*` CTests run
it with `--verify` / `--stream-check` on terrain (LOD off/on, detail floor, camera inside and outside the tree), spheres,
objects, water, streamed terrain and car (truncated nodes), the models scene, and `gpu_beam_far` (streamed terrain 32768 with the camera at
(32000, 40000, 32000)); the primary hits are identical with and without the beam. The tests fail on the exit code, not on a
PASS regex (ctest takes a PASS_REGULAR_EXPRESSION match over the exit code). `TV_LOG_STEPS=1` logs the traversal steps of every counted frame (dev aid). Measured on lavapipe with
`--count` (steps per ray, exact; hits identical; the pre-pass's own work is not in the steps) and `--log-gpu-timings`
(milliseconds on a shared 4-core CPU, indicative only):

| scene (render size) | avg steps off → on | max steps off → on | primary ms off → on (+ beam ms) |
|---|---|---|---|
| terrain 512 (960×540) | 18.9 → 11.5 | 102 → 94 | 127 → 86 (+4.4) |
| terrain 1024 (960×540) | 20.7 → 13.7 | 222 → 208 | 177 → 143 (+5.8) |
| terrain 2048 (960×540) | 23.1 → 11.1 | 107 → 98 | 217 → 150 (+8.1) |
| terrain 1024, camera near the ground (960×540) | 25.0 → 9.5 | 141 → 138 | 243 → 146 (+13) |
| models, 3 streamed models (480×270) | 25.0 → 9.3 | 124 → 117 | 71 → 61 (+4.4) |
| models (960×540) | 25.0 → 7.9 | 139 → 131 | 294 → 145 (+16) |

The beam removes the empty-space descent near the camera: a third to two thirds of the average steps. The maximum
barely moves (the worst rays are near-surface rays inside the geometry, which no start distance shortens). The pre-pass
costs about 3-10 % of the primary pass here (one invocation per tile, a pruned tree walk). On the reference GPUs the
gain is to be measured with the benchmark suite; `--beam off` gives the baseline.

### 3.3 Appearance at 2.5 mm

At this scale blocky cube normals look like noise. Per-voxel normals come from either
the stored octahedral normal (imported/sculpted data) or a 3³-neighbourhood occupancy
gradient computed when a brick is built. Shading uses that smooth normal; the hit position
stays exact on the cube face, so shadows remain correct.

---

## 4. Path-tracing acceleration from the voxel data

This is the central reason for the design. The voxel structure is reused in four ways:

### 4.1 The tree *is* the BVH
No separate triangle BVH is built. Bounce and shadow rays use the hierarchical DDA, so
empty space is skipped at whatever level is empty (up to 41 m per step at L7). Shadow rays
use an **any-hit early-out**: they stop on the first set bit, without computing attributes.

### 4.2 World-space light cache on voxel faces
Lighting is stored where it happens, on the surfaces, not in screen space. Materials are
diffuse (Lambertian), so the light leaving a voxel face is the same from every viewing
direction: once a face has converged, it stays valid however the camera moves, and an area
that is revisited shows converged lighting immediately instead of restarting accumulation.

- **Storage.** A GPU hash table keyed by (voxel, face), the same open-addressing scheme as
  the M3 unique-voxel set (§8), holding an irradiance estimate per entry: running mean,
  luminance second moment and an effective sample count. Entries are created on demand
  by primary hits (only visible faces get one) and evicted least-recently-seen under a
  memory budget. Resolution is a setting: per 2.5 mm voxel face (exact, ~4.7 M visible
  faces at 2160p, ~200 MB) or per 1 cm cell face (L1, 64× fewer entries, slightly blurred
  lighting, interpolated with the stored normal).
- **Use.** The primary hit reads its face's entry directly (shown when converged enough,
  blended with the pixel's own samples otherwise). Bounce rays that hit a face with a
  converged entry read it and stop, giving multi-bounce light at a 1-bounce cost.
- **Updating.** Every visible entry receives a small budget of fresh path samples per
  frame. History is capped (e.g. 400–1000 effective samples) so the estimate never stops
  responding entirely.
- **Change detection.** A moving object, an edit or a light change can alter lighting far
  from where it happens (a shadow), so invalidation cannot be done by region alone. Each
  entry compares its fresh samples with its stored mean and variance; when they disagree
  beyond noise (shadow arrives or leaves, light switched), the entry's history is cut back
  so it re-converges within a few frames. Edits (M8) additionally reset entries on and
  next to edited voxels, and a sun or sky change resets everything.
- **Trade-off.** After a lighting change, faces can show the old light for a few frames
  (ghosting) until detection catches it; the thresholds trade that lag against noise.
- **Ground truth.** M4's plain per-pixel accumulation stays available, and the cached
  result must converge to it (same estimator, checked like M4's CPU reference).

### 4.3 Conservative mip occupancy for cone and soft queries
Each node mask is a perfect "is anything here" mip. Used for:
- ambient-occlusion / soft-shadow cone tracing at coarse levels,
- choosing how far to march before descending (empty-space skipping),
- LOD: distant rays can stop at L2/L3 and use a pre-averaged material ("prefiltered voxel"),
  which also cuts aliasing.

### 4.4 Emissive voxels as a light structure
Emissive voxels are collected per sector into a light list with a power-weighted alias
table, enabling next-event estimation from millions of small emitters.

**ReSTIR DI (M14c).** `--restir off|ris|temporal|full` (`--restir-m N`, default 16 candidates;
default `off`, bit-identical to the plain estimator and compiles nothing new into the hot
pipelines). It replaces the emissive NEE at the *primary* surface of diffuse and rough
(roughness >= 0.35) specular world hits; water, glass, objects, sharp specular, the sun and all
later bounces keep the per-vertex NEE. M candidates come from the alias table (light by luminance
power, face axis uniform 1/3 on the side facing the shading point, point uniform on the face),
target p^ = luminance of the unshadowed f Le cos G, weighted reservoir sampling, and one
visibility ray at the end (contribution = f Le cos G V W, W = wSum / (M p^)). Because the source
density does not depend on the pixel, reservoirs can be reused exactly: `temporal` reprojects with
the reproject.glsl rules (history M capped at 20x the current M; reset on edits, light-list
changes, mode changes and history resets); `full` adds 4 spatial neighbours (disk radius
clamp(h/16, 2, 16) px, same class / normal / distance within 10 %). Reuse uses the unbiased
combination (Bitterli et al. Alg. 6, normaliser Z over the reservoirs whose pixel could have
produced the sample, visibility excluded from p^). MIS with the first bounce: when ReSTIR handles
a pixel, the emission found by the first bounce on a level-0 light voxel gets weight 0 (ReSTIR
covers it); collapsed LOD cells, floor cells and objects keep today's rule. The light cache's
refresh paths never use ReSTIR. Design notes: "ReSTIR DI (M14c)" in `src/render/pt_common.hpp`.
Memory: a reservoir is 16 B. `ris` allocates one reservoir buffer plus the 16 B/px direct buffer
(32 B/px: 265 MB at 3840x2160); `temporal` and `full` need the previous final reservoirs and two work
buffers (3 x 16 B + 16 B = 64 B/px: 530 MB at 3840x2160, a large share of the 4 GB GTX 1650 minimum
target, so pick `ris` or a lower render size there). The buffers are allocated on first use and freed
when the mode is switched back to `off`. Packing the reservoir (e.g. M as 16 bit) was not done: the
in-place temporal/spatial passes need the three buffers anyway.
Measured on lavapipe (`--scene lamps`, 1024 emitters, 1 bounce, relative luminance RMSE of one
frame's single sample against a 64 spp CPU reference). One sample's RMSE is heavy tailed, so it varies
with the noise realization (the render size is the only knob; there is no seed option): the absolute
off RMSE is 0.65-0.75 at 72x41..100x56 but 0.09-0.13 at 97x55, 104x58, 110x62, 120x68 (the cause of
this two-level behaviour was not investigated: the ratios between the modes survive it). Ratios to off over
nine sizes (72x41, 80x45, 90x51, 96x54, 97x55, 100x56, 104x58, 110x62, 120x68): ris 0.54-1.14 (median 0.66),
temporal 0.37-0.49 (median 0.42), full 0.39-0.61 (median 0.45). At 96x54: off 0.66, ris 0.44, temporal
0.29, full 0.34. `gpu_restir_variance` checks the median ratio over four sizes (96x54, 90x51, 97x55,
104x58): ris <= 0.85, temporal and full <= 0.70 (measured medians 0.63, 0.45, 0.56), and that off
is above 0.03 at every size; it takes about 90 s on lavapipe.
Open item: pixels shown from the light cache (M6) still run the ReSTIR stages; the work is wasted
there; the stages could skip them. Left as is.

---

## 5. Engine foundation (from scratch)

| Module | Contents |
|---|---|
| `core/` | logging, assertions, math (vec/mat/int3, morton codes), job system, file IO, timers |
| `platform/` | window + input via GLFW/SDL3 (the only non-Vulkan runtime dependency) |
| `gpu/` | instance/device selection, queues, our own device-memory suballocator (TLSF), buffers/images, descriptor heap (descriptor indexing, bindless), pipeline cache, shader hot reload, timestamp queries |
| `render/` | render graph, passes (visibility, path trace, cache, denoise, TAA, tonemap), debug views |
| `voxel/` | 64-tree build/edit on CPU, GPU mirror, sector manager, streaming, BLAS manager |
| `world/` | procedural generators, `.vox` / raw-volume importer, mesh → voxel converter, serialization |
| `tools/` | benchmark runner, scene generators, stats overlay |
| `shaders/` | GLSL (or Slang) — shared `voxel_traverse.glsl`, `pt_*.glsl`, `denoise_*.glsl` |

Language **C++20**, build **CMake**, shaders compiled to SPIR-V at build time with
`glslangValidator` (or `slangc`). Validation layers on in debug builds.
Target Vulkan **1.3** baseline (dynamic rendering, synchronization2, buffer device address,
descriptor indexing); ray tracing extensions optional.

---

## 6. Streaming, editing and LOD

- **CPU authoritative copy** of resident sectors in the same 64-tree format (so building a
  sector on CPU = memcpy to GPU).
- **Edits** (break/place a voxel, sphere, box, brush; M8): all edits of a frame are
  gathered per chunk; each touched chunk is rebuilt once (its node block, attributes and
  LOD data) on a job thread, its ancestors' masks and LOD entries are updated up to the
  sector root, and only the changed blocks are uploaded through a staging ring in step 1 of
  the frame graph. A per-frame rebuild budget queues the rest (an explosion spreads over a
  few frames; a single break shows next frame). An edit on a chunk's border also refreshes
  the LOD data of the neighbouring chunk (face weights see across it). An optional settle
  window (default 0 ms; e.g. 300 ms, at most 2 extra edits) can delay a rebuild to batch
  bursts, for comparison. Allocation is per-chunk blocks with free lists per sector, so a
  sector can be compacted independently.
- **Streaming**: sectors load/unload by distance and frustum; distant sectors keep only
  levels ≥ L3 (coarse LOD with prefiltered materials), dropping leaf and attribute data.
- **Disk format**: per-sector compressed blobs (node arrays + attributes, LZ4/zstd optional later).

As built (M12, src/voxel/stream.hpp, truncate.hpp, world.hpp "Streaming"): streaming works
per chunk inside the one rootLevel-8 world (163.84 m); sectors, a hashed sector grid beyond
it and a disk cache are deferred. Each chunk has a tier: Full (every voxel, editable), or
coarse L2 / L3 / L4, which keep only the chunk's nodes of level >= 2 / 3 / 4. The kept
nodes of the lowest level are *truncated* (a flag in `Node::reserved`, children dropped),
and the traversal stops at their 2x2x2-child groups (8 / 32 / 128 voxels) as if those
groups were LOD leaves. Their NodeLod and records come from the full content, built before
truncation, so a coarse chunk looks exactly like the LOD of the full chunk wherever its
groups would have been leaves anyway. The policy gives a chunk the coarsest tier whose
groups are at most `streamBias` pixels across from the nearest point of the chunk (finer
tiers on request at once; coarser ones only past a hysteresis margin). So with
`streamBias <= lodBias` a settled streamed view is the same image as the fully resident
world, and a larger stream bias trades mid-distance coarsening for memory. Content comes
from a `ChunkSource` (the terrain scene generated per chunk on the World's workers, borders
from the neighbours or the source), or from the chunk's retained full tree when it was
edited (kept in CPU memory; disk later). Edits apply only to Full chunks (the ones near
the camera); edits elsewhere are dropped and counted. Not covered: emissive voxels in
coarse chunks leave the light list (they still glow when hit), voxel queries (physics,
water ground) see coarse chunks as empty, and the top region is rebuilt whole whenever
the set of resident chunks changes.

GPU memory budget (M14d, `StreamBudget`, `StreamPolicy::update`, src/voxel/stream.hpp). The distance
policy alone can want more than a card holds. `--stream-memory MiB` (0 = none) caps the bytes the committed
chunks take in the GPU scene (`World::StreamStats::gpuBytes`: the nodes with their LOD data, attributes and
LOD records of every committed chunk, each block counted at the size class the arena gave it, i.e. rounded
up to the pool's classes (four per octave, below), not its used elements; `usedBytes` is the elements in
use, `pow2Bytes` what power-of-two classes would take, `reservedBytes` the arenas' extent and
`capacityBytes` the flat arrays' allocated capacity). Not counted: the arrays' own spare capacity
(`spareCapacity`: the high water plus headroom, rounded to a power of two, at most about 2.5 x the high
water) and, while an array grows, the old buffer next to the new one; the default budget leaves that room
(it is a fraction of the heap). Default budget (logged; `benchmark` JSON `stream.budget_source`): a discrete GPU 35 % of
the largest DEVICE_LOCAL heap less the device-local memory the allocator has reserved at startup (the
renderer's targets and pools; host-visible and staging blocks are not subtracted), at least 64 MiB;
an integrated, CPU or virtual device (its DEVICE_LOCAL heap may be a small carve-out of the system
memory) 25 % of the largest heap of any kind, the same deduction, at least 64 MiB. (`--stream-budget N`
keeps its meaning: tier results per commit.) The policy projects the bytes of the tiers it wants (a
resident chunk at its tier costs its committed bytes, any other tier the mean of that tier's committed
chunks, with terrain defaults until four chunks of the tier exist) and, over the budget, coarsens the
farthest chunks first: every chunk wanted finer than L2 goes to L2 farthest first until the projection is
back under 0.9 x budget, then the same to L3, then L4, and last the farthest chunks are dropped.
Chunks nearer than `floorNear` (the editing reach: 2 chunks) are never touched, so edits in Full chunks
survive; when they alone fill the budget nothing else is dropped and the overlay shows OVER.
Hysteresis: the limit starts when the projection passes the budget and ends only after 8 policy updates
and when a conservative projection of the unconstrained wants (real committed bytes where known; for a
chunk that changes tier its tier's mean, or its committed bytes scaled by the ratio of the tiers' means if
that is more, so chunks heavier than the mean are not under-estimated) is back under 0.9 x budget; while
it holds the chunks are re-chosen to the lower target on every run (a pure function of the camera and
the sizes). A demotion that would not lower a chunk's projected bytes is skipped. The estimates settle over a few rounds as the
tier means are measured (`--stream-wait` allows 4 x as many settle rounds with a budget); a settled
world is checked against the budget (an error is logged if it is over). The overlay shows
`stream memory: used of budget (reserved) limited/OVER coarsened dropped`, and the benchmark JSON's
`stream` summary has `gpu_budget_mib`, `budget_source` (`option`, `device-local` or `system-heap`),
`device_heap_mib` (the heap the default was a fraction of), `budget_basis_mib` (what was deducted),
`gpu_used_mib_max`, `budget_limited_frames`, `coarsened_max`, `dropped_max`, so runs on different GPUs
are comparable. `--stream-check` has no budget unless `--stream-memory` is given (a budget makes the
streamed world differ from the resident one by design). Measured on the heightfield terrain (a 256^3 chunk at the default settings, counted at the size classes):
Full 1.3 - 1.5 MiB near the ground (2.1 - 2.5 MiB with the power-of-two classes of before the pool compaction
below; `gpu_stream_memory` unbudgeted holds 170 Full chunks in 226 MiB), L2 ~29 KiB (43 KiB), L3 ~1 KiB, L4 less
(`StreamBudget::defaultTierBytes`, used before four chunks of a tier are resident: 1536 KiB, 32 KiB, 2 KiB,
1 KiB), so the budget binds on the Full zone (a small `--stream-bias` or a camera low over the ground), not on
the far field. Tests: the policy on synthetic sizes (`StreamBudget*`
unit tests) and `gpu_stream_memory(_hw)` (a 10 m terrain with 390 MiB wanted held under 64 MiB, `--verify`,
validation clean). Not done: device-local hardware-RT buffers and TLAS refit (the rest of M14d).

Pool compaction (M14d, `World`, src/voxel/world.hpp "Allocation" and "Compaction"). Memory per stored voxel
and the pool's shape under churn:
- Size classes. A block of n elements (nodes with their LOD nodes, attributes, LOD records: three arenas)
  takes the smallest class >= n: exact up to 8 (1, 2, 4, 8), then four per octave, 2^k x {1, 1.25, 1.5, 1.75}
  (8, 10, 12, 14, 16, 20, 24, 28, 32, 40, ...). Padding is at most 25 % above 8 elements and about 12 % on
  average (powers of two: up to 100 %, about 46 % over the same range), which is 7-9 % over the used
  elements on the terrain's chunks, down from 48-57 %.
- Allocator. Each arena is a coalescing free-extent allocator: free extents kept by position (merged with
  their neighbours when a block is freed; an extent that reaches the high water lowers it) and by length. A
  block takes the free extent of the least length >= its class size (lowest address on ties) and the rest of
  the extent stays free; with no such extent the high water grows. A rebuilt chunk keeps its block if the
  new content fits its class; a block more than 1.5 x the size the content needs is cut down in place and its
  tail freed (a chunk that goes from Full to L2 hands almost all of its block back).
- Incremental compaction. Each commit, after integration, while an array's free elements exceed 25 % of its
  extent and a minimum (the larger of 1 MiB and 8 typical blocks), moves the highest live block that can move
  (of the 32 highest) into the lowest-addressed free extent below it that holds its class size (re-rounded to
  its used elements, so excess padding is dropped; nothing moves into a larger class); when no such extent
  exists below any of them it slides the first block that has a hole directly below down over that hole. Every
  index into the block is rebased (node `childBase` values and the chunk root's, attribute `childBase` of the
  level-1 nodes, `recordBase` of the NodeLods) and listed in `CommitResult` like a rebuilt chunk's, so the
  renderer uploads it in place: an attribute move lists only the rebased level-1 nodes, a record move the
  chunk's NodeLods. The budget counts upload bytes (moved elements plus the entries listed): at most
  `CommitOptions::compactBytes` (default 2 MiB, `--pool-compact`; 0 = off) per commit, the first step of a
  commit may take up to twice that (one block), the three arrays in turn, at most 1024 steps. With the 16 MiB
  in-place staging buffer of the renderer, compaction plus a typical edit stays in place. Chunks with a job in
  flight move like the others: results carry chunk-local indices and are placed in the chunk's current
  blocks. `CommitResult::compactUploadBytes` reports what compaction added to the ranges; the benchmark
  counts it apart from the edit's bytes and commit time (`compact_bytes`, `compact_ms`).
- Shrinking. An array whose high water is below 25 % of its capacity after compaction is resized to
  `compact()`'s capacity rule if that saves 25 % and `CommitOptions::shrinkMinBytes` (8 MiB); after any resize
  (a grow too) of that array the next shrink waits 400 commits and, when commits carry a time, 10 s. The
  bounds are O(1). `nodesGrown`/`attrsGrown`/`lodRecordsGrown` mean "resized" and the renderer uploads the
  array whole into a new buffer of the new capacity (`GpuVoxelScene::upload` sizes buffers from
  `World::*Capacity()`; nothing else needed changing).
- Stats. `StreamStats::compactMovedBytes`, `freeBytes` and per array `arenas[]` (extent, free bytes, compaction
  threshold, capacity, moved bytes); the overlay shows `pool: free ... compacted ... moved ... capacity`.
  `World::validate()` checks per arena that live blocks and free extents tile [base, hw) exactly, free
  extents are coalesced, the indexes agree and hw is within the capacity.
- Tests: `WorldPoolClassesMath`, `WorldPoolFinerClassesSaveBytesOnTerrain`, `WorldCompactChurnSettlesAndShrinks`
  (churn with compaction off leaves every array above its contract; compaction then moves blocks in all three
  arrays until each is within it; a mirror of the GPU buffers kept only from the commit ranges equals the world;
  content equals a fresh tight layout; shedding the world shrinks the arrays, not before the cooldown),
  `WorldCompactOffKeepsHighWater`, `WorldCompactThresholdChoice`, `WorldCompactMirrorStress` (several seeds and
  budgets, mirror compared after every commit, validate() along the way), and the GPU test `gpu_stream_compact`
  (compute backend only: compaction does not depend on the backend; `--stream-fly --verify`: a fly along the
  terrain with non-waiting commits, the GPU copy following by range uploads, the GPU traversal equal to the
  CPU's, validation clean; then one waiting commit with a large compaction budget, after which every array must
  be within its contract, and blocks must have moved if the pools were above the trigger).
- Measured (terrain, `--stream-wait --stream-bias 0.5`; unchanged by the allocator since a settled world has no
  churn): 1024: 9.35 MiB per million content voxels. The fly of `gpu_stream_compact` (4096, 41 frames) ends with
  75.8 MiB reserved, 18.4 MiB free and 88 MiB capacity (143.1 / 33.4 / 176 MiB with the first version: exact-class
  free lists), 8.6 MiB moved.

### 6.1 View-dependent LOD (M7)

A voxel far away covers less than a pixel, so tracing it to full depth costs steps and,
under TAA jitter, makes each pixel land on a different sub-pixel face every frame (shimmer).
The traversal therefore stops at aligned cells of size 2^e (node cells and 2×2×2 groups of
a node's children) once a cell is at most `bias` pixels across at its distance, and treats
the cell as one solid or empty block: solid when at least half of its sub-cells are (judged
the same way one level down). Its appearance is the blend of its voxels weighted by their
faces open to air (albedo, emission, normal; a plain average for buried cells), so a
distant cell looks like what was visible of it. The decision
depends only on the cell and the camera, so primary, shadow, bounce and cache rays all see
the same simplified scene. Per node a 32-byte `NodeLod` (collapsed child mask, surface child mask, group mask,
record base) is built bottom-up next to the node array, with 16-byte `LodRecord`s for the
node's cell and each solid group. Hits carry the cell's
exponent e through the visibility buffer and the light-cache key. Specification:
`src/voxel/lod.hpp`.

### 6.2 Dynamic voxel objects (M8)

Moving objects (debris, ships, placed structures) are small 64-trees of their own with a
rigid transform. Traversal tests a ray against the world tree and against the objects
whose bounds it crosses (an instance BVH rebuilt per frame), each in object space; the
nearest hit wins, and hits carry an object id through the visibility buffer. The same
instance layer is the TLAS of the hardware RT backend (M11).

As built (src/voxel/object.hpp, shaders/common/scene_traverse.glsl): up to 4096 persistent
object slots, each a shape of up to 4^7 voxels per side placed by a rigid transform (matrices
computed in double, applied in float in a fixed operation order shared by CPU and GPU). The
CPU rebuilds a binary BVH over the slots' world bounds every frame; every GPU trace (primary,
shadow, bounce, cache refresh) walks it after the world ray. Object hits are traced at full
detail (no LOD) and are not light-list sources (their emission reaches pixels through
bounces). Object texels keep the instance id and object-local voxel and face (face code 7
marks them). Object pixels are always path traced per pixel (they never use the light cache)
and reproject through the previous transform; when any object moves, the gathered history is
capped to 32 samples so moving shadows update. World cache entries include object shadows,
and change detection cuts them when objects move. `--objects N` shows a demo (O spawns a
crate, P pauses), and `--object-check` / `--verify` compare the GPU with the CPU scene ray
cast.

### 6.3 Rigid bodies and destruction (M9)

Rigid-body solver in the style of qu3e: sequential impulses with warm starting, Coulomb
friction, Baumgarte position correction, islands and sleeping. Collision is voxel-native
instead of qu3e's box shapes: a body's surface is sampled as spheres (one per surface
cell of its voxels at a power-of-two cell size chosen so a body has at most 4096 samples),
tested against the solid cells of the world tree or of the other body (in that body's
space). Contacts are speculative (found up to two cells ahead of the motion), so fast
debris does not tunnel through thin walls, and the step is split into substeps (240 Hz).
Units are voxels and seconds (gravity 9.81 m/s^2 = 3924 voxels/s^2).

Destruction: after an edit, the solid voxels around the edited box are flood-filled
(6-connected, brick-parallel, lowest first so supported pieces reach the ground quickly);
a component that neither reaches the ground level nor exceeds a size limit is cut out of
the world and becomes a body. Placed voxels with nothing under them fall the same way. A
body that has slept for a second while touching the world is written back into it
(nearest-voxel resampling of its rotated voxels) and removed. Bodies are drawn as M8
objects (one persistent slot per body).

### 6.4 Water (M10)

Water is a heightfield layer outside the tree: a virtual-pipe shallow-water simulation
(flux per edge, mass-conserving, closed walls) at a coarser cell size than voxels (1 cm cells by
default), quantized to voxel columns for display, so it looks voxel-built (src/water/water_sim.hpp,
src/voxel/water_surface.hpp). M10 runs the simulation on the CPU (a 256 x 256 grid is a few ms per
frame) and uploads the quantized columns each frame; a GPU port is deferred tuning. Every scene
trace (CPU reference and GPU) intersects the columns after the world and the objects; only
air-to-water faces are hit and shadow rays ignore water. Water hits are world hits with the water
material: the path tracer treats them as a delta dielectric (Fresnel choice between a mirror
reflection and a refraction, no light sampling, never the light cache), and the part of any path
segment below the surface is absorbed (Beer's law, per-voxel coefficients). Floating bodies press
on the columns under them (a load added to the pressure head), so a moving hull pushes water aside
and leaves a wake through the simulation itself; each submerged collision cell of a body gets
Archimedes' buoyancy and drag, and bodies have their own density (crates float, stone sinks).

Out of scope for M10 and listed under deferred tuning: the analytic open-ocean swell with a finer
simulated tile following the action, voxel spray particles from fast surface motion, the GPU
simulation, breaking waves and water inside caves (these need a 3D simulation).

### 6.5 Content (M13)

Content comes from glTF 2.0 files, the format Procibattle (balrogbob/Procibattle, the user's
procedural asset generator: hundreds of deterministic models in kits) exports: metres, +Y up,
models facing +Z, one mesh per part node with pivots, an atlas texture, an emissive primitive,
rigid animation clips. TruVoxel reads them itself (src/content: a JSON reader, inflate and a PNG
decoder, a glTF reader; no third-party code) and voxelizes them at 2.5 mm (400 voxels per
metre). MagicaVoxel `.vox` files (versions 150 and 200 with the scene graph, as Procibattle and
MagicaVoxel write them) import at an integer scale. Python is only needed to generate assets
(tools/procibattle_assets.py), never to build or run the engine.

Voxelizer (src/content/voxelize.hpp). A C++ port of Procibattle's surface sampler (every
triangle sampled under half a voxel apart, a hair inside the surface; a voxel's colour comes
from the outermost surface facing its open sides; see-through cutout texels leave no voxel),
with stored normals from the triangles (smooth shading of slanted faces), and a winding-number
fill of closed components instead of Procibattle's line-gap fill: the fill of a voxel needs only
the triangles crossing the axis lines through it, so any window can be voxelized on its own and
gives exactly the voxels of the whole model. Interiors keep only a shell a few voxels deep
(memory: a 10 m building's surface alone is ~10^8 voxels at 2.5 mm). Colours are quantized
per glTF material to a median-cut palette (at most 224 entries per material) at load, interned
into the 4096-entry material table shared with the built-in materials.

Scenes. Static models are a ChunkSource (ModelSceneSource: ground plus placed models), so the
M12 streaming machinery generates them chunk by chunk on the World workers, with coarse tiers
far away; nothing holds a whole city at full resolution. Animated models become one moving
voxel object per part (M8), posed every frame from their clips. Materials store roughness,
metallic, transmission and ior; their shading (GGX, glass) is M13b, because it changes the
bit-exact estimator shared with the CPU reference, the light cache rule and the denoiser's
demodulation.

Specular materials (M13b; the full rules are in render/pt_common.hpp "Specular materials").
Three kinds: diffuse (metallic 0, roughness >= 0.7, no transmission; the imported assets'
metallic 0 / roughness 0.85 stay diffuse, keeping the light cache: the M4-M13 estimator bit for
bit, so every existing scene is unchanged), specular (GGX metallic-roughness, single
scattering: height-correlated Smith G2, Schlick Fresnel with F0 = mix(0.04, albedo, metallic),
a diffuse lobe weighted by (1 - metallic)(1 - F); one-sample MIS between visible-normal GGX
sampling and cosine sampling; sun and emissive NEE with the BSDF), and glass (transmission >=
0.5; a delta dielectric with exact Fresnel and total internal reflection, refracting into the
voxel run and out of it: the inside is walked voxel by voxel through the tree, so a pane or a
block of any shape refracts twice; tinted by its albedo on entry; events capped at 8 per path,
not counted as bounces). Glass is a world-voxel feature: on objects and in collapsed LOD cells it
shades as an opaque surface. Sun shadow rays cross world glass straight (no refraction), tinted, so
rooms behind windows get sun (lamps behind glass are reached by refracted bounces only); a pure delta chain from the camera (water, glass) sees the sun disk
on escape, so the sun shows in reflections and through windows without double counting. Glossy
and glass surfaces never use the light cache (view dependent). The denoiser classifies pixels
(diffuse, water, glossy, sharp): glossy is filtered within its class, water and sharp pass
through; reprojection keeps taps of the same class, with short histories for the view-dependent
classes. The specular lobe has multiple-scattering energy compensation (Turquin 2019: scaled by
1 + F0 (1 - E) / E from a shared 32 x 32 table of the lobe's directional albedo E), so a rough
white metal is as bright as a smooth one in a white furnace instead of losing up to ~70% (on
faceted voxel spheres the geometric-normal test still drops a few percent of a rough lobe). A march
blocked by an opaque voxel hits it from inside the glass, and emissive NEE never walks glass (a glass
hit occludes it, the bounce reaches the lamp), so a lamp behind clear glass is not counted twice.
`FrameUniforms::hasSpecular` is 0 when no material is specular or glass: the path tracer, the
light-cache gate and the denoiser's classes then skip every material load of the kind tests, so
diffuse-only scenes cost what they did before M13b.
Limits: no rough glass, no absorption with distance in
glass, glass shadows are not caustics.

Known costs (measured at M13, one thread, Release). The car voxelizes in 3.6 s at 200 voxels/m
and 18 s at 400 (shell); streaming spreads that over the World workers chunk by chunk. A
window's cost grows with the area of the triangles crossing it, and the sampler's fold rule
puts many samples on a large triangle's long edge (a 100 m quad's diagonal through a 256^3
window at 400 voxels/m is ~10^8 samples, ~17 s): fine for Procibattle-scale models, a limit
for huge flat triangles (ground planes); a later revision of the fold rule would fix it at
the cost of Procibattle parity. Animated parts are voxelized whole at load (the excavator:
~2 s at 100 voxels/m, ~45 s and ~70 M voxels at 400), so `--model-objects` is best run at a
lower `--model-vpm` on 4 GB cards.

Density settings (M13c). Full density (2.5 mm everywhere) is the default and the target;
two settings trade it for speed and memory on smaller cards, both blockier, neither changing
the size of anything. `--model-objects-scale K` (1, 2, 4, 8) voxelizes animated parts at
1/K density and draws them with an object scale of K (RigidTransform::scale: each shape
voxel is K world voxels across): K^3 fewer part voxels to build, upload and trace.
`--detail N` (0..4) is a world detail floor using the M7 LOD as the wedge: the descent stops
at LOD cells of 2^N voxels at any distance, so nothing finer is drawn (LodView::minCell, the
same rule on the CPU and the GPU and in the path-tracing reference, so verify and reference
checks stay exact); streaming may keep chunks at the coarse tier whose cells the floor draws
anyway (N >= 3: L2), cutting resident memory, except within StreamSettings::floorNear of the
camera, where chunks stay Full so edits still apply; it also sets the parts' scale to
min(2^N, 8) unless `--model-objects-scale` is given. The LOD's majority rule (a cell is solid
if at least half its children are) thins sparse content as the floor grows, so the range
stops at 16-voxel (4 cm) cells: above that, terrain cells mostly vanish. Emissive voxels stay
NEE light sources under the floor: a shadow ray that hits the coarse cell containing the light
voxel counts as reaching it (weight 1), and a bounce that hits such a collapsed emissive cell
gets weight 0 while there is a light list, so the energy is counted once; this is an
approximation of the full-detail lighting (the cell stands in for its light voxels), the same
on the CPU and the GPU. A light voxel the majority rule drops (a one-voxel lamp in a mostly
empty cell) is dropped with its light.
(Generating a coarse chunk still voxelizes it at full density; a coarse generator is
future work.)

Streaming cost (M13d, measured on the 5-model scene at 400 voxels/m, 3 workers): the workers
were busy the whole settle; 57% of the jobs were chunks inside a model's box but outside its
surface, generated empty; border faces (thin slabs of the neighbours, generated by the source)
cost as much as the chunks themselves because the voxelizer sampled whole 64-voxel blocks for
a slab a few voxels thick; voxelizing was ~850 ns per voxel against ~55 ns to insert it. M13d
removes that waste without changing any committed voxel. Generating coarse tiers directly (a
source producing the truncated chunk and its LOD records without enumerating voxels) would
cut the rest, but the LOD records come from voxel-exact sums, so for models it needs a
redefinition shared with the resident reference.

Coarse generation (M13e). Coarse tiers only stand where their cells are about a pixel or
less (the streaming policy and bias), so they are generated as an approximation instead of
from every voxel: for tier L2/L3/L4 (keepLevel k) the source produces the chunk at 4^f-voxel
resolution with f = k - 1 (L2: 4-voxel, L3: 16-voxel, L4: 64-voxel cells), the World builds
the LOD of that coarse tree, renames its levels (coarse level j is chunk level j + f) and
truncates it at k, so the kept nodes and their groups come from the coarse voxels' majority
votes. Models: each placed model keeps one extra Voxelizer per f over its soup scaled by
1/4^f (built on first use, shared by the workers) with the shell depth divided by 4^f
(only the surface voxels at that size); a coarse voxel holds whatever the voxelizer gives at
that density (surfaces never thin out to nothing, unlike the full collapse, so models are a
little fatter and some chunks the exact path keeps are empty here); the scaled soup copy and
voxelizer per f stay for the source's lifetime (up to 3x the soup's memory per model: f =
1..3). Flat ground: a coarse voxel is the exact LOD collapse of its cube (2f recursive 2x2x2
majorities, at least 4 of 8, evaluated in closed form for a box). Not "at least half the cube
is solid": the collapse is a half-up majority at every level, so a 4-voxel slab survives it
at every tier (its group cell is 2 * 4^f thick) while a one-shot half-cube rule drops it
(measured: 5 models at 400 voxels/m, the plain rule dropped 1128 of the 3231 ground and model
L4 chunks and the image differed by mean 7.2 / 8.9 % of pixels above 32; exact ground alone
brought it to 1.7 / 1.3 %, and an exact collapse of the models too to 1.2 / 0.1 %, so the
ground was the cause and the models' thickening is a minor part). Borders: a coarse chunk takes the face of an unedited sourced neighbour from
generateCoarse and, once the neighbour is edited, a 4-voxel-deep majority from its tree; so an
edit that unsources a chunk, or touches within 4 voxels of a face, marks the neighbours for
rebuild. The f a chunk was built with is kept (toggling `setCoarseGeneration` applies to later
builds only; validate() uses the stored f). Sums are rescaled to full-resolution units so coarse and full chunks blend in the
levels above. It is on by default (full density is still generated wherever a chunk is Full,
i.e. near the camera); `--stream-exact` turns it off, and the stream and verify checks run
exact. A tolerance check compares the coarse-generated image with the exact one.

Terrain (M14d, `generateTerrainCoarse` in world/generators.cpp, `TerrainSource::generateCoarse`). The
heightfield terrain computes its coarse tiers from the column heights, without a voxel: a column stores
one y range [low, top], and the exact LOD collapse (recursive half-up majority over 2x2x2) of a block of
columns at each halving is again a short list of y runs: at halving l, the parent block (2 x 2 child
blocks) is solid at y cell j iff the overlaps of the four children's runs with [2j, 2j + 2) sum to at
least 4, which only changes at the cells holding a run's first or last cell, so it is evaluated there and
once between. 2f halvings give the coarse voxels' occupancy, equal to the exact path's collapse
voxel for voxel (unit test: random heightfields, shells 0..6, watertight or not, unaligned regions, f =
1..3, against a brute-force majority of the exact chunk). One chunk column (256 x 256 columns, every y) is
computed at once and cached (256 MiB LRU of ~1 KiB / 4 KiB / 64 KiB per column at f = 3 / 2 / 1), so the
y-chunks of a column, the tiers' border layers and the neighbours share one build; a chunk then slices
the runs. Appearance: the records blend a cell's voxels by their empty faces, and a 3-voxel shell
exposes top and bottom, so a coarse voxel of a single material (grass) was 5.3 mean levels off the exact
image. The column product counts the exposed faces of every column by depth class (surface voxel, depth
1-2, deeper; top, bottom and sides from the neighbours' ranges) per final block, and gives the block's
coarse voxels the three materials in those proportions by a 2 x 2 ordered dither (each LOD group blends
back to the mix); the normal is the mean of the block's column normals. `--coarse-check` on the terrain
(`gpu_terrain_coarse_check`, `_hw`, `_far`): mean diff 1.44 (limit 3.0), 0.6 % of the pixels over 32
(limit 3 %) at 2.56 m; 0.07-0.12 on the L3 views. Cost: every column of the world is evaluated once per tier
(a column's heights are 6 octaves of noise, ~55 % of the time), so the settle is O(columns), not O(chunks):
`--scene terrain --stream --scene-size 32768 --stream-wait` (82 m, default camera, 4 cores, lavapipe
host) settles in 108 s (437 s before, 3 cores; 169 s with the per-chunk builds before the column cache;
45555 chunks asked of the source, 5605 L4 chunks kept, 4.98 x 10^9 content voxels, 2.9 MiB of GPU scene);
`--scene-size 65536` (the 160 m world of §1, now allowed for the terrain) settles in 476 s (184470 chunks
asked, 16779 L4 chunks, 2.1 x 10^10 content voxels, 11.2 MiB of GPU scene of which the chunks 0.4 MiB,
about 1.1 GB of RSS). The cost is ~12.6 ms of CPU per chunk column (half of it the 65536 heights), so a
view that needs the whole world at L4 pays for every column of it; making the heights cheaper (they are
evaluated exactly: the clamp in the noise has no smooth second-derivative bound for interpolating them)
is the open item. Memory: the first version's cache entries kept the capacity of the 65536-column level
vectors (3.5 GB peak at 16384, an OOM at 65536); entries are exact-size now (0.34 GB at 16384), and
`CommitOptions::waitBatch` bounds the jobs queued by a wait commit (the app's settle submits 16384 at a time).

---

## 7. Milestones

Each milestone ends with something runnable and a measurable acceptance check.

| # | Milestone | Acceptance |
|---|---|---|
| M0 | Repo scaffold: CMake, GLFW, volk, shader build, validation layers, CI building on Linux + Windows | Window clears to a colour; zero validation errors |
| M1 | GPU foundation: memory allocator, buffers, bindless descriptors, render graph v1, timestamps, hot reload | Fullscreen compute pass writing to swapchain, timings overlay |
| M2 | CPU 64-tree: build from dense array/generator, edit API, unit tests (insert/remove/query/ray) | Tests pass; CPU ray cast matches brute force on random scenes |
| M3 | Compute traversal: upload tree, primary rays → visibility buffer, debug views (normals, depth, step count) | Procedural terrain renders in a 163.84 m (root level 8) tree — full-resolution content is a patch (5–10 m) until streaming (M12), since a populated 160 m × 160 m surface alone is ~10¹⁰ voxels; GPU traversal matches the CPU ray cast (`--verify`); ≥ 4 M unique visible voxels counted at 2160p (1440p has only 3.7 M pixels, so one primary ray per pixel cannot show 4 M distinct voxels there); ≥ 60 fps at 1440p primary-only |
| M4 | Path tracer v1: sun/sky, diffuse + emissive materials, NEE, 2 bounces, accumulation when camera is still | Converged image matches a CPU reference render within tolerance |
| M5 | Denoiser + TAA: temporal reprojection keyed by voxel id (history kept wherever a pixel still sees the same voxel face, rejected on disocclusion), SVGF à-trous, TAA | Small camera moves keep accumulated samples on surfaces still in view; moving camera at 1 spp stable; target 60 fps at 1440p |
| M6 | World-space light cache on voxel faces (§4.2): hashed per-face irradiance, read at primary hits and to end bounce paths, per-frame refresh budget, change detection | Revisited areas show converged light immediately; cached image converges to the M4 reference; a moving occluder's shadow updates within a few frames; equal-time noise lower than plain 2-bounce |
| M7 | View-dependent voxel LOD (§6.1): per-node collapsed masks (majority, half up), traversal stops at cells smaller than `bias` pixels, cells keyed in the visibility buffer and light cache | LOD off is bit-identical to M6; GPU matches the CPU LOD ray cast (`--verify`); fewer traversal steps and less far-field flicker than LOD off with a small tile difference (`--lod-check`); still-camera TAA flicker guard (`--stability-check`) |
| M8 | Dynamic world (§6, §6.2): chunked edits with partial uploads and incremental LOD, dynamic voxel objects (instances) in the traversal | 1 k-voxel edit visible next frame with only touched chunks rebuilt; GPU matches the CPU ray cast with edits and moving instances (`--verify`) |
| M9 | Rigid bodies and destruction (§6.3) | Detached islands fall and come to rest; stacks of debris are stable; bodies at rest bake back into the world |
| M10 | Water (§6.4) | Mass conserved by the simulation; a moving hull leaves a wake; floating bodies settle at their buoyant depth |
| M11 | Hardware RT backend: chunk BLAS of L2 AABBs, TLAS with instances, intersection shader | Pixel-identical to compute backend; speed compared in benchmark |
| M12 | Sectors and streaming | 1 B-voxel world streamed |
| M13 | Content (§6.5): glTF/GLB import (own JSON and PNG readers), windowed mesh voxelizer, `.vox` import, 4096-entry material table storing roughness/metal/transmission, articulated models as moving objects | Procibattle test assets voxelized at 2.5 mm, streamed as a `models` scene and animated as objects, in the benchmark suite |
| M13c | Voxelizer speed and density settings (§6.5): exact (bit-identical) voxelizer speed-ups and a multithreaded whole-model path; object scale (parts voxelized at 1/2, 1/4 or 1/8 density keep their size, `--model-objects-scale`); a world detail floor (`--detail N`: nothing finer than 2^N voxels is drawn, coarser streaming tiers allowed), full density stays the default | Car at 400 voxels/m voxelized several times faster with identical voxels; `--detail` and object scale pass the GPU/CPU verify and stream checks; lower-end settings cut part build time and GPU memory |
| M13d | Streaming speed, exact (§6.5 "Streaming cost"): skip border faces of empty chunks, a per-model emptiness test (`Voxelizer::mayHaveVoxels`) in the model source's content queries and generation, window-clipped sampling for border slabs, bulk tree writes, the calling thread working during a wait settle | The 5-model 400 voxels/m scene settles at least 2x faster with the identical committed world (stream checks, counts) |
| M13e | Coarse chunk generation (§6.5 "Coarse generation"): ChunkSource::generateCoarse for coarse tiers (models voxelized at 1/4^f density, flat ground exact by majority), World builds LOD from the coarse tree with level and sum remapping; on by default for streaming, off for exactness checks; a tolerance check against the exact path | The 5-model 400 voxels/m scene settles several times faster again; the coarse-generated image stays within the tolerance check of the exact one (`--coarse-check`). Done: settle 74 s → 0.32 s; image diff mean 1.5 / 1.2 % pixels over 32 (limits 3.0 / 3 %) |
| M13b | Specular materials: GGX roughness/metal and glass (a dielectric event like water's) in the estimator, the CPU reference, the light cache and the denoiser | Furnace and reference checks with rough and smooth metals and glass. Done: `--scene materials`, GPU matches the CPU reference on both backends (default and through-glass views); furnace: smooth metal, glass and pane 1.00, rough metals 0.92 / 0.87 on voxel spheres (1.00 on flat blocks; the gap is the below-face bounce stop on stair-stepped faces) with multiple-scattering compensation |
| M14 | Optimisation pass: beam pre-pass, ReSTIR DI, wave-level traversal tuning, memory compaction (split into M14a-d below; tuning decisions come from benchmark runs on the reference GPUs, which the cloud CI cannot do) | Meets all §1 targets on reference GPUs |
| M14a | Benchmark suite (§8): `--benchmark NAME|all` runs fixed scenes along fixed camera paths with the full frame (path tracing at 1 spp, 2 bounces, denoiser, light cache) at a given render size, after the streaming settle; records per-frame CPU and GPU time per pass, unique voxels, steps per ray and memory; edit latency of a 10 k-voxel edit; writes a JSON result and a summary against the §1 targets; `tools/bench_compare.py` compares two results; a tiny CI run proves it works | Runs on lavapipe in CI; on the reference GPUs it produces the numbers M14b-d are judged by. Done: `--benchmark all` (terrain_large, models_400, unique_4m, materials, water, objects, edit), JSON `truvoxel-bench-1`, `tools/bench_compare.py`, CTests `gpu_benchmark_smoke` / `gpu_benchmark_compare*`; see §8 "Benchmark suite (M14a)" for the scenarios, the edit-latency definition and the 1440p / 4 M-voxel note |
| M14b | Primary and traversal speed: beam pre-pass (one coarse ray per 8 x 8 tile gives a conservative start distance), traversal tuning options (workgroup shape, subgroup use, stack/descent variants) selectable for benchmarking | Primary hits unchanged (`--verify`, `--backend-check`); fewer steps per ray on the benchmark scenes; faster on the reference GPUs |
| M14c | ReSTIR DI for emissive voxels (§4.4): reservoir resampling of the light list with temporal and spatial reuse, opt-in until benchmarked; the reference checks run with it off and an unbiased configuration converges to the reference | Lower variance per frame on many-light scenes at equal cost Done: `--restir off|ris|temporal|full`, reservoirs in `shaders/restir.comp` (4 stages), CPU reference implements `ris` (separate RNG stream); `--scene lamps` (1024 emitters). Tests: `path_restir_ris_matches_off`, `gpu_restir_ris_*` (reference z-test, both backends), `gpu_restir_variance` (median over four render sizes of the single-sample RMSE ratio to off: ris <= 0.85, temporal/full <= 0.70), `gpu_restir_smoke_full*`. Opt-in pending benchmarks on the reference GPUs. |
| M14d | Memory and streaming budget: a GPU memory budget in the stream policy (coarsen the farthest chunks; the 4 GB GTX 1650 floor), node/attr pool compaction, device-local hardware-RT buffers and TLAS refit | The benchmark world fits the budget on a 4 GB card; fewer MiB per stored voxel; no image change. Done: terrain coarse generation (§6.5), the stream memory budget (§6 "GPU memory budget") and node/attr pool compaction (finer size classes, incremental in-place compaction, shrinking; §6 "Pool compaction"); device-local hardware-RT buffers and TLAS refit remain |

Deferred tuning (after M9, folded into M14 unless needed earlier):
- Moving objects (M8 part 2): per-slot world bounds on the GPU (cull like the CPU; exact
  step parity); LOD for objects far away; a localised history cap instead of capping every
  pixel to 32 samples while anything moves; light-cache entries for object faces (keyed by
  instance, invalidated on motion); stored normals for the demo rock; demo placement that
  avoids scene geometry.
- Rigid bodies (M9): step cost (12-19 ms on the check scene; a parallel or cached world
  query, fewer samples for large bodies), rotate stored normals when baking, bake snapping that
  closes gaps to the contact surface.
- Hardware RT (M11): a per-frame BLAS rebuild budget with the compute walk as fallback for
  chunks not yet rebuilt; skip fine boxes under cells that
  are always coarse LOD leaves (they are walked and miss); choosing `auto` as the default once
  the benchmark shows the hw backend faster on real GPUs (done for NVIDIA RTX; Arc pending a
  benchmark on the A770M). Done in M14d: device-local prims with per-chunk ranges, transient
  AABB inputs, BLAS compaction, TLAS update/refit, the TLAS build moved into gpu/accel.cpp (§3.1).
  Open from M14d: compaction and shrinking of the prims buffer (it only grows; freed ranges are
  reused), compaction savings measured on a real GPU (lavapipe reports none), a per-frame cap on
  BLAS builds (needs the compute walk fallback for chunks not yet built, which the hardware backend
  does not have; until then a burst is built in one frame, its scratch split into <= 8 MiB calls).
- Streaming (M12): coarse-first refinement (an L4 pass over
  the view before finer tiers, so the horizon fills in seconds); incremental top-region
  updates instead of a whole rebuild when the resident set changes; sectors and a disk cache.
  Done in M14d: the GPU memory budget in the stream policy (§6) and coarse tiers of heightfield
  terrain computed from column heights without generating voxels (§6.5), and the pool compaction
  (§6). Open from M14d: a cheaper height evaluation for coarse tiers (the column heights are the cost).
- Water: GPU simulation, analytic ocean swell with a simulated tile following the camera,
  voxel spray particles, a max-height mip over the water cells to skip empty sky, history
  reuse for moving water reflections. Visibility at diorama scale: 10 cm of water (40 voxels)
  is nearly clear with physical absorption, so a style scale on the absorption (or a tint) is
  wanted for small scenes. Hollow hulls: collision cells count as solid, so buoyancy of a
  boat shape over-counts its displacement. Under-water camera: the primary segment is not
  absorbed. Seabed sun light skips the entry Fresnel and refraction (no caustics).

M0–M3 is the critical path that proves the 4 M-voxel target; everything after builds on
the same structure.

---

## 8. Measurement

- **Visible voxel count**: primary pass writes each hit voxel's id into a GPU hash set;
  an atomic counter gives the exact number of unique voxels on screen per frame. This is
  the number the 4 M target is checked against.
- Per-pass GPU timestamps, average traversal step count per ray, memory per pool.
- Fixed camera-path benchmark scenes with saved results, so regressions are caught.

**Benchmark suite (M14a).** `truvoxel --benchmark NAME|all [--bench-out PATH.json] [--bench-frames N]
[--bench-warmup N] [--render-size WxH] [--backend compute|hw|auto]` runs fixed, deterministic scenes along fixed camera
paths (keyframes, Catmull-Rom, one camera per frame) with the full frame: path view, 1 spp, 2 bounces (`--bounces`),
denoiser, TAA and light cache on, LOD on, vsync off, validation off (unless `--validation`), exact counting on. A streamed
scene is settled at the path's first camera before frame 0 (`--stream-wait`), then `--bench-warmup` frames (default 16)
stand still, then `--bench-frames` (default 300) are measured, then a few frames drain (the GPU timestamps and stats of a
frame resolve two frames later). The scenarios, in the order `all` runs them: `terrain_large` (streamed terrain of 32768
voxels = 81.9 m with `--bench-terrain-size 32768`; the default is 16384 = 41 m; since M14d `--scene-size` and
`--bench-terrain-size` take up to 65536 = the 160 m world of §1, terrain only; a low flight over 41 m of it, so the streaming
that follows the camera is measured too), `models_400` (the five Procibattle models at 400 voxels/m, streamed, the M13d/M13e timing scene),
`unique_4m` (terrain at 2.5 mm seen from 1-2 m above the ground; default render size 3840x2160: with LOD on every hit
cell is about a pixel wide, so the unique count is bounded by the hit pixels, and 4 M needs a render of more than 4 M pixels,
1440p has 3.69 M; the target is evaluated for renders of >= 4 M pixels and reads "n/a" below), `materials` (the specular
row, orbit), `water` (flooded terrain with a moving hull), `objects` (24 moving voxel objects) and `edit`. Per frame it
records the wall frame time, the CPU time, the GPU time (raw `GpuProfiler` timestamps per pass and their top-level sum),
unique voxels, hit pixels, average steps per ray and maximum steps (`FrameStats`), the GPU scene and allocator bytes and the
streaming counters. The JSON (`truvoxel-bench-1`, documented in `src/app/benchmark.hpp`) has the device, the build type
and `git describe`, per scenario the per-frame arrays and a summary (mean, median, p95, p99 of the frame time, fps from the
median, per-pass medians) and the targets with `PASS`/`FAIL`/`n/a`. The targets are those of §1: >= 60 fps at 720p, >= 30
fps at 1080p, >= 60 fps (goal) at 1440p (median frame time; "n/a" at other render sizes), >= 4 M unique voxels in
`unique_4m`, edit latency <= 1 frame. A failing target does not change the exit code (it is a measurement); a failed
run (validation errors, a non-finite pixel in the last frame, an edit that never shows) exits 1. The `edit` scenario applies
four sphere carves of >= 10000 solid voxels on a resident terrain (World's edit API, in the input stage of frame f,
before its commit) and reports `latency_frames` = m - f, where m is the first frame whose commit left the world clean
(`World::dirty()` false, so the frame's GPU scene update holds the edit and the frame renders it: 0 = the next frame, target
<= 1), and `latency_ms` from the edit call to the completion of frame m on the GPU; three trials use the normal non-blocking
commit (chunk rebuilds on the workers), the last a blocking commit. `tools/bench_compare.py BASE.json NEW.json
[--fail-above P]` prints the per-scenario, per-pass deltas in percent and exits 1 on a regression above P percent.
`--bench-small` shrinks the scenes and the render size for smoke runs (the `gpu_benchmark_smoke` CTest runs every scenario
that way for 4 frames); its numbers are not measurements. On the reference GPUs: build Release, run
`truvoxel --benchmark all --bench-out bench-<gpu>-<commit>.json --render-size 1280x720` (then 1920x1080 and 2560x1440, and
`--backend compute` / `--backend hw` for the A770M and the RTX 3060) and compare runs with `bench_compare.py`; every
M14b-d change is judged by those files.

---

## 9. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Incoherent bounce rays are slow in compute DDA | Light cache (§4.2) ends paths at converged faces; HW RT backend for coarse levels; ray sorting by direction octant |
| Pixel-scale voxels alias and shimmer | Prefiltered coarse-level materials + TAA; LOD stop level chosen from ray cone footprint |
| BLAS rebuild cost on heavy edits | Per-sector BLAS, per-frame rebuild budget, compute backend as fallback for not-yet-rebuilt sectors |
| VRAM limits at high voxel counts | Surface-only storage, coarse-only distant sectors, streaming |
| "From scratch" scope creep | Strict dependency list in §1; tooling (UI, importers) kept minimal until M13 |

---

## 10. Open decisions

Decided:
- **Target hardware: both.** The compute traversal is the required baseline and must meet
  every §1 target on its own; hardware RT is an optional, faster backend chosen at runtime
  when `VK_KHR_ray_tracing_pipeline`/`VK_KHR_ray_query` are present. Build order stays
  compute first (M3–M10), hardware RT after (M11), and both must render identical images.
- **Dynamic content: yes, early.** Edits, moving voxel objects, rigid bodies and water come
  before hardware RT (M8–M10). Chunks are L4 nodes (0.64 m) nested in L7 sectors (40.96 m).

Still open (defaults above apply until confirmed):
1. **Shader language**: GLSL (default) or Slang.
2. **Content**: procedural worlds, imported volumes, or voxelized meshes first? (Default: procedural.)
3. **Platforms**: Linux + Windows (default); macOS via MoltenVK is out of scope for ray tracing.
