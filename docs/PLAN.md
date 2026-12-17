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
- 1440p, ≥ 60 fps primary visibility + 1 spp, 2-bounce path tracing on an RTX 3070 / RX 6800 class GPU.
- ≥ 4 M *unique* voxels hit by primary rays in the benchmark scene (measured, not estimated — see §8).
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

### 2.3 Sectors

The tree is split into **sectors** at L5 (2.56 m cubes). A sector is the unit of
streaming, editing, BLAS ownership and LOD. A top-level hashed grid maps sector
coordinates → sector root node. World coordinates are `int32` voxel units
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
   sector's BLAS. The intersection shader runs the same DDA, but only over the 16³ interior.
   TLAS = one instance per resident sector. HW handles the coarse levels; we handle the fine ones.

Both backends share the GLSL traversal code (`voxel_traverse.glsl`) so results are
bit-identical, and the benchmark can compare them. Choosing which backend to use is a
runtime capability check.

### 3.2 Frame graph (per frame)

1. **Upload**: apply edit/stream deltas from staging ring buffer; update node masks upward; mark dirty sectors.
2. **AS maintenance (HW path)**: rebuild BLAS of dirty sectors (budgeted N per frame), refit TLAS.
3. **Primary visibility**: one ray per pixel → visibility buffer
   (`voxel id`, `hit t`, `face/normal`, `material`, motion vector). Ray start can be
   accelerated with a low-res "beam" pre-pass (trace 1 ray per 8×8 tile at coarse level to get a safe start distance).
4. **Path tracing**: from the visibility buffer, 1 spp, N bounces (default 2),
   next-event estimation against an emissive-voxel light list + sun/sky,
   all shadow and bounce rays through the same traversal.
5. **Radiance cache** (§4.2): query on bounce ≥ 2 to terminate paths early.
6. **Denoise**: temporal reprojection + variance-guided à-trous (SVGF-style), written by us.
7. **TAA / upscale, tonemap, UI, present.**

A small render-graph layer handles barriers (synchronization2), transient image aliasing,
and timestamps for every pass.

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

### 4.2 World-space radiance cache keyed by the tree
Each non-empty L2 node (4 cm) owns a small radiance record (e.g. 6 face-directional
irradiance values, or L1 SH), allocated sparsely alongside the node. Paths that reach
bounce 2+ read the cache instead of continuing; each frame a budget of cache records is
refreshed by tracing a few rays from them. This gives multi-bounce GI at a 1–2-bounce cost.

### 4.3 Conservative mip occupancy for cone and soft queries
Each node mask is a perfect "is anything here" mip. Used for:
- ambient-occlusion / soft-shadow cone tracing at coarse levels,
- choosing how far to march before descending (empty-space skipping),
- LOD: distant rays can stop at L2/L3 and use a pre-averaged material ("prefiltered voxel"),
  which also cuts aliasing.

### 4.4 Emissive voxels as a light structure
Emissive voxels are collected per sector into a light list with a power-weighted alias
table, enabling next-event estimation from millions of small emitters. Later: ReSTIR DI
for many-light sampling using the same list.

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
- **Edits** (place/remove sphere, box, brush): applied on a job thread → touched leaf bricks
  rebuilt → masks updated to the sector root → delta packed into a staging ring → uploaded
  in step 1 of the frame graph. Allocation is per-sector free lists, so a sector can be
  compacted independently.
- **Streaming**: sectors load/unload by distance and frustum; distant sectors keep only
  levels ≥ L3 (coarse LOD with prefiltered materials), dropping leaf and attribute data.
- **Disk format**: per-sector compressed blobs (node arrays + attributes, LZ4/zstd optional later).

---

## 7. Milestones

Each milestone ends with something runnable and a measurable acceptance check.

| # | Milestone | Acceptance |
|---|---|---|
| M0 | Repo scaffold: CMake, GLFW, volk, shader build, validation layers, CI building on Linux + Windows | Window clears to a colour; zero validation errors |
| M1 | GPU foundation: memory allocator, buffers, bindless descriptors, render graph v1, timestamps, hot reload | Fullscreen compute pass writing to swapchain, timings overlay |
| M2 | CPU 64-tree: build from dense array/generator, edit API, unit tests (insert/remove/query/ray) | Tests pass; CPU ray cast matches brute force on random scenes |
| M3 | Compute traversal: upload tree, primary rays → visibility buffer, debug views (normals, depth, step count) | Procedural terrain renders in a 163.84 m (root level 8) tree — full-resolution content is a patch (5–10 m) until streaming/LOD (M8), since a populated 160 m × 160 m surface alone is ~10¹⁰ voxels; GPU traversal matches the CPU ray cast (`--verify`); ≥ 4 M unique visible voxels counted at 2160p (1440p has only 3.7 M pixels, so one primary ray per pixel cannot show 4 M distinct voxels there); ≥ 60 fps at 1440p primary-only |
| M4 | Path tracer v1: sun/sky, diffuse + emissive materials, NEE, 2 bounces, accumulation when camera is still | Converged image matches a CPU reference render within tolerance |
| M5 | Denoiser + TAA: temporal reprojection, SVGF à-trous, TAA | Moving camera at 1 spp stable; target 60 fps at 1440p |
| M6 | Radiance cache (§4.2) | Equal-time comparison shows lower noise vs. plain 2-bounce |
| M7 | Hardware RT backend: sector BLAS of L2 AABBs, TLAS, intersection shader | Pixel-identical to compute backend; speed compared in benchmark |
| M8 | Sectors, streaming, LOD, edit pipeline | 1 B-voxel world streamed; 10 k-voxel edits visible next frame |
| M9 | Content: `.vox`/raw volume import, mesh voxelizer, materials (roughness/metal, emissive) | Voxelized test asset scenes in benchmark suite |
| M10 | Optimisation pass: beam pre-pass, ReSTIR DI, wave-level traversal tuning, memory compaction | Meets all §1 targets on reference GPUs |

M0–M3 is the critical path that proves the 4 M-voxel target; everything after builds on
the same structure.

---

## 8. Measurement

- **Visible voxel count**: primary pass writes each hit voxel's id into a GPU hash set;
  an atomic counter gives the exact number of unique voxels on screen per frame. This is
  the number the 4 M target is checked against.
- Per-pass GPU timestamps, average traversal step count per ray, memory per pool.
- Fixed camera-path benchmark scenes with saved results, so regressions are caught.

---

## 9. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Incoherent bounce rays are slow in compute DDA | Radiance cache limits depth; HW RT backend for coarse levels; ray sorting by direction octant |
| Pixel-scale voxels alias and shimmer | Prefiltered coarse-level materials + TAA; LOD stop level chosen from ray cone footprint |
| BLAS rebuild cost on heavy edits | Per-sector BLAS, per-frame rebuild budget, compute backend as fallback for not-yet-rebuilt sectors |
| VRAM limits at high voxel counts | Surface-only storage, coarse-only distant sectors, streaming |
| "From scratch" scope creep | Strict dependency list in §1; tooling (UI, importers) kept minimal until M9 |

---

## 10. Open decisions

Decided:
- **Target hardware: both.** The compute traversal is the required baseline and must meet
  every §1 target on its own; hardware RT is an optional, faster backend chosen at runtime
  when `VK_KHR_ray_tracing_pipeline`/`VK_KHR_ray_query` are present. Build order stays
  compute first (M3–M6), hardware RT second (M7), and both must render identical images.

Still open (defaults above apply until confirmed):
1. **Shader language**: GLSL (default) or Slang.
2. **Content**: procedural worlds, imported volumes, or voxelized meshes first? (Default: procedural.)
3. **Dynamic content**: are moving voxel objects (separate trees as TLAS instances) needed early?
4. **Platforms**: Linux + Windows (default); macOS via MoltenVK is out of scope for ray tracing.
