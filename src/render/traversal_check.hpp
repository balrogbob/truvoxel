#pragma once
// Compares a GPU visibility buffer with the CPU ray cast (voxel::raycast) of the same camera
// rays. CPU-only. Used by `truvoxel --verify` and by the tests.
#include <cstdint>
#include <span>
#include <string>

#include "render/gpu_types.hpp"
#include "voxel/lod.hpp"
#include "voxel/object.hpp"
#include "voxel/water_surface.hpp"
#include "voxel/tree_view.hpp"

namespace tv {

struct TraversalCheckResult {
    uint64_t checked = 0;        // pixels compared
    uint64_t exactMatches = 0;   // see "Exact" below
    uint64_t grazing = 0;        // accepted rounding differences, see "Grazing" below
    uint64_t sharedTies = 0;     // of grazing: ties on a boundary shared by two cells, rule (d)
    uint64_t mismatches = 0;     // everything else (a failure)
    uint64_t gpuHits = 0;
    uint64_t cpuHits = 0;
    uint64_t cpuUniqueVoxels = 0;// distinct hit voxels in the checked GPU texels, counted on the CPU
                                 // (stride 1: must equal the GPU's FrameStats::uniqueVoxels)
    std::string firstMismatch;   // human-readable description of the first mismatch (pixel, rays, both results)
    // Passed: mismatches == 0 and grazing <= checked / 200 (0.5%).
    bool passed() const { return mismatches == 0 && grazing * 200 <= checked; }
};

// `texels` holds frame.width * frame.height visibility texels, row-major (pixel (x, y) at
// y * width + x). Pixels with x % stride == 0 and y % stride == 0 are checked (stride >= 1).
// For each, the CPU result is voxel::raycast(tree, cameraRay(frame, x, y), +inf). Let
// tol(t) = 1e-4 * max(1, t) (the M2 raycast-vs-reference tolerance) and let eps be the
// absolute boundary distance eps = 0.02 + 2^-20 * max(|component| of the ray origin and of
// the voxel coordinates involved), in voxels (float precision at those coordinates; < 0.1).
//
// Exact: both miss; or both hit the same voxel with the same face, |tGpu - tCpu| <= tol(t),
// and the GPU's material and stored normal equal the voxel's stored attribute. (Steps are
// not compared: they depend on the path, which may differ at ties without changing the hit.)
//
// Grazing (an accepted float-rounding difference; real GPUs need not divide exactly), only
// if every reported hit is a solid voxel of `tree` whose stored attribute equals the
// reported material/normal, and one of:
//  (a) same voxel, different face or t: the CPU's hit point lies within eps of an edge of
//      the voxel (within eps of two of its face planes), and |tGpu - tCpu| * |dir| <= eps;
//  (b) different voxels, or one side missed: with E = the earlier hit (the only hit if one
//      side missed; smaller t, GPU on equal t), the CPU ray (double-precision slab test)
//      either misses E's box but meets it grown by eps, or meets E's box with its entry
//      point within eps of an edge of E (where an infinitesimally different ray could pass
//      beside E). In addition the later hit L, if any, must be met by the CPU ray in L's
//      box grown by eps, with |t_L - (slab entry t into L's exact box, or into the grown box
//      if the exact box is missed)| <= tol(t_L) + 2 * eps / |dir|.
//  (d) a tie on a boundary shared by two world cells: the same size and face normal, the cells
//      adjacent (their min corners differ by the cell size along the axes where they differ),
//      |t_gpu - t_cpu| <= tol(t), and the CPU hit point lies within eps of the shared planes,
//      within both cells grown by eps and on the face of each with the shared normal (the ray
//      passes through a shared edge or corner, where either cell may be picked). Counted in
//      sharedTies too.
// Anything else is a mismatch.
// Level of detail (M7): `lod` (buildLod(tree, ...), may be null) with frame.cameraPosition and
// frame.lodScale forms the LodView {lod->nodes, camera, scale, lod->records} of every CPU ray
// (raycast(..., &view)). Then "voxel"
// above means the hit cell (min corner, lodLevel): same voxel = same min corner and same
// lodLevel; a voxel's box is the cell's box [x, x + s)^3, s = 1 << lodLevel; "a solid voxel
// of tree with stored attribute A" means lodQuery(tree, &view, x) is solid with cellMin x,
// level lodLevel and, for lodLevel > 0, record == the texel's w (the surface id; lodLevel 0:
// attr A as before). cpuUniqueVoxels counts distinct (min corner) of hit cells, as
// the GPU hash set does. With LOD disabled all of this is the M3 check unchanged.
// Moving objects (M8): the CPU result is voxel::raycastScene(tree, view, objects, ray, +inf)
// and the texel is decoded with its instance (gpu_types.hpp). Exact additionally requires the
// same instance; for object hits "voxel", "face" and "stored attribute" are the object's
// (local voxel, local face, the shape's attr). Grazing for a difference that involves an
// object hit on either side: every reported object hit is a solid voxel of its shape with the
// reported attr, and either |tGpu - tCpu| * |dir| <= eps, or the earlier hit's point (in its
// own space: localOrigin + localDir * t, for the GPU side recomputed with the slot's
// worldToObject) lies within eps of an edge of its voxel (within eps of two face planes),
// with eps computed as above from the coordinates of that space (and world misses vs
// object hits likewise). When both sides hit different instances, the difference is also
// accepted as grazing if |tGpu - tCpu| * |dir| <= eps (coplanar object/world or object/object
// faces). Object hits are not counted in cpuUniqueVoxels (the GPU's hash set
// skips them). With no active slot this is the M7 check unchanged.
// M10: the CPU side casts voxel::raycastScene with `water`; water hits are world hits (instance
// 0, the water material) compared like world voxels and not counted in cpuUniqueVoxels
// (primary.comp does not insert water hits into the unique-voxel hash set either).
// These rules assume the GPU builds the same ray bit for bit (camera.glsl uses `precise` and
// invWidth/invHeight for that), so only traversal rounding differs. They deliberately do not
// tolerate ray-setup error: an origin error of about 2e-3 voxels shifts t at face interiors
// beyond tol and is reported as a mismatch (tests use 5e-4). Near a tangent corner the later
// hit's t can move further than (b) allows and is also reported; it needs direction error
// near 1e-5, far above what bit-identical rays produce.
TraversalCheckResult checkTraversal(voxel::TreeView tree, const FrameUniforms& frame,
                                    const VisibilityTexel* texels, uint32_t stride,
                                    const voxel::LodData* lod = nullptr,
                                    std::span<const voxel::ObjectSlot> objects = {},
                                    const voxel::WaterSurface* water = nullptr);

} // namespace tv
