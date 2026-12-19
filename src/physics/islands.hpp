#pragma once
// Destruction (M9, docs/PLAN.md §6.3): voxel pieces of the world that an edit disconnected
// from the ground become bodies. Pure C++, library tv_physics.
//
// detachIslands(world, lo, hi): the seeds are the solid voxels of the box [lo - 1, hi + 1)
// (the edited box grown by one voxel, clipped to the world). From each seed not yet visited,
// a 6-connected flood fill over the world's solid voxels (current state, World::readBrick)
// classifies its component:
//   grounded  if it reaches a voxel with y <= settings.groundY, or a voxel on or outside a
//             face of the anchor box [anchorLo, anchorHi) (any coordinate <= anchorLo or
//             >= anchorHi - 1; the default box is the whole world, so its faces are the
//             world's outer boundary), or a voxel on the world's outer boundary, or more than
//             settings.maxIslandVoxels voxels;
//   island    otherwise (the fill ran out of voxels first).
// The fill works on 4^3 bricks with 64-bit masks (bit-parallel growth inside a brick, a
// worklist of bricks across faces) and takes bricks with the lowest y first (a priority
// queue by brick y, ties by insertion order), so a supported piece meets the ground early.
// Every voxel a fill visits is marked, so later seeds inside a classified component are
// skipped. Each island is copied (voxels and attributes) into a new VoxelTree whose origin
// is the island's min corner (rootLevel = smallest with 4^rootLevel >= its largest
// extent; islands needing rootLevel > kMaxObjectRootLevel count as grounded) and erased
// from the world. Islands are returned in seed order (z, y, x of their first seed).
#include <climits>
#include <cstdint>
#include <memory>
#include <vector>

#include "core/math.hpp"
#include "voxel/tree.hpp"
#include "voxel/world.hpp"

namespace tv::physics {

struct DetachSettings {
    int32_t groundY = 0;                     // voxels at y <= groundY are ground
    uint64_t maxIslandVoxels = 1ull << 21;   // larger components stay (count as grounded)
    // Content that reaches a face of this box is anchored (e.g. the scene's bounds, so a
    // surface-only terrain shell, which never reaches groundY, stays put).
    ivec3 anchorLo{0, 0, 0};
    ivec3 anchorHi{INT32_MAX, INT32_MAX, INT32_MAX};
};

struct Island {
    std::unique_ptr<voxel::VoxelTree> shape; // local voxels: world voxel - origin
    ivec3 origin{};                          // world position of local (0, 0, 0)
    uint64_t voxels = 0;
};

struct DetachStats {
    uint64_t voxelsVisited = 0;
    uint32_t componentsGrounded = 0;
};

std::vector<Island> detachIslands(voxel::World& world, ivec3 lo, ivec3 hi,
                                  const DetachSettings& settings, DetachStats* stats = nullptr);

} // namespace tv::physics
