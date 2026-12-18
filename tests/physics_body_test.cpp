// Tests of physics/body.hpp (M9): mass properties, rotation matrices, inertia in world axes and
// collision shapes.
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

#include "core/math.hpp"
#include "physics/body.hpp"
#include "test.hpp"
#include "voxel/object.hpp"
#include "voxel/tree.hpp"
#include "voxel/tree_view.hpp"

namespace {

using tv::ivec3;
using tv::vec3;
using tv::physics::CollisionShape;
using tv::physics::mat3;
using tv::physics::MassProperties;
using tv::voxel::VoxelAttr;
using tv::voxel::VoxelTree;

VoxelAttr solidAttr(uint16_t material = 1) {
    VoxelAttr a;
    a.material = material;
    return a;
}

// Flat reference: mass properties by enumerating voxels with the formula of body.hpp.
MassProperties bruteMass(const std::vector<ivec3>& voxels) {
    MassProperties out;
    out.voxels = voxels.size();
    out.mass = double(voxels.size());
    double c[3] = {0, 0, 0};
    for (const ivec3& p : voxels) {
        c[0] += p.x + 0.5;
        c[1] += p.y + 0.5;
        c[2] += p.z + 0.5;
    }
    for (double& v : c)
        v /= double(voxels.size());
    out.centreOfMass = vec3{float(c[0]), float(c[1]), float(c[2])};
    double I[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
    for (const ivec3& p : voxels) {
        const double d[3] = {p.x + 0.5 - c[0], p.y + 0.5 - c[1], p.z + 0.5 - c[2]};
        const double dd = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                I[i][j] += (i == j ? 1.0 / 6.0 + dd : 0.0) - d[i] * d[j];
    }
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            out.inertia.m[i][j] = float(I[i][j]);
    return out;
}

bool near(float a, float b, float tol) { return std::fabs(a - b) <= tol; }

} // namespace

TV_TEST(PhysicsBodyBoxMassProperties) {
    // A 4 x 2 x 3 box of unit voxels: m = 24, centre (2, 1, 1.5), I = m (b^2 + c^2) / 12 etc.
    VoxelTree t(2);
    t.fillBox(ivec3{0, 0, 0}, ivec3{4, 2, 3}, solidAttr());
    const MassProperties mp = tv::physics::computeMassProperties(t);
    TV_CHECK(near(float(mp.mass), 24.0f, 1e-4f));
    TV_CHECK_EQ(mp.voxels, uint64_t(24));
    TV_CHECK(near(mp.centreOfMass.x, 2.0f, 1e-5f));
    TV_CHECK(near(mp.centreOfMass.y, 1.0f, 1e-5f));
    TV_CHECK(near(mp.centreOfMass.z, 1.5f, 1e-5f));
    TV_CHECK(near(mp.inertia.m[0][0], 24.0f * (4.0f + 9.0f) / 12.0f, 1e-3f)); // 26
    TV_CHECK(near(mp.inertia.m[1][1], 24.0f * (16.0f + 9.0f) / 12.0f, 1e-3f)); // 50
    TV_CHECK(near(mp.inertia.m[2][2], 24.0f * (16.0f + 4.0f) / 12.0f, 1e-3f)); // 40
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            if (i != j)
                TV_CHECK(near(mp.inertia.m[i][j], 0.0f, 1e-3f));

    // Density scales mass and inertia; the box placed elsewhere has the same inertia.
    const MassProperties dense = tv::physics::computeMassProperties(t, 2.0f);
    TV_CHECK(near(float(dense.mass), 48.0f, 1e-3f));
    TV_CHECK(near(dense.inertia.m[0][0], 52.0f, 1e-2f));

    VoxelTree moved(3);
    moved.fillBox(ivec3{5, 7, 9}, ivec3{9, 9, 12}, solidAttr());
    const MassProperties mm = tv::physics::computeMassProperties(moved);
    TV_CHECK(near(mm.inertia.m[0][0], 26.0f, 1e-3f));
    TV_CHECK(near(mm.centreOfMass.x, 7.0f, 1e-5f));
    TV_CHECK(near(mm.centreOfMass.z, 10.5f, 1e-5f));
}

TV_TEST(PhysicsBodyLShapeMatchesBruteForce) {
    // An L-shape plus one far voxel (exercises the upper tree levels).
    std::vector<ivec3> voxels;
    for (int32_t x = 0; x < 10; ++x)
        for (int32_t y = 0; y < 3; ++y)
            for (int32_t z = 0; z < 2; ++z)
                voxels.push_back({x, y, z});
    for (int32_t x = 0; x < 3; ++x)
        for (int32_t y = 3; y < 10; ++y)
            for (int32_t z = 0; z < 2; ++z)
                voxels.push_back({x, y, z});
    voxels.push_back({50, 40, 30});

    VoxelTree t(3);
    for (const ivec3& p : voxels)
        t.set(p, solidAttr(2));
    const MassProperties got = tv::physics::computeMassProperties(t);
    const MassProperties want = bruteMass(voxels);
    TV_CHECK_EQ(got.voxels, want.voxels);
    TV_CHECK(near(float(got.mass), float(want.mass), 1e-3f));
    TV_CHECK(near(got.centreOfMass.x, want.centreOfMass.x, 1e-4f));
    TV_CHECK(near(got.centreOfMass.y, want.centreOfMass.y, 1e-4f));
    TV_CHECK(near(got.centreOfMass.z, want.centreOfMass.z, 1e-4f));
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            TV_CHECK(near(got.inertia.m[i][j], want.inertia.m[i][j], 1e-2f));
}

TV_TEST(PhysicsBodyEmptyMassProperties) {
    VoxelTree t(2);
    const MassProperties mp = tv::physics::computeMassProperties(t);
    TV_CHECK_EQ(mp.voxels, uint64_t(0));
    TV_CHECK(near(float(mp.mass), 0.0f, 0.0f));
}

TV_TEST(PhysicsBodyInverse) {
    mat3 a;
    a.m[0][0] = 2; a.m[0][1] = 1; a.m[0][2] = 0;
    a.m[1][0] = 0; a.m[1][1] = 3; a.m[1][2] = 1;
    a.m[2][0] = 1; a.m[2][1] = 0; a.m[2][2] = 4;
    const mat3 p = tv::physics::inverse(a) * a;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            TV_CHECK(near(p.m[i][j], i == j ? 1.0f : 0.0f, 1e-5f));
    const vec3 v = tv::physics::transpose(a) * vec3{1, 2, 3};
    TV_CHECK(near(v.x, 5.0f, 1e-6f));
    TV_CHECK(near(v.y, 7.0f, 1e-6f));
    TV_CHECK(near(v.z, 14.0f, 1e-6f));
}

TV_TEST(PhysicsBodyRotationMatchesObjectToWorld) {
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    for (int trial = 0; trial < 50; ++trial) {
        tv::voxel::quat q{u(rng), u(rng), u(rng), u(rng)};
        if (trial % 2 == 1) // unnormalized quaternions must give the same rotation
            q = tv::voxel::quat{q.x * 3.0f, q.y * 3.0f, q.z * 3.0f, q.w * 3.0f};
        const mat3 r = tv::physics::rotationMatrix(q);
        const tv::voxel::Mat3x4 m =
            tv::voxel::objectToWorld(tv::voxel::RigidTransform{q, vec3{}, vec3{}});
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                TV_CHECK(r.m[i][j] == m.m[i][j]);
        // Orthonormal: R R^T = I.
        const mat3 rr = r * tv::physics::transpose(r);
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                TV_CHECK(near(rr.m[i][j], i == j ? 1.0f : 0.0f, 1e-5f));
    }
}

TV_TEST(PhysicsBodyInvInertiaWorld) {
    // Inertia diag(26, 50, 40) in body axes; a quarter turn about z maps body x to world y.
    tv::physics::RigidBody body;
    body.massProps.inertia = mat3{};
    body.massProps.inertia.m[0][0] = 26.0f;
    body.massProps.inertia.m[1][1] = 50.0f;
    body.massProps.inertia.m[2][2] = 40.0f;
    body.invInertiaLocal = tv::physics::inverse(body.massProps.inertia);
    body.orientation = tv::voxel::quatFromAxisAngle(vec3{0, 0, 1}, 1.57079632679f);
    const mat3 w = body.invInertiaWorld();
    TV_CHECK(near(w.m[0][0], 1.0f / 50.0f, 1e-6f));
    TV_CHECK(near(w.m[1][1], 1.0f / 26.0f, 1e-6f));
    TV_CHECK(near(w.m[2][2], 1.0f / 40.0f, 1e-6f));
    TV_CHECK(near(w.m[0][1], 0.0f, 1e-6f));
}

TV_TEST(PhysicsBodyCollisionCube64) {
    // Solid 64^3 cube: at cell size 4 the 16^3 cells have 6 n^2 - 12 n + 8 = 1352 surface cells.
    VoxelTree t(3);
    t.fillBox(ivec3{0, 0, 0}, ivec3{64, 64, 64}, solidAttr());
    const CollisionShape cs = tv::physics::buildCollisionShape(t);
    TV_CHECK_EQ(cs.cellSize, uint32_t(4));
    TV_CHECK(cs.radius == 2.0f);
    TV_CHECK_EQ(cs.samples.size(), size_t(1352));
    TV_CHECK(cs.cellLo == (ivec3{0, 0, 0}));
    TV_CHECK(cs.cellHi == (ivec3{16, 16, 16}));
    TV_CHECK(cs.solidCell(ivec3{0, 0, 0}));
    TV_CHECK(cs.solidCell(ivec3{15, 15, 15}));
    TV_CHECK(!cs.solidCell(ivec3{16, 0, 0}));
    TV_CHECK(!cs.solidCell(ivec3{-1, 0, 0}));
    // Samples in z, y, x order: the first is the corner cell, the 17th is one row up.
    TV_REQUIRE(cs.samples.size() == 1352);
    TV_CHECK(cs.samples[0] == (vec3{2, 2, 2}));
    TV_CHECK(cs.samples[1] == (vec3{6, 2, 2}));
    TV_CHECK(cs.samples[16] == (vec3{2, 6, 2}));
    TV_CHECK(cs.samples.back() == (vec3{62, 62, 62}));
    // Occupancy: all 16^3 cells solid, bit i of word i / 64.
    TV_CHECK_EQ(cs.occupancy.size(), size_t(64));
    TV_CHECK(cs.occupancy[0] == ~uint64_t(0));
}

TV_TEST(PhysicsBodyCollisionCellSelection) {
    // 128^3 cube: cell 4 gives 32^3 cells with 5768 surface cells (> kMaxSamples), so cell 8
    // (16^3 cells, 1352 samples) is chosen.
    VoxelTree big(4);
    big.fillBox(ivec3{0, 0, 0}, ivec3{128, 128, 128}, solidAttr());
    const CollisionShape a = tv::physics::buildCollisionShape(big);
    TV_CHECK_EQ(a.cellSize, uint32_t(8));
    TV_CHECK_EQ(a.samples.size(), size_t(1352));
    TV_CHECK(a.radius == 4.0f);

    // minCell above the natural choice is honoured: 64^3 at minCell 16 gives 4^3 cells.
    VoxelTree small(3);
    small.fillBox(ivec3{0, 0, 0}, ivec3{64, 64, 64}, solidAttr());
    const CollisionShape b = tv::physics::buildCollisionShape(small, 16);
    TV_CHECK_EQ(b.cellSize, uint32_t(16));
    TV_CHECK_EQ(b.samples.size(), size_t(6 * 16 - 12 * 4 + 8));
}

TV_TEST(PhysicsBodyCollisionSparseDiagonalLine) {
    // A diagonal line of 4000 voxels in a 4096 box: its bounding box is 4000^3, so cell sizes 4
    // and 8 (about 1e9 and 1.25e8 cells) are skipped without a grid; cell 16 (250^3 cells) is
    // built. Each diagonal cell is a surface cell, so 250 samples.
    VoxelTree t(6);
    for (int32_t i = 0; i < 4000; ++i)
        t.set(ivec3{i, i, i}, solidAttr());
    const CollisionShape cs = tv::physics::buildCollisionShape(t);
    TV_CHECK_EQ(cs.cellSize, uint32_t(16));
    TV_CHECK(!cs.samples.empty());
    TV_CHECK(cs.samples.size() <= tv::physics::kMaxSamples);
    TV_CHECK_EQ(cs.samples.size(), size_t(250));
}
