// Tests of physics/collide.hpp (M9): the sphere-vs-cells rule (through collideWorld with
// single-sample bodies), WorldCells against a brute-force reference, cube contacts on a floor
// and between stacked cubes, and reduceContacts.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <span>
#include <vector>

#include "core/math.hpp"
#include "physics/body.hpp"
#include "physics/collide.hpp"
#include "test.hpp"
#include "voxel/format.hpp"
#include "voxel/world.hpp"

namespace {

using tv::ivec3;
using tv::vec3;
using tv::physics::Contact;
using tv::physics::RigidBody;
using tv::physics::WorldCells;
using tv::voxel::LodMaterial;
using tv::voxel::VoxelAttr;
using tv::voxel::World;

std::vector<LodMaterial> testMaterials() { return std::vector<LodMaterial>(8); }

VoxelAttr solidAttr(uint16_t material = 1) {
    VoxelAttr a;
    a.material = material;
    return a;
}

bool near(float a, float b, float eps = 1e-4f) { return std::fabs(a - b) <= eps; }
bool nearVec(vec3 a, vec3 b, float eps = 1e-4f) {
    return near(a.x, b.x, eps) && near(a.y, b.y, eps) && near(a.z, b.z, eps);
}

// A body whose only collision sample is its centre of mass (local origin): world centre =
// position. Cells of size 4, radius 2.
RigidBody makeSphereBody(vec3 position, float radius = 2.0f) {
    RigidBody b;
    b.position = position;
    b.collision.cellSize = 4;
    b.collision.radius = radius;
    b.collision.samples = {vec3{0.0f, 0.0f, 0.0f}};
    return b;
}

// An 8^3 cube of voxels: 2^3 surface cells of size 4, samples at cell centres (x fastest),
// radius 2, centre of mass at its middle (4, 4, 4).
RigidBody makeCube(vec3 position) {
    RigidBody b;
    b.position = position;
    b.massProps.centreOfMass = vec3{4.0f, 4.0f, 4.0f};
    b.collision.cellSize = 4;
    b.collision.radius = 2.0f;
    b.collision.cellLo = ivec3{0, 0, 0};
    b.collision.cellHi = ivec3{2, 2, 2};
    b.collision.occupancy = {0xFFull};
    for (int z = 0; z < 2; ++z)
        for (int y = 0; y < 2; ++y)
            for (int x = 0; x < 2; ++x)
                b.collision.samples.push_back(vec3{4.0f * float(x) + 2.0f, 4.0f * float(y) + 2.0f, 4.0f * float(z) + 2.0f});
    return b;
}

std::vector<LodMaterial> materials = testMaterials();

// Floor: solid voxels y in [0, 4) over x, z in [0, 64).
void addFloor(World& w) { w.fillBox(ivec3{0, 0, 0}, ivec3{64, 4, 64}, solidAttr()); }

} // namespace

TV_TEST(PhysicsCollide_SphereAboveFloor) {
    World w(5, materials, 1);
    addFloor(w);
    WorldCells cells(w);
    // Sphere bottom at y = 5: gap 1 above the floor top (y = 4).
    const RigidBody b = makeSphereBody(vec3{32.5f, 7.0f, 32.5f});
    std::vector<Contact> out;
    TV_CHECK_EQ(tv::physics::collideWorld(b, cells, 2.0f, out), 1u);
    TV_REQUIRE(out.size() == 1);
    TV_CHECK(near(out[0].separation, 1.0f));
    TV_CHECK(nearVec(out[0].normal, vec3{0.0f, 1.0f, 0.0f}));
    TV_CHECK(nearVec(out[0].point, vec3{32.5f, 4.0f, 32.5f}));
    TV_CHECK_EQ(out[0].feature, 0u);
}

TV_TEST(PhysicsCollide_SpeculativeWithinMargin) {
    World w(5, materials, 1);
    addFloor(w);
    WorldCells cells(w);
    std::vector<Contact> out;
    // Gap 1.5 < margin 2: a speculative contact.
    const RigidBody near1 = makeSphereBody(vec3{32.5f, 7.5f, 32.5f});
    TV_CHECK_EQ(tv::physics::collideWorld(near1, cells, 2.0f, out), 1u);
    TV_REQUIRE(out.size() == 1);
    TV_CHECK(near(out[0].separation, 1.5f));
    TV_CHECK(nearVec(out[0].normal, vec3{0.0f, 1.0f, 0.0f}));
    // Gap 2.5 with margin 2 (d = 4.5 >= r + m = 4): no contact, and with gap exactly r + m - r
    // (d = 4 is not < 4) none either.
    out.clear();
    const RigidBody far1 = makeSphereBody(vec3{32.5f, 8.5f, 32.5f});
    TV_CHECK_EQ(tv::physics::collideWorld(far1, cells, 2.0f, out), 0u);
    const RigidBody far2 = makeSphereBody(vec3{32.5f, 8.0f, 32.5f});
    TV_CHECK_EQ(tv::physics::collideWorld(far2, cells, 2.0f, out), 0u);
    TV_CHECK(out.empty());
}

TV_TEST(PhysicsCollide_DeepContactNormalFromGradient) {
    World w(5, materials, 1);
    // Solid block y in [0, 16): the sphere centre sits in cell (8, 3, 8) with empty space
    // above, so the gradient points up.
    w.fillBox(ivec3{0, 0, 0}, ivec3{64, 16, 64}, solidAttr());
    WorldCells cells(w);
    const RigidBody b = makeSphereBody(vec3{32.5f, 14.0f, 32.5f});
    std::vector<Contact> out;
    TV_CHECK_EQ(tv::physics::collideWorld(b, cells, 2.0f, out), 1u);
    TV_REQUIRE(out.size() == 1);
    TV_CHECK(near(out[0].separation, -4.0f)); // -(r + c / 2)
    TV_CHECK(nearVec(out[0].normal, vec3{0.0f, 1.0f, 0.0f}));
    TV_CHECK(nearVec(out[0].point, vec3{32.5f, 14.0f, 32.5f}));
}

TV_TEST(PhysicsCollide_TieOrderLowestCellFirst) {
    World w(5, materials, 1);
    // Two solid cubes at x in [0, 4) and [8, 12); the sphere centre (6, 2, 2) sits in the
    // empty cell between them, equidistant (d = 2) from both.
    w.fillBox(ivec3{0, 0, 0}, ivec3{4, 4, 4}, solidAttr());
    w.fillBox(ivec3{8, 0, 0}, ivec3{12, 4, 4}, solidAttr());
    WorldCells cells(w);
    const RigidBody b = makeSphereBody(vec3{6.0f, 2.0f, 2.0f}, 1.0f);
    std::vector<Contact> out;
    TV_CHECK_EQ(tv::physics::collideWorld(b, cells, 2.0f, out), 1u);
    TV_REQUIRE(out.size() == 1);
    TV_CHECK(near(out[0].separation, 1.0f));
    TV_CHECK(nearVec(out[0].point, vec3{4.0f, 2.0f, 2.0f})); // the lower-x cell wins
    TV_CHECK(nearVec(out[0].normal, vec3{1.0f, 0.0f, 0.0f}));
}

TV_TEST(PhysicsCollide_WorldCellsMatchBruteForce) {
    World w(5, materials, 1); // extent 1024
    std::mt19937 rng(1234);
    std::vector<ivec3> voxels;
    for (int i = 0; i < 700; ++i) {
        const ivec3 v{int32_t(rng() % 128), int32_t(rng() % 128), int32_t(rng() % 128)};
        w.set(v, solidAttr(uint16_t(1 + rng() % 6)));
        voxels.push_back(v);
    }
    WorldCells cells(w);

    // Brute force: a cell is solid iff some stored voxel has the same index at this size.
    const auto brute = [&voxels](ivec3 cell, uint32_t c) {
        for (const ivec3& v : voxels) {
            if (v.x / int32_t(c) == cell.x && v.y / int32_t(c) == cell.y &&
                v.z / int32_t(c) == cell.z)
                return true;
        }
        return false;
    };

    const auto checkAll = [&](int rounds) {
        int mismatches = 0;
        int solids = 0;
        for (uint32_t c : {1u, 2u, 4u, 16u}) {
            for (int i = 0; i < rounds; ++i) {
                ivec3 cell;
                if (i % 2 == 0 && !voxels.empty()) {
                    // Half the probes start at a stored voxel, so solid cells are common.
                    const ivec3 v = voxels[rng() % voxels.size()];
                    cell = ivec3{v.x / int32_t(c), v.y / int32_t(c), v.z / int32_t(c)};
                } else {
                    const int32_t span = int32_t(128 / c) + 2;
                    cell = ivec3{int32_t(rng() % uint32_t(span)) - 1,
                                 int32_t(rng() % uint32_t(span)) - 1,
                                 int32_t(rng() % uint32_t(span)) - 1};
                }
                const bool expect = brute(cell, c);
                solids += expect;
                if (cells.solid(cell, c) != expect)
                    ++mismatches;
            }
        }
        TV_CHECK_EQ(mismatches, 0);
        TV_CHECK(solids > 0);
    };
    checkAll(150);

    // Edits: erase every other voxel, drop the cache, and check again.
    std::vector<ivec3> kept;
    for (size_t i = 0; i < voxels.size(); ++i) {
        if (i % 2 == 0)
            w.erase(voxels[i]);
        else
            kept.push_back(voxels[i]);
    }
    voxels = kept;
    cells.clear();
    checkAll(150);
}

TV_TEST(PhysicsCollide_CubeRestingOnFloor) {
    World w(5, materials, 1);
    addFloor(w);
    WorldCells cells(w);
    // Cube bottom at y = 4 (the floor top): the bottom samples (local y = 2, world y = 6) touch.
    const RigidBody b = makeCube(vec3{32.0f, 8.0f, 32.0f});
    std::vector<Contact> out;
    TV_CHECK_EQ(tv::physics::collideWorld(b, cells, 0.5f, out), 4u);
    TV_REQUIRE(out.size() == 4);
    for (const Contact& c : out) {
        TV_CHECK(near(c.separation, 0.0f));
        TV_CHECK(nearVec(c.normal, vec3{0.0f, 1.0f, 0.0f}));
        TV_CHECK(near(c.point.y, 4.0f));
        TV_CHECK(c.feature == 0 || c.feature == 1 || c.feature == 4 || c.feature == 5);
    }

    // Lifted by 0.5 with margin 1: the same four samples are speculative (separation 0.5).
    const RigidBody lifted = makeCube(vec3{32.0f, 8.5f, 32.0f});
    out.clear();
    TV_CHECK_EQ(tv::physics::collideWorld(lifted, cells, 1.0f, out), 4u);
    for (const Contact& c : out)
        TV_CHECK(near(c.separation, 0.5f));
    // Lifted by 1.5 with margin 0.25: nothing.
    const RigidBody high = makeCube(vec3{32.0f, 9.5f, 32.0f});
    out.clear();
    TV_CHECK_EQ(tv::physics::collideWorld(high, cells, 0.25f, out), 0u);
}

TV_TEST(PhysicsCollide_StackedCubes) {
    // b sits on the floor-level world at y in [4, 12) (centre (32, 8, 32)); a sits on b's top
    // face at y = 12 (centre (32, 16, 32)).
    const RigidBody a = makeCube(vec3{32.0f, 16.0f, 32.0f});
    const RigidBody b = makeCube(vec3{32.0f, 8.0f, 32.0f});
    std::vector<Contact> out;
    const uint32_t n = tv::physics::collideBodies(a, b, 0.5f, out);
    TV_CHECK_EQ(n, 8u);
    TV_REQUIRE(out.size() == 8);
    int fromA = 0, fromB = 0;
    for (const Contact& c : out) {
        TV_CHECK(near(c.separation, 0.0f));
        TV_CHECK(nearVec(c.normal, vec3{0.0f, 1.0f, 0.0f})); // from b towards a
        TV_CHECK(near(c.point.y, 12.0f));
        if (c.feature & (1u << 31)) {
            ++fromB;
            TV_CHECK((c.feature & ~(1u << 31)) == 2 || (c.feature & ~(1u << 31)) == 3 ||
                     (c.feature & ~(1u << 31)) == 6 || (c.feature & ~(1u << 31)) == 7);
        } else {
            ++fromA;
            TV_CHECK(c.feature == 0 || c.feature == 1 || c.feature == 4 || c.feature == 5);
        }
    }
    TV_CHECK_EQ(fromA, 4);
    TV_CHECK_EQ(fromB, 4);

    // Swapping the bodies gives the same contacts with the normals reversed.
    std::vector<Contact> swapped;
    TV_CHECK_EQ(tv::physics::collideBodies(b, a, 0.5f, swapped), 8u);
    for (const Contact& c : out) {
        bool found = false;
        for (const Contact& d : swapped) {
            if (nearVec(d.point, c.point) && nearVec(d.normal, -c.normal) &&
                near(d.separation, c.separation) && (d.feature & ~(1u << 31)) == (c.feature & ~(1u << 31)) &&
                ((d.feature >> 31) != (c.feature >> 31))) {
                found = true;
                break;
            }
        }
        TV_CHECK(found);
    }
}

TV_TEST(PhysicsCollide_ReduceKeepsDeepestAndSpreads) {
    // 5 x 5 grid on the plane y = 0, spacing 1, all separations 0 (index = 5 i + j).
    std::vector<Contact> grid;
    for (int i = 0; i < 5; ++i)
        for (int j = 0; j < 5; ++j) {
            Contact c;
            c.point = vec3{float(i), 0.0f, float(j)};
            c.normal = vec3{0.0f, 1.0f, 0.0f};
            c.feature = uint32_t(5 * i + j);
            grid.push_back(c);
        }
    // Equal separations: the first kept is index 0 (corner (0, 0)); then the farthest
    // points, ties to the lowest index: the four corners.
    std::vector<Contact> a = grid;
    TV_CHECK_EQ(tv::physics::reduceContacts(a, 4), 4u);
    TV_CHECK(nearVec(a[0].point, vec3{0.0f, 0.0f, 0.0f}));
    int corners = 0;
    for (uint32_t k = 0; k < 4; ++k) {
        const vec3 p = a[k].point;
        const bool corner = (p.x == 0.0f || p.x == 4.0f) && (p.z == 0.0f || p.z == 4.0f);
        corners += corner;
    }
    TV_CHECK_EQ(corners, 4);

    // The deepest contact is kept first, whatever its index.
    std::vector<Contact> deep = grid;
    deep[12].separation = -1.0f; // point (2, 0, 2)
    TV_CHECK_EQ(tv::physics::reduceContacts(deep, 4), 4u);
    TV_CHECK(nearVec(deep[0].point, vec3{2.0f, 0.0f, 2.0f}));
    // The second kept point is a corner (the farthest from the deepest), distinct from the
    // others.
    TV_CHECK(nearVec(deep[1].point, vec3{0.0f, 0.0f, 0.0f}));
    for (uint32_t k = 1; k < 4; ++k)
        TV_CHECK(!nearVec(deep[k].point, deep[0].point));

    // maxOut >= count keeps everything, with the same selection order.
    std::vector<Contact> few = grid;
    few.resize(3);
    TV_CHECK_EQ(tv::physics::reduceContacts(few, 8), 3u);
    std::vector<Contact> none;
    TV_CHECK_EQ(tv::physics::reduceContacts(none, 4), 0u);
}

TV_TEST(PhysicsCollide_SphereOnFloorTopFace) {
    // Centre exactly on the top face (y = 4) of the floor cell: separation -r, normal +y.
    World w(5, materials, 1);
    addFloor(w);
    WorldCells cells(w);
    const RigidBody b = makeSphereBody(vec3{32.5f, 4.0f, 32.5f});
    std::vector<Contact> out;
    TV_CHECK_EQ(tv::physics::collideWorld(b, cells, 2.0f, out), 1u);
    TV_REQUIRE(out.size() == 1);
    TV_CHECK(near(out[0].separation, -2.0f));
    TV_CHECK(nearVec(out[0].normal, vec3{0.0f, 1.0f, 0.0f}));
    TV_CHECK(nearVec(out[0].point, vec3{32.5f, 4.0f, 32.5f}));
}

TV_TEST(PhysicsCollide_SphereOnSideFaces) {
    // Wall x in [8, 12): centre on its high face x = 12 (empty side at x in [12, 16)): normal +x.
    World w(5, materials, 1);
    w.fillBox(ivec3{8, 0, 0}, ivec3{12, 64, 64}, solidAttr());
    WorldCells cells(w);
    const RigidBody b = makeSphereBody(vec3{12.0f, 30.5f, 32.5f});
    std::vector<Contact> out;
    TV_CHECK_EQ(tv::physics::collideWorld(b, cells, 2.0f, out), 1u);
    TV_REQUIRE(out.size() == 1);
    TV_CHECK(near(out[0].separation, -2.0f));
    TV_CHECK(nearVec(out[0].normal, vec3{1.0f, 0.0f, 0.0f}));
    TV_CHECK(nearVec(out[0].point, vec3{12.0f, 30.5f, 32.5f}));

    // Wall x in [12, 16): the same centre is on its low face, empty side at x in [8, 12): -x.
    World w2(5, materials, 1);
    w2.fillBox(ivec3{12, 0, 0}, ivec3{16, 64, 64}, solidAttr());
    WorldCells cells2(w2);
    out.clear();
    TV_CHECK_EQ(tv::physics::collideWorld(b, cells2, 2.0f, out), 1u);
    TV_REQUIRE(out.size() == 1);
    TV_CHECK(near(out[0].separation, -2.0f));
    TV_CHECK(nearVec(out[0].normal, vec3{-1.0f, 0.0f, 0.0f}));
}

TV_TEST(PhysicsCollide_SphereOnSolidBoundaryIsDeep) {
    // Block x, y in [0, 16), z in [0, 64): the centre x = 8 lies on the face between two solid
    // cells, so it is deep (separation -(r + c / 2)); the gradient points up (y = 16 is empty).
    World w(5, materials, 1);
    w.fillBox(ivec3{0, 0, 0}, ivec3{16, 16, 64}, solidAttr());
    WorldCells cells(w);
    const RigidBody b = makeSphereBody(vec3{8.0f, 14.0f, 32.5f});
    std::vector<Contact> out;
    TV_CHECK_EQ(tv::physics::collideWorld(b, cells, 2.0f, out), 1u);
    TV_REQUIRE(out.size() == 1);
    TV_CHECK(near(out[0].separation, -4.0f));
    TV_CHECK(nearVec(out[0].normal, vec3{0.0f, 1.0f, 0.0f}));
}

TV_TEST(PhysicsCollide_NonFiniteAndHugeCentresSkipped) {
    World w(5, materials, 1);
    addFloor(w);
    WorldCells cells(w);
    std::vector<Contact> out;
    const float nan = std::nanf("");
    TV_CHECK_EQ(tv::physics::collideWorld(makeSphereBody(vec3{nan, 5.0f, 32.5f}), cells, 2.0f, out), 0u);
    TV_CHECK_EQ(tv::physics::collideWorld(makeSphereBody(vec3{32.5f, 3e9f, 32.5f}), cells, 2.0f, out), 0u);
    TV_CHECK_EQ(tv::physics::collideWorld(makeSphereBody(vec3{32.5f, 4.0f, -3e9f}), cells, 2.0f, out), 0u);
    TV_CHECK(out.empty());
}

TV_TEST(PhysicsCollide_BodiesTopAndSideFaces) {
    // Cube at (20, 20, 20): world [16, 24)^3 (its local cube [0, 8)^3, centre of mass (4, 4, 4)).
    const RigidBody cube = makeCube(vec3{20.0f, 20.0f, 20.0f});
    std::vector<Contact> out;

    // A sphere centred on the top face y = 24: normal from the cube towards it (+y), -r.
    const RigidBody top = makeSphereBody(vec3{20.0f, 24.0f, 20.0f});
    TV_CHECK_EQ(tv::physics::collideBodies(top, cube, 2.0f, out), 1u);
    TV_REQUIRE(out.size() == 1);
    TV_CHECK(near(out[0].separation, -2.0f));
    TV_CHECK(nearVec(out[0].normal, vec3{0.0f, 1.0f, 0.0f}));
    TV_CHECK(nearVec(out[0].point, vec3{20.0f, 24.0f, 20.0f}));

    // Centred on the side face x = 24: normal +x.
    out.clear();
    const RigidBody side = makeSphereBody(vec3{24.0f, 20.0f, 20.0f});
    TV_CHECK_EQ(tv::physics::collideBodies(side, cube, 2.0f, out), 1u);
    TV_REQUIRE(out.size() == 1);
    TV_CHECK(near(out[0].separation, -2.0f));
    TV_CHECK(nearVec(out[0].normal, vec3{1.0f, 0.0f, 0.0f}));

    // Far away (beyond the bodies' bounding spheres plus the margin): no contact.
    out.clear();
    const RigidBody far = makeSphereBody(vec3{60.0f, 20.0f, 20.0f});
    TV_CHECK_EQ(tv::physics::collideBodies(far, cube, 2.0f, out), 0u);
    TV_CHECK(out.empty());
}

TV_TEST(PhysicsCollide_ReducePermutesAll) {
    // Whatever is kept, the output is a permutation of the input.
    std::vector<Contact> v;
    for (int i = 0; i < 25; ++i) {
        Contact c;
        c.point = vec3{float((i * 7) % 5), float(i / 5), float((i * 3) % 4)};
        c.separation = float((i * 11) % 9) - 4.0f;
        c.feature = uint32_t(i);
        v.push_back(c);
    }
    TV_CHECK_EQ(tv::physics::reduceContacts(v, 6), 6u);
    std::vector<uint32_t> features;
    for (const Contact& c : v)
        features.push_back(c.feature);
    std::sort(features.begin(), features.end());
    for (uint32_t i = 0; i < 25; ++i)
        TV_CHECK_EQ(features[i], i);
}
