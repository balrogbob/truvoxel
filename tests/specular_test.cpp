// Tests for the M13b specular materials (render/pt_common.hpp "Specular materials"): the GGX
// building blocks (normalization, VNDF sampling, reciprocity, albedo, Fresnel), glassMarch, and
// CPU furnace / sun-through-glass renders of the reference estimator.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <utility>
#include <vector>

#include "core/math.hpp"
#include "render/camera.hpp"
#include "render/gpu_types.hpp"
#include "render/light_list.hpp"
#include "render/path_reference.hpp"
#include "render/pt_common.hpp"
#include "test.hpp"
#include "voxel/format.hpp"
#include "voxel/tree.hpp"
#include "voxel/tree_view.hpp"
#include "material_table.hpp"

namespace {

using tv::Camera;
using tv::FrameUniforms;
using tv::GpuMaterial;
using tv::ivec3;
using tv::vec3;
using tv::voxel::VoxelAttr;
using tv::voxel::VoxelTree;
namespace pt = tv::pt;

constexpr float kPi = 3.14159265358979323846f;

VoxelAttr attr(uint16_t id) { return VoxelAttr{id, 0}; }

GpuMaterial makeMaterial(vec3 albedo, float roughness, float metallic, float transmission,
                         float ior = 1.5f) {
    GpuMaterial m{};
    m.albedo = albedo;
    m.roughness = roughness;
    m.metallic = metallic;
    m.transmission = transmission;
    m.ior = ior;
    return m;
}

pt::Bsdf makeBsdf(vec3 albedo, float roughness, float metallic) {
    return pt::bsdfOf(makeMaterial(albedo, roughness, metallic, 0.0f), albedo, 0, 0);
}

vec3 dirLocal(float cosTheta, float phi) {
    const float s = std::sqrt(std::max(0.0f, 1.0f - cosTheta * cosTheta));
    return vec3(s * std::cos(phi), s * std::sin(phi), cosTheta);
}

// E(v) = integral of f(l) cos over the hemisphere around n = +z, by midpoint quadrature.
vec3 albedoQuad(const pt::Bsdf& b, vec3 v, int nMu = 192, int nPhi = 96) {
    const vec3 n(0.0f, 0.0f, 1.0f);
    double sum[3] = {0.0, 0.0, 0.0};
    for (int i = 0; i < nMu; ++i) {
        const float mu = (float(i) + 0.5f) / float(nMu);
        for (int j = 0; j < nPhi; ++j) {
            const float phi = 2.0f * kPi * (float(j) + 0.5f) / float(nPhi);
            const vec3 l = dirLocal(mu, phi);
            const vec3 f = pt::specularEval(b, n, v, l);
            for (int c = 0; c < 3; ++c)
                sum[c] += double(f[c]) * double(mu);
        }
    }
    const double w = (1.0 / double(nMu)) * (2.0 * double(kPi) / double(nPhi));
    return vec3(float(sum[0] * w), float(sum[1] * w), float(sum[2] * w));
}

// E(v) by importance sampling with the tracer's own lobe choice.
vec3 albedoMc(const pt::Bsdf& b, vec3 v, uint32_t samples) {
    const vec3 n(0.0f, 0.0f, 1.0f);
    pt::Rng rng = pt::rngForSample(3, 5, 0, 7);
    const float pSpec = pt::specularLobeProb(b, n, v);
    double sum[3] = {0.0, 0.0, 0.0};
    for (uint32_t i = 0; i < samples; ++i) {
        const float b0 = pt::rngNext(rng);
        const float b1 = pt::rngNext(rng);
        vec3 wi;
        if (b0 < pSpec)
            wi = pt::sampleGgxVndf(n, v, b.alpha, std::min(b0 / pSpec, pt::kOneMinusUlp), b1);
        else
            wi = pt::sampleCosineHemisphere(
                n, std::min((b0 - pSpec) / (1.0f - pSpec), pt::kOneMinusUlp), b1);
        if (wi.z <= 0.0f)
            continue;
        const float p = pt::specularPdf(b, n, v, wi);
        if (!(p > 0.0f))
            continue;
        const vec3 f = pt::specularEval(b, n, v, wi);
        for (int c = 0; c < 3; ++c)
            sum[c] += double(f[c]) * double(wi.z) / double(p);
    }
    return vec3(float(sum[0] / samples), float(sum[1] / samples), float(sum[2] / samples));
}

} // namespace

TV_TEST(specular_ggx_d_normalization) {
    // integral of D(h) (n.h) over the hemisphere = 2 pi integral D(cos t) cos t sin t dt = 1.
    for (float alpha : {0.0025f, 0.05f, 0.25f, 0.5f, 1.0f}) {
        constexpr int kN = 4000;
        const double lo = std::log(1e-5), hi = std::log(double(kPi) * 0.5);
        double sum = 0.0;
        for (int i = 0; i < kN; ++i) {
            const double x = lo + (hi - lo) * (double(i) + 0.5) / double(kN);
            const double theta = std::exp(x);
            const float c = float(std::cos(theta));
            sum += double(pt::ggxD(c, alpha)) * double(c) * std::sin(theta) * theta;
        }
        sum *= (hi - lo) / double(kN) * 2.0 * double(kPi);
        const double tol = alpha < 0.01f ? 0.06 : 0.02; // float cancellation in D near the peak
        if (std::fabs(sum - 1.0) > tol)
            std::printf("    alpha %g: integral %g\n", double(alpha), sum);
        TV_CHECK(std::fabs(sum - 1.0) <= tol);
    }
}

TV_TEST(specular_vndf_histogram_matches_pdf) {
    const vec3 n(0.0f, 0.0f, 1.0f);
    constexpr int kMu = 8, kPhi = 8;
    constexpr uint32_t kSamples = 60000;
    for (float alpha : {0.1f, 0.5f, 1.0f}) {
        for (float cosV : {0.9f, 0.5f, 0.2f}) {
            const vec3 v = dirLocal(cosV, 0.0f);
            // Expected probability per bin by sub-sampling the density; the last bin is the
            // part below the horizon (density 0).
            std::array<double, kMu * kPhi + 1> expected{};
            double inside = 0.0;
            constexpr int kSub = 40;
            for (int bm = 0; bm < kMu; ++bm)
                for (int bp = 0; bp < kPhi; ++bp) {
                    double acc = 0.0;
                    for (int i = 0; i < kSub; ++i)
                        for (int j = 0; j < kSub; ++j) {
                            const float mu =
                                (float(bm) + (float(i) + 0.5f) / kSub) / float(kMu);
                            const float phi = 2.0f * kPi *
                                              (float(bp) + (float(j) + 0.5f) / kSub) / float(kPhi);
                            acc += double(pt::ggxPdf(n, v, dirLocal(mu, phi), alpha));
                        }
                    const double area =
                        (1.0 / kMu) * (2.0 * double(kPi) / kPhi) / double(kSub * kSub);
                    expected[size_t(bm * kPhi + bp)] = acc * area;
                    inside += acc * area;
                }
            expected[kMu * kPhi] = std::max(0.0, 1.0 - inside);
            std::array<double, kMu * kPhi + 1> observed{};
            pt::Rng rng = pt::rngForSample(1, 2, 3, 4);
            for (uint32_t s = 0; s < kSamples; ++s) {
                const float u0 = pt::rngNext(rng);
                const float u1 = pt::rngNext(rng);
                const vec3 l = pt::sampleGgxVndf(n, v, alpha, u0, u1);
                if (l.z <= 0.0f) {
                    observed[kMu * kPhi] += 1.0;
                    continue;
                }
                float phi = std::atan2(l.y, l.x);
                if (phi < 0.0f)
                    phi += 2.0f * kPi;
                const int bm = std::min(int(l.z * float(kMu)), kMu - 1);
                const int bp = std::min(int(phi / (2.0f * kPi) * float(kPhi)), kPhi - 1);
                observed[size_t(bm * kPhi + bp)] += 1.0;
            }
            double chi2 = 0.0;
            int dof = 0;
            for (size_t i = 0; i < expected.size(); ++i) {
                const double e = expected[i] * double(kSamples);
                if (e < 20.0)
                    continue;
                chi2 += (observed[i] - e) * (observed[i] - e) / e;
                ++dof;
            }
            if (chi2 > 2.0 * double(dof) + 20.0)
                std::printf("    alpha %g cosV %g: chi2 %g dof %d\n", double(alpha), double(cosV),
                            chi2, dof);
            TV_CHECK(chi2 < 2.0 * double(dof) + 20.0);
        }
    }
}

TV_TEST(specular_reciprocity) {
    // metallic 1: f is the pure specular lobe, which must satisfy f(l, v) = f(v, l).
    pt::Rng rng = pt::rngForSample(9, 9, 9, 9);
    const vec3 n(0.0f, 0.0f, 1.0f);
    for (float roughness : {0.1f, 0.4f, 0.8f, 1.0f}) {
        const pt::Bsdf b = makeBsdf(vec3(0.9f, 0.6f, 0.3f), roughness, 1.0f);
        for (int i = 0; i < 200; ++i) {
            const vec3 l = dirLocal(0.05f + 0.95f * pt::rngNext(rng), 2.0f * kPi * pt::rngNext(rng));
            const vec3 v = dirLocal(0.05f + 0.95f * pt::rngNext(rng), 2.0f * kPi * pt::rngNext(rng));
            // The single-scattering lobe is reciprocal; the energy compensation factor
            // 1 + F0 (1 - E(n.v)) / E(n.v) depends on the viewer only (Turquin 2019), so divide
            // it out of both sides.
            const vec3 a = pt::specularEval(b, n, v, l);
            const vec3 c = pt::specularEval(b, n, l, v);
            const float ev = pt::ggxEss(v.z, roughness), el = pt::ggxEss(l.z, roughness);
            for (int k = 0; k < 3; ++k) {
                const float f0 = b.albedo[k];
                const float ak = a[k] / (1.0f + f0 * (1.0f - ev) / ev);
                const float ck = c[k] / (1.0f + f0 * (1.0f - el) / el);
                TV_CHECK(std::fabs(ak - ck) <= 3e-4f * std::max(1.0f, std::fabs(ak)));
            }
        }
    }
}

TV_TEST(specular_directional_albedo_bounded) {
    for (float roughness : {0.0f, 0.2f, 0.5f, 1.0f}) {
        for (float metallic : {0.0f, 0.5f, 1.0f}) {
            for (float cosV : {1.0f, 0.6f, 0.2f}) {
                if (roughness >= 1.0f && metallic == 0.0f)
                    continue; // diffuse kind: not a specular BSDF
                const pt::Bsdf b = makeBsdf(vec3(1.0f), roughness, metallic);
                const vec3 v = dirLocal(cosV, 0.0f);
                const vec3 e = albedoMc(b, v, 6000);
                for (int c = 0; c < 3; ++c) {
                    if (!(e[c] <= 1.03f))
                        std::printf("    r %g m %g cosV %g: E %g\n", double(roughness),
                                    double(metallic), double(cosV), double(e[c]));
                    TV_CHECK(e[c] <= 1.03f);
                }
            }
        }
    }
    // Smooth white metal at normal incidence: all light is reflected.
    const pt::Bsdf smooth = makeBsdf(vec3(1.0f), 0.0f, 1.0f);
    const vec3 e = albedoMc(smooth, vec3(0.0f, 0.0f, 1.0f), 20000);
    TV_CHECK(std::fabs(e.x - 1.0f) < 0.02f);
    // Quadrature agrees with the sampled estimate for a rough metal.
    const pt::Bsdf rough = makeBsdf(vec3(1.0f), 0.7f, 1.0f);
    const vec3 v = dirLocal(0.7f, 0.0f);
    const vec3 q = albedoQuad(rough, v);
    const vec3 m = albedoMc(rough, v, 40000);
    TV_CHECK(std::fabs(q.x - m.x) < 0.02f);
}

TV_TEST(specular_fresnel_dielectric) {
    const float f0 = 0.04f; // ((1.5 - 1) / (1.5 + 1))^2
    TV_CHECK(std::fabs(pt::fresnelDielectric(1.0f, 1.0f / 1.5f) - f0) < 1e-5f);
    TV_CHECK(std::fabs(pt::fresnelDielectric(1.0f, 1.5f) - f0) < 1e-5f);
    // Total internal reflection above the critical angle (sin = 1 / 1.5, cos = 0.7454).
    TV_CHECK_EQ(pt::fresnelDielectric(0.70f, 1.5f), 1.0f);
    TV_CHECK_EQ(pt::fresnelDielectric(0.0f, 1.5f), 1.0f);
    TV_CHECK(pt::fresnelDielectric(0.80f, 1.5f) < 1.0f);
    // Grazing incidence from outside reflects everything.
    TV_CHECK(std::fabs(pt::fresnelDielectric(0.0f, 1.0f / 1.5f) - 1.0f) < 1e-5f);
    for (float eta : {1.0f / 1.5f, 1.5f, 1.0f / 2.4f, 1.0f}) {
        for (int i = 0; i <= 100; ++i) {
            const float c = float(i) / 100.0f;
            const float r = pt::fresnelDielectric(c, eta);
            TV_CHECK(r >= 0.0f && r <= 1.0f);
        }
    }
    // Reciprocity of the interface: F(cosi, eta) = F(cost, 1 / eta).
    const float cosi = 0.6f;
    const float s2 = (1.0f / 1.5f) * (1.0f / 1.5f) * (1.0f - cosi * cosi);
    const float cost = std::sqrt(1.0f - s2);
    TV_CHECK(std::fabs(pt::fresnelDielectric(cosi, 1.0f / 1.5f) -
                       pt::fresnelDielectric(cost, 1.5f)) < 1e-5f);
}

namespace {

// Glass (material 1, transmission 1) and opaque (material 2) table.
struct MarchScene {
    tvtest::MaterialTable materials;
    VoxelTree tree;
    explicit MarchScene(uint32_t level) : tree(level) {
        materials[1] = makeMaterial(vec3(1.0f), 0.0f, 0.0f, 1.0f);
        materials[2] = makeMaterial(vec3(0.5f), 1.0f, 0.0f, 0.0f);
    }
    pt::GlassMarch march(vec3 origin, vec3 dir, ivec3 start) const {
        return pt::glassMarch(materials.data(), tv::voxel::TreeView(tree), origin, dir, start);
    }
};

} // namespace

TV_TEST(specular_glass_march) {
    {   // straight pane of three voxels
        MarchScene s(3);
        s.tree.fillBox({10, 5, 5}, {13, 6, 6}, attr(1));
        const auto r = s.march(vec3(10.5f, 5.5f, 5.5f), vec3(1.0f, 0.0f, 0.0f), {10, 5, 5});
        TV_CHECK(r.kind == pt::MarchKind::Exit);
        TV_CHECK(r.voxel == ivec3(12, 5, 5));
        TV_CHECK(r.nOut == ivec3(1, 0, 0));
        TV_CHECK(std::fabs(r.t - 2.5f) < 1e-5f);
        TV_CHECK(std::fabs(r.point.x - 13.0f) < 1e-5f);
    }
    {   // L-shaped run, diagonal direction (ties cross x first)
        MarchScene s(3);
        s.tree.set({10, 5, 5}, attr(1));
        s.tree.set({11, 5, 5}, attr(1));
        s.tree.set({11, 6, 5}, attr(1));
        const auto r = s.march(vec3(10.5f, 5.5f, 5.5f), vec3(1.0f, 1.0f, 0.0f), {10, 5, 5});
        TV_CHECK(r.kind == pt::MarchKind::Exit);
        TV_CHECK(r.voxel == ivec3(11, 6, 5));
        TV_CHECK(r.nOut == ivec3(1, 0, 0));
        TV_CHECK(std::fabs(r.t - 1.5f) < 1e-5f);
    }
    {   // a non-glass voxel blocks
        MarchScene s(3);
        s.tree.fillBox({10, 5, 5}, {12, 6, 6}, attr(1));
        s.tree.set({12, 5, 5}, attr(2));
        const auto r = s.march(vec3(10.5f, 5.5f, 5.5f), vec3(1.0f, 0.0f, 0.0f), {10, 5, 5});
        TV_CHECK(r.kind == pt::MarchKind::Blocked);
    }
    {   // exit at the tree boundary
        MarchScene s(3); // extent 64
        s.tree.fillBox({61, 5, 5}, {64, 6, 6}, attr(1));
        const auto r = s.march(vec3(61.5f, 5.5f, 5.5f), vec3(1.0f, 0.0f, 0.0f), {61, 5, 5});
        TV_CHECK(r.kind == pt::MarchKind::Exit);
        TV_CHECK(r.voxel == ivec3(63, 5, 5));
        TV_CHECK(std::fabs(r.t - 2.5f) < 1e-5f);
        // negative direction, down to coordinate 0
        MarchScene s2(3);
        s2.tree.fillBox({0, 5, 5}, {2, 6, 6}, attr(1));
        const auto r2 = s2.march(vec3(1.5f, 5.5f, 5.5f), vec3(-1.0f, 0.0f, 0.0f), {1, 5, 5});
        TV_CHECK(r2.kind == pt::MarchKind::Exit);
        TV_CHECK(r2.voxel == ivec3(0, 5, 5));
        TV_CHECK(r2.nOut == ivec3(-1, 0, 0));
    }
    {   // step cap
        MarchScene s(5); // extent 1024
        s.tree.fillBox({0, 5, 5}, {700, 6, 6}, attr(1));
        const auto r = s.march(vec3(0.5f, 5.5f, 5.5f), vec3(1.0f, 0.0f, 0.0f), {0, 5, 5});
        TV_CHECK(r.kind == pt::MarchKind::Capped);
        // a run that ends within the cap exits
        MarchScene s2(5);
        s2.tree.fillBox({0, 5, 5}, {400, 6, 6}, attr(1));
        const auto r2 = s2.march(vec3(0.5f, 5.5f, 5.5f), vec3(1.0f, 0.0f, 0.0f), {0, 5, 5});
        TV_CHECK(r2.kind == pt::MarchKind::Exit);
        TV_CHECK(r2.voxel == ivec3(399, 5, 5));
    }
    {   // a truncated node ahead blocks
        MarchScene s(3);
        s.tree.fillBox({8, 5, 5}, {16, 6, 6}, attr(1));
        s.tree.set({16, 5, 5}, attr(1));
        std::vector<tv::voxel::Node> nodes = s.tree.nodes();
        const tv::voxel::TreeView view(s.tree);
        const auto idx = view.nodeAt(ivec3(16, 5, 5), 2);
        TV_REQUIRE(idx.has_value());
        nodes[*idx].reserved = tv::voxel::kNodeTruncated;
        const tv::voxel::TreeView cut(nodes, s.tree.attrs(), s.tree.rootLevel());
        const auto r = pt::glassMarch(s.materials.data(), cut, vec3(8.5f, 5.5f, 5.5f),
                                      vec3(1.0f, 0.0f, 0.0f), {8, 5, 5});
        TV_CHECK(r.kind == pt::MarchKind::Blocked);
    }
}

namespace {

FrameUniforms makeFrame(const Camera& camera, uint32_t width, uint32_t height,
                        uint32_t maxBounces, vec3 sky) {
    FrameUniforms frame{};
    tv::fillCameraUniforms(camera, width, height, frame);
    frame.extent = 256;
    frame.sunDirection = vec3(0.0f, 1.0f, 0.0f);
    frame.sunRadiance = vec3{};
    frame.sunCosAngle = std::cos(0.01f);
    frame.skyZenith = sky;
    frame.skyHorizon = sky;
    frame.skyGround = sky;
    frame.maxBounces = maxBounces;
    frame.seed = 1;
    return frame;
}

vec3 meanOf(const tv::PtImage& image) {
    double s[3] = {0, 0, 0};
    for (const vec3& p : image.mean)
        for (int c = 0; c < 3; ++c)
            s[c] += double(p[c]);
    const double n = double(image.mean.size());
    return vec3(float(s[0] / n), float(s[1] / n), float(s[2] / n));
}

// A block [100, 148)^3 of `material` seen from z = 70 filling the 6x6 view (only its front
// face is visible), under a uniform sky of radiance S. Returns the image.
tv::PtImage furnace(const GpuMaterial& block, float skyRadiance, uint32_t samples,
                    uint32_t maxBounces = 16) {
    tvtest::MaterialTable materials;
    materials[1] = block;
    VoxelTree tree(4);
    tree.fillBox({100, 100, 100}, {148, 148, 148}, attr(1));
    Camera camera;
    camera.position = vec3(124.0f, 124.0f, 70.0f);
    const FrameUniforms frame = makeFrame(camera, 6, 6, maxBounces, vec3(skyRadiance));
    const tv::LightList lights = tv::buildLightList(tree, materials);
    return tv::renderReference(tree, materials, lights, frame, samples, 1);
}

} // namespace

TV_TEST(specular_furnace_diffuse_regression) {
    const auto image = furnace(makeMaterial(vec3(1.0f), 1.0f, 0.0f, 0.0f), 0.8f, 4);
    const vec3 m = meanOf(image);
    std::printf("    furnace diffuse: %g (S 0.8)\n", double(m.x));
    TV_CHECK(std::fabs(m.x - 0.8f) < 1e-4f);
}

TV_TEST(specular_furnace_smooth_metal) {
    const auto image = furnace(makeMaterial(vec3(1.0f), 0.0f, 1.0f, 0.0f), 0.8f, 24);
    const vec3 m = meanOf(image);
    std::printf("    furnace smooth metal: %g (S 0.8)\n", double(m.x));
    TV_CHECK(std::fabs(m.x - 0.8f) < 0.8f * 0.03f);
}

TV_TEST(specular_furnace_rough_metal) {
    const float S = 0.8f;
    // Energy compensation (Turquin 2019): a white metal reflects all the energy at every
    // roughness, so the furnace stays at S (single scattering alone gives 0.55-0.97 S).
    for (float r : {1.0f, 0.7f, 0.5f, 0.3f}) {
        const auto image = furnace(makeMaterial(vec3(1.0f), r, 1.0f, 0.0f), S, r >= 0.7f ? 300 : 100);
        const double m = double(meanOf(image).x);
        std::printf("    furnace rough metal r=%g: %g (S %g)\n", double(r), m, double(S));
        TV_CHECK(std::fabs(m - double(S)) < 0.03 * double(S));
    }
}

TV_TEST(specular_furnace_glass) {
    const auto image = furnace(makeMaterial(vec3(1.0f), 0.0f, 0.0f, 1.0f, 1.5f), 0.8f, 24);
    const vec3 m = meanOf(image);
    std::printf("    furnace glass: %g (S 0.8)\n", double(m.x));
    TV_CHECK(std::fabs(m.x - 0.8f) < 0.8f * 0.03f);
}

TV_TEST(specular_sun_through_glass_pane) {
    // Floor (diffuse, albedo 0.5) under a horizontal one-voxel pane at y = 10, sun straight
    // up. One counted bounce, black sky: the sunlit floor is the sun NEE times the pane's
    // albedo; with an opaque pane it is dark.
    const float a = 0.5f, paneAlbedo = 0.8f, R = 1000.0f;
    for (int variant = 0; variant < 2; ++variant) {
        tvtest::MaterialTable materials;
        materials[1] = makeMaterial(vec3(a), 1.0f, 0.0f, 0.0f);
        materials[2] = variant == 0 ? makeMaterial(vec3(paneAlbedo), 0.0f, 0.0f, 1.0f)
                                    : makeMaterial(vec3(paneAlbedo), 1.0f, 0.0f, 0.0f);
        VoxelTree tree(4);
        tree.fillBox({0, 0, 0}, {80, 1, 80}, attr(1));
        tree.fillBox({0, 10, 0}, {80, 11, 80}, attr(2));
        Camera camera;
        camera.position = vec3(20.0f, 5.0f, 0.0f);
        camera.pitch = -0.5f;
        FrameUniforms frame = makeFrame(camera, 1, 1, 1, vec3(0.0f));
        frame.sunDirection = vec3(0.0f, 1.0f, 0.0f);
        frame.sunCosAngle = 0.9999f;
        frame.sunRadiance = vec3(R);
        const tv::LightList lights = tv::buildLightList(tree, materials);
        double sum = 0.0;
        constexpr int kN = 16;
        for (int s = 0; s < kN; ++s)
            sum += double(tv::tracePathSample(tree, materials, lights, frame, 0, 0, uint32_t(s),
                                              nullptr, {}, nullptr).x);
        const double mean = sum / kN;
        const double solid = 2.0 * double(kPi) * (1.0 - 0.9999);
        const double want = double(a) / double(kPi) * double(R) * solid * (variant == 0 ? paneAlbedo : 0.0f);
        std::printf("    pane variant %d: %g (want %g)\n", variant, mean, want);
        if (variant == 0)
            TV_CHECK(std::fabs(mean - want) < 0.01 * want);
        else
            TV_CHECK(mean == 0.0);
    }
}

TV_TEST(specular_sun_disk_through_glass) {
    // A pure delta chain (camera -> glass pane -> sun) sees the sun disk: radiance R * albedo *
    // transmitted fraction (0.96^2 / (1 - 0.04^2) of the paths pass; the rest go to black sky).
    const float R = 100.0f, paneAlbedo = 0.8f;
    tvtest::MaterialTable materials;
    materials[1] = makeMaterial(vec3(paneAlbedo), 0.0f, 0.0f, 1.0f);
    VoxelTree tree(4);
    tree.fillBox({0, 0, 20}, {40, 40, 21}, attr(1));
    Camera camera;
    camera.position = vec3(20.0f, 20.0f, 5.0f);
    FrameUniforms frame = makeFrame(camera, 1, 1, 4, vec3(0.0f));
    frame.sunDirection = vec3(0.0f, 0.0f, 1.0f);
    frame.sunCosAngle = 0.99f;
    frame.sunRadiance = vec3(R);
    const tv::LightList lights = tv::buildLightList(tree, materials);
    double sum = 0.0;
    constexpr int kN = 6000;
    for (int s = 0; s < kN; ++s)
        sum += double(tv::tracePathSample(tree, materials, lights, frame, 0, 0, uint32_t(s),
                                          nullptr, {}, nullptr).x);
    const double mean = sum / kN;
    const double want = double(R) * double(paneAlbedo) * (0.96 * 0.96) / (1.0 - 0.04 * 0.04);
    std::printf("    sun through pane: %g (want %g)\n", mean, want);
    TV_CHECK(std::fabs(mean - want) < 0.04 * want);
}

TV_TEST(specular_ggx_ess_table_matches_quadrature) {
    // The stored table (shaders/common/ggx_ess.inc) against computeGgxEss within 2e-4, on a
    // subset of the grid that includes the corners and edges (the full table is checked by
    // the generator test below when TV_GGX_ESS_CHECK_ALL is set).
    constexpr int kN = int(pt::kGgxEssSize);
    const bool all = std::getenv("TV_GGX_ESS_CHECK_ALL") != nullptr;
    double worst = 0.0;
    for (int j = 0; j < kN; ++j) {
        for (int i = 0; i < kN; ++i) {
            const bool edge = i == 0 || j == 0 || i == kN - 1 || j == kN - 1;
            if (!all && !edge && !((i * 7 + j * 3) % 29 == 0))
                continue;
            const double mu = std::max(double(i) / double(kN - 1), 1e-3);
            const double want = pt::computeGgxEss(mu, double(j) / double(kN - 1));
            const float got = pt::ggxEss(float(i) / float(kN - 1), float(j) / float(kN - 1));
            const double err = std::fabs(want - double(got));
            worst = std::max(worst, err);
            if (!(err <= 2e-4))
                std::printf("    ess mu %g r %g: table %g quadrature %g\n", mu,
                            double(j) / double(kN - 1), double(got), want);
            TV_CHECK(err <= 2e-4);
        }
    }
    std::printf("    ggx ess table: worst error %g\n", worst);
}

TV_TEST(specular_ggx_ess_properties) {
    // E is in (0, 1] and E(mu, r -> 0) -> 1 (smooth surfaces keep all the energy).
    TV_CHECK(pt::ggxEss(1.0f, 0.0f) > 0.99f && pt::ggxEss(1.0f, 0.0f) <= 1.0001f);
    TV_CHECK(pt::ggxEss(0.5f, 1.0f) < 1.0f && pt::ggxEss(0.5f, 1.0f) > 0.3f);
    TV_CHECK(pt::ggxEss(1.0f, 0.5f) > pt::ggxEss(1.0f, 1.0f)); // rougher loses more energy
    // Independent check of computeGgxEss: brute-force midpoint integral over l (double D, G2).
    for (auto [mu, r] : {std::pair{0.6, 0.7}, std::pair{0.9, 0.4}}) {
        const double alpha = std::max(r * r, double(pt::kMinAlpha)), a2 = alpha * alpha;
        const double sv = std::sqrt(1.0 - mu * mu);
        const auto lam = [&](double c) { return (-1.0 + std::sqrt(1.0 + a2 * (1.0 - c * c) / (c * c))) * 0.5; };
        double sum = 0.0;
        constexpr int kT = 1500, kP = 720;
        for (int it = 0; it < kT; ++it) {
            const double th = (double(it) + 0.5) / kT * 1.5707963267948966;
            const double cl = std::cos(th), sl = std::sin(th);
            for (int ip = 0; ip < kP; ++ip) {
                const double ph = (double(ip) + 0.5) / kP * 6.283185307179586;
                const double lx = sl * std::cos(ph), lz = cl;
                double hx = lx + sv, hz = lz + mu, hy = sl * std::sin(ph);
                const double hl = std::sqrt(hx * hx + hy * hy + hz * hz);
                const double c = hz / hl;
                const double d = (1.0 - c * c) + c * c * a2;
                const double D = a2 / (3.141592653589793 * d * d);
                sum += D / (1.0 + lam(cl) + lam(mu)) / (4.0 * mu) * sl;
            }
        }
        sum *= 1.5707963267948966 / kT * 6.283185307179586 / kP;
        TV_CHECK(std::fabs(sum - pt::computeGgxEss(mu, r)) < 2e-3);
    }
}

// Regenerates shaders/common/ggx_ess.inc: TV_GGX_ESS_OUT=<path> tv_tests --filter ggx_ess_generate.
TV_TEST(specular_ggx_ess_generate) {
    const char* out = std::getenv("TV_GGX_ESS_OUT");
    if (out == nullptr)
        return;
    constexpr int kN = int(pt::kGgxEssSize);
    std::vector<double> table(size_t(kN) * size_t(kN));
    const unsigned threads = std::max(1u, std::thread::hardware_concurrency());
    std::vector<std::thread> workers;
    for (unsigned t = 0; t < threads; ++t)
        workers.emplace_back([&, t] {
            for (int k = int(t); k < kN * kN; k += int(threads)) {
                const int i = k % kN, j = k / kN;
                table[size_t(k)] = pt::computeGgxEss(std::max(double(i) / double(kN - 1), 1e-3),
                                                     double(j) / double(kN - 1));
            }
        });
    for (std::thread& w : workers)
        w.join();
    std::FILE* f = std::fopen(out, "w");
    TV_REQUIRE(f != nullptr);
    std::fprintf(f, "// Generated by the specular_ggx_ess_generate test (tests/specular_test.cpp) from\n"
                    "// pt::computeGgxEss: E(mu, roughness), row j = roughness j/31, column i = mu\n"
                    "// max(i/31, 1e-3). Do not edit.\n");
    for (int j = 0; j < kN; ++j) {
        for (int i = 0; i < kN; ++i) {
            const bool last = i == kN - 1 && j == kN - 1;
            std::fprintf(f, "%.9ef%s", table[size_t(j * kN + i)], last ? "" : ", ");
        }
        std::fprintf(f, "\n");
    }
    std::fclose(f);
}

namespace {

// Mean of channel x of an image.
double meanX(const tv::PtImage& image) {
    double s = 0.0;
    for (const vec3& p : image.mean)
        s += double(p.x);
    return s / double(image.mean.size());
}

} // namespace

TV_TEST(specular_emissive_nee_glass_no_double_count) {
    // Diffuse floor lit by a lamp above; an ior 1.0, albedo 1 glass pane (no refraction, no
    // reflection, no loss) between them changes nothing: the lamp is reached through the pane
    // by the bounce strategy with emission weight 1 and NEE is occluded by the pane (it must
    // not also walk the glass: that counted the lamp twice, 1.8x too bright).
    double mean[2] = {0.0, 0.0};
    for (int withPane = 0; withPane < 2; ++withPane) {
        tvtest::MaterialTable materials;
        materials[1] = makeMaterial(vec3(0.5f), 1.0f, 0.0f, 0.0f);
        GpuMaterial lamp = makeMaterial(vec3(0.5f), 1.0f, 0.0f, 0.0f);
        lamp.emission = vec3(50.0f);
        materials[2] = lamp;
        materials[3] = makeMaterial(vec3(1.0f), 0.0f, 0.0f, 1.0f, 1.0f);
        VoxelTree tree(4);
        tree.fillBox({0, 0, 0}, {80, 1, 80}, attr(1));
        tree.fillBox({30, 20, 30}, {50, 21, 50}, attr(2));
        if (withPane)
            tree.fillBox({0, 10, 0}, {80, 11, 80}, attr(3));
        Camera camera;
        camera.position = vec3(40.0f, 5.0f, 10.0f);
        camera.pitch = -0.35f;
        FrameUniforms frame = makeFrame(camera, 8, 8, 1, vec3(0.0f));
        const tv::LightList lights = tv::buildLightList(tree, materials);
        mean[withPane] = meanX(tv::renderReference(tree, materials, lights, frame, 600, 4));
    }
    std::printf("    lamp over floor: no pane %g, ior-1 pane %g\n", mean[0], mean[1]);
    TV_CHECK(mean[0] > 0.0);
    TV_CHECK(std::fabs(mean[1] - mean[0]) < 0.04 * mean[0]);
}

TV_TEST(specular_glass_blocked_by_opaque_voxel) {
    // White furnace (sky 0.8, diffuse albedo-1 floor, lossless glass cube, ior 1.5): the cube
    // resting on the floor and floating above it reflect the same energy (a march blocked by
    // the floor hits it from inside the glass instead of ending the path).
    double mean[2] = {0.0, 0.0};
    for (int rest = 0; rest < 2; ++rest) {
        tvtest::MaterialTable materials;
        materials[1] = makeMaterial(vec3(1.0f), 1.0f, 0.0f, 0.0f);
        materials[3] = makeMaterial(vec3(1.0f), 0.0f, 0.0f, 1.0f, 1.5f);
        VoxelTree tree(4);
        tree.fillBox({0, 0, 0}, {120, 1, 120}, attr(1));
        const int y0 = rest ? 1 : 5;
        tree.fillBox({50, y0, 50}, {70, y0 + 20, 70}, attr(3));
        Camera camera;
        camera.position = vec3(60.0f, 25.0f, 20.0f);
        camera.pitch = -0.6f;
        const FrameUniforms frame = makeFrame(camera, 12, 12, 16, vec3(0.8f));
        const tv::LightList lights = tv::buildLightList(tree, materials);
        mean[rest] = meanX(tv::renderReference(tree, materials, lights, frame, 400, 4));
    }
    std::printf("    glass cube furnace: floating %g, resting %g (S 0.8)\n", mean[0], mean[1]);
    TV_CHECK(std::fabs(mean[0] - 0.8) < 0.03);
    // The resting cube loses ~2.4%: light bounced by the floor into the glass is trapped by total
    // internal reflection and some of it exceeds kGlassEventCap (8) events (with a cap of 64 the
    // two agree to 1e-4). Before the blocked-march fix the loss was 8%.
    TV_CHECK(std::fabs(mean[1] - mean[0]) < 0.025);
}

TV_TEST(specular_glass_march_blocked_fields) {
    // A march blocked by an opaque voxel reports where: the last glass voxel, the crossed face,
    // the point, and the blocker's surface id; a truncated node has nOut == 0.
    MarchScene s(3);
    s.tree.fillBox({10, 5, 5}, {12, 6, 6}, attr(1));
    s.tree.set({12, 5, 5}, VoxelAttr{2, 77});
    const auto r = s.march(vec3(10.5f, 5.5f, 5.5f), vec3(1.0f, 0.0f, 0.0f), {10, 5, 5});
    TV_CHECK(r.kind == pt::MarchKind::Blocked);
    TV_CHECK(r.voxel == ivec3(11, 5, 5));
    TV_CHECK(r.nOut == ivec3(1, 0, 0));
    TV_CHECK(std::fabs(r.t - 1.5f) < 1e-5f && std::fabs(r.point.x - 12.0f) < 1e-5f);
    TV_CHECK(r.surface == (2u | (77u << 16)));
}
