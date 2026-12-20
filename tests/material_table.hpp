#pragma once

// A GPU material table (kMaxMaterials entries, 128 KiB) held on the heap. A std::array of that
// size on the stack is too large for the 1 MiB default thread stack on Windows once a few
// tests hold one at a time. Converts implicitly to the fixed-extent spans the renderer takes.

#include <span>
#include <vector>

#include "render/gpu_types.hpp"

namespace tvtest {

class MaterialTable : public std::vector<tv::GpuMaterial> {
public:
    MaterialTable() : std::vector<tv::GpuMaterial>(tv::kMaxMaterials) {
        // Lambertian by default (M13b: roughness 1, metallic 0, transmission 0).
        for (tv::GpuMaterial& m : *this) {
            m.roughness = 1.0f;
            m.ior = 1.5f;
        }
    }

    operator std::span<const tv::GpuMaterial, tv::kMaxMaterials>() const {
        return std::span<const tv::GpuMaterial, tv::kMaxMaterials>(data(), tv::kMaxMaterials);
    }
    operator std::span<tv::GpuMaterial, tv::kMaxMaterials>() {
        return std::span<tv::GpuMaterial, tv::kMaxMaterials>(data(), tv::kMaxMaterials);
    }
};

} // namespace tvtest
