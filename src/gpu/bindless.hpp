#pragma once
// Global bindless descriptor set (set 0) and the single pipeline layout every pipeline uses.
//   binding 0: STORAGE_IMAGE  [kMaxStorageImages]  (images in layout GENERAL)
//   binding 1: SAMPLED_IMAGE  [kMaxSampledImages]  (images in layout SHADER_READ_ONLY_OPTIMAL)
//   binding 2: SAMPLER        [Sampler::Count]     immutable samplers
// Bindings 0 and 1 are PARTIALLY_BOUND | UPDATE_AFTER_BIND (| UPDATE_UNUSED_WHILE_PENDING);
// the pool and layout use the UPDATE_AFTER_BIND flags. Buffers are not in the set: shaders
// reach them through buffer device addresses passed in push constants.
// Pipeline layout: set 0 + one push-constant range of kPushConstantSize bytes, stage ALL.
// GLSL side: shaders/common/bindless.glsl.
#include <cstdint>
#include <vector>

#include "gpu/vk.hpp"

namespace tv {

class Context;

class BindlessHeap {
public:
    // Upper bounds; the real capacities are clamped to device limits (see *Capacity()).
    static constexpr uint32_t kMaxStorageImages = 4096;
    static constexpr uint32_t kMaxSampledImages = 16384;
    static constexpr uint32_t kPushConstantSize = 128;
    static constexpr uint32_t kInvalidIndex = ~0u;

    enum Sampler : uint32_t { LinearClamp = 0, NearestClamp, LinearRepeat, NearestRepeat, Count };

    explicit BindlessHeap(const Context& context);
    ~BindlessHeap();
    BindlessHeap(const BindlessHeap&) = delete;
    BindlessHeap& operator=(const BindlessHeap&) = delete;

    // Write the view into a free slot (lowest free index first) and return the index.
    // Fatal when the array is full. Index 0 is valid.
    uint32_t addStorageImage(VkImageView view);
    uint32_t addSampledImage(VkImageView view);
    // Return a slot to the free list. The caller defers this (DeletionQueue) until no
    // in-flight frame can still reference the index. The descriptor is left as is
    // (PARTIALLY_BOUND makes stale-but-unused slots legal).
    void freeStorageImage(uint32_t index);
    void freeSampledImage(uint32_t index);

    // vkCmdBindDescriptorSets(set 0) with pipelineLayout() at the given bind point.
    void bind(VkCommandBuffer cmd, VkPipelineBindPoint bindPoint) const;
    // vkCmdPushConstants(stage ALL, offset 0); size <= kPushConstantSize.
    void pushConstants(VkCommandBuffer cmd, const void* data, uint32_t size) const;

    VkDescriptorSetLayout setLayout() const { return m_setLayout; }
    VkPipelineLayout pipelineLayout() const { return m_pipelineLayout; }
    VkDescriptorSet set() const { return m_set; }
    uint32_t storageCapacity() const { return m_storageCapacity; }
    uint32_t sampledCapacity() const { return m_sampledCapacity; }

private:
    const Context& m_context;
    VkSampler m_samplers[Sampler::Count]{};
    VkDescriptorSetLayout m_setLayout = VK_NULL_HANDLE;
    VkDescriptorPool m_pool = VK_NULL_HANDLE;
    VkDescriptorSet m_set = VK_NULL_HANDLE;
    VkPipelineLayout m_pipelineLayout = VK_NULL_HANDLE;
    std::vector<uint32_t> m_freeStorage; // free indices (kept as a min-ordered stack or similar)
    std::vector<uint32_t> m_freeSampled;
    uint32_t m_storageCapacity = 0; // min(kMaxStorageImages, device limits), set in the constructor
    uint32_t m_sampledCapacity = 0;
    uint32_t m_nextStorage = 0;
    uint32_t m_nextSampled = 0;
};

} // namespace tv
