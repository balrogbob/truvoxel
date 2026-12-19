#include "gpu/bindless.hpp"

#include <algorithm>
#include <functional>

#include "core/log.hpp"
#include "gpu/context.hpp"
#include "gpu/vk.hpp"

namespace tv {
namespace {

// Binding numbers; must match shaders/common/bindless.glsl.
constexpr uint32_t kStorageBinding = 0;
constexpr uint32_t kSampledBinding = 1;
constexpr uint32_t kSamplerBinding = 2;

constexpr VkDescriptorBindingFlags kPartialFlags = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT |
                                                   VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT |
                                                   VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT;

struct SamplerDesc {
    VkFilter filter;
    VkSamplerMipmapMode mip;
    VkSamplerAddressMode address;
    const char* name;
};

// Indexed by BindlessHeap::Sampler (LinearClamp, NearestClamp, LinearRepeat, NearestRepeat).
constexpr SamplerDesc kSamplerDescs[BindlessHeap::Sampler::Count] = {
    {VK_FILTER_LINEAR, VK_SAMPLER_MIPMAP_MODE_LINEAR, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, "bindless.sampler.linearClamp"},
    {VK_FILTER_NEAREST, VK_SAMPLER_MIPMAP_MODE_NEAREST, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
     "bindless.sampler.nearestClamp"},
    {VK_FILTER_LINEAR, VK_SAMPLER_MIPMAP_MODE_LINEAR, VK_SAMPLER_ADDRESS_MODE_REPEAT, "bindless.sampler.linearRepeat"},
    {VK_FILTER_NEAREST, VK_SAMPLER_MIPMAP_MODE_NEAREST, VK_SAMPLER_ADDRESS_MODE_REPEAT, "bindless.sampler.nearestRepeat"},
};

struct Capacity {
    uint32_t storage;
    uint32_t sampled;
};

// Array sizes for this device: the requested maxima clamped to what the device allows for
// update-after-bind descriptors, both per set and per stage. Only the image counts are
// clamped; the sampler array is fixed at BindlessHeap::Sampler::Count.
Capacity deviceCapacity(VkPhysicalDevice physicalDevice) {
    VkPhysicalDeviceDescriptorIndexingProperties indexing{};
    indexing.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_PROPERTIES;
    VkPhysicalDeviceProperties2 props2{};
    props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    props2.pNext = &indexing;
    vkGetPhysicalDeviceProperties2(physicalDevice, &props2);

    Capacity cap{};
    cap.storage = std::min({BindlessHeap::kMaxStorageImages, indexing.maxDescriptorSetUpdateAfterBindStorageImages,
                            indexing.maxPerStageDescriptorUpdateAfterBindStorageImages});
    cap.sampled = std::min({BindlessHeap::kMaxSampledImages, indexing.maxDescriptorSetUpdateAfterBindSampledImages,
                            indexing.maxPerStageDescriptorUpdateAfterBindSampledImages});
    return cap;
}

// Takes the lowest free index (free list is a min-heap), else the next never-used one.
uint32_t allocateIndex(std::vector<uint32_t>& freeList, uint32_t& next, uint32_t capacity, const char* what) {
    if (!freeList.empty()) {
        std::pop_heap(freeList.begin(), freeList.end(), std::greater<uint32_t>{});
        const uint32_t index = freeList.back();
        freeList.pop_back();
        return index;
    }
    if (next >= capacity) TV_FATAL("bindless %s array is full (%u slots)", what, capacity);
    return next++;
}

void releaseIndex(std::vector<uint32_t>& freeList, uint32_t next, uint32_t index, const char* what) {
    TV_ASSERT(index < next, "bindless %s index %u was never allocated", what, index);
#ifndef NDEBUG
    TV_ASSERT(std::find(freeList.begin(), freeList.end(), index) == freeList.end(),
              "bindless %s index %u freed twice", what, index);
#endif
    freeList.push_back(index);
    std::push_heap(freeList.begin(), freeList.end(), std::greater<uint32_t>{});
}

void writeImageSlot(VkDevice device, VkDescriptorSet set, uint32_t binding, VkDescriptorType type, uint32_t index,
                    VkImageView view, VkImageLayout layout) {
    VkDescriptorImageInfo imageInfo{};
    imageInfo.imageView = view;
    imageInfo.imageLayout = layout;

    VkWriteDescriptorSet write{};
    write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    write.dstSet = set;
    write.dstBinding = binding;
    write.dstArrayElement = index;
    write.descriptorCount = 1;
    write.descriptorType = type;
    write.pImageInfo = &imageInfo;
    vkUpdateDescriptorSets(device, 1, &write, 0, nullptr);
}

} // namespace

BindlessHeap::BindlessHeap(const Context& context) : m_context(context) {
    const VkDevice device = context.device();
    const Capacity cap = deviceCapacity(context.physicalDevice());
    if (cap.storage < kMaxStorageImages) {
        TV_LOG_WARN("bindless storage image array clamped %u -> %u (device limit)", kMaxStorageImages, cap.storage);
    }
    if (cap.sampled < kMaxSampledImages) {
        TV_LOG_WARN("bindless sampled image array clamped %u -> %u (device limit)", kMaxSampledImages, cap.sampled);
    }
    m_storageCapacity = cap.storage;
    m_sampledCapacity = cap.sampled;

    for (uint32_t i = 0; i < Sampler::Count; ++i) {
        const SamplerDesc& desc = kSamplerDescs[i];
        VkSamplerCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        info.magFilter = desc.filter;
        info.minFilter = desc.filter;
        info.mipmapMode = desc.mip;
        info.addressModeU = desc.address;
        info.addressModeV = desc.address;
        info.addressModeW = desc.address;
        info.mipLodBias = 0.0f;
        info.anisotropyEnable = VK_FALSE;
        info.maxAnisotropy = 1.0f;
        info.compareEnable = VK_FALSE;
        info.minLod = 0.0f;
        info.maxLod = VK_LOD_CLAMP_NONE;
        info.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK;
        info.unnormalizedCoordinates = VK_FALSE;
        TV_VK_CHECK(vkCreateSampler(device, &info, nullptr, &m_samplers[i]));
        context.setDebugName(VK_OBJECT_TYPE_SAMPLER, m_samplers[i], desc.name);
    }

    // Set layout: two partially bound update-after-bind image arrays plus immutable samplers.
    VkDescriptorSetLayoutBinding bindings[3]{};
    bindings[kStorageBinding].binding = kStorageBinding;
    bindings[kStorageBinding].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    bindings[kStorageBinding].descriptorCount = cap.storage;
    bindings[kStorageBinding].stageFlags = VK_SHADER_STAGE_ALL;
    bindings[kSampledBinding].binding = kSampledBinding;
    bindings[kSampledBinding].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    bindings[kSampledBinding].descriptorCount = cap.sampled;
    bindings[kSampledBinding].stageFlags = VK_SHADER_STAGE_ALL;
    bindings[kSamplerBinding].binding = kSamplerBinding;
    bindings[kSamplerBinding].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
    bindings[kSamplerBinding].descriptorCount = Sampler::Count;
    bindings[kSamplerBinding].stageFlags = VK_SHADER_STAGE_ALL;
    bindings[kSamplerBinding].pImmutableSamplers = m_samplers;

    VkDescriptorBindingFlags bindingFlags[3] = {kPartialFlags, kPartialFlags, 0};
    VkDescriptorSetLayoutBindingFlagsCreateInfo flagsInfo{};
    flagsInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO;
    flagsInfo.bindingCount = 3;
    flagsInfo.pBindingFlags = bindingFlags;

    VkDescriptorSetLayoutCreateInfo layoutInfo{};
    layoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    layoutInfo.pNext = &flagsInfo;
    layoutInfo.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT;
    layoutInfo.bindingCount = 3;
    layoutInfo.pBindings = bindings;
    TV_VK_CHECK(vkCreateDescriptorSetLayout(device, &layoutInfo, nullptr, &m_setLayout));
    context.setDebugName(VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT, m_setLayout, "bindless.setLayout");

    // Pool sized for exactly one set.
    VkDescriptorPoolSize poolSizes[3]{};
    poolSizes[0].type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    poolSizes[0].descriptorCount = cap.storage;
    poolSizes[1].type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    poolSizes[1].descriptorCount = cap.sampled;
    poolSizes[2].type = VK_DESCRIPTOR_TYPE_SAMPLER;
    poolSizes[2].descriptorCount = Sampler::Count;

    VkDescriptorPoolCreateInfo poolInfo{};
    poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    poolInfo.flags = VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT;
    poolInfo.maxSets = 1;
    poolInfo.poolSizeCount = 3;
    poolInfo.pPoolSizes = poolSizes;
    TV_VK_CHECK(vkCreateDescriptorPool(device, &poolInfo, nullptr, &m_pool));
    context.setDebugName(VK_OBJECT_TYPE_DESCRIPTOR_POOL, m_pool, "bindless.pool");

    VkDescriptorSetAllocateInfo allocInfo{};
    allocInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    allocInfo.descriptorPool = m_pool;
    allocInfo.descriptorSetCount = 1;
    allocInfo.pSetLayouts = &m_setLayout;
    TV_VK_CHECK(vkAllocateDescriptorSets(device, &allocInfo, &m_set));
    context.setDebugName(VK_OBJECT_TYPE_DESCRIPTOR_SET, m_set, "bindless.set");

    // Single pipeline layout shared by every pipeline.
    VkPushConstantRange pushRange{};
    pushRange.stageFlags = VK_SHADER_STAGE_ALL;
    pushRange.offset = 0;
    pushRange.size = kPushConstantSize;

    VkPipelineLayoutCreateInfo layoutCreate{};
    layoutCreate.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    layoutCreate.setLayoutCount = 1;
    layoutCreate.pSetLayouts = &m_setLayout;
    layoutCreate.pushConstantRangeCount = 1;
    layoutCreate.pPushConstantRanges = &pushRange;
    TV_VK_CHECK(vkCreatePipelineLayout(device, &layoutCreate, nullptr, &m_pipelineLayout));
    context.setDebugName(VK_OBJECT_TYPE_PIPELINE_LAYOUT, m_pipelineLayout, "bindless.pipelineLayout");
}

BindlessHeap::~BindlessHeap() {
    const VkDevice device = m_context.device();
    if (device == VK_NULL_HANDLE) return;
    if (m_pipelineLayout != VK_NULL_HANDLE) vkDestroyPipelineLayout(device, m_pipelineLayout, nullptr);
    if (m_pool != VK_NULL_HANDLE) vkDestroyDescriptorPool(device, m_pool, nullptr); // frees m_set
    if (m_setLayout != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(device, m_setLayout, nullptr);
    for (VkSampler sampler : m_samplers) {
        if (sampler != VK_NULL_HANDLE) vkDestroySampler(device, sampler, nullptr);
    }
}

uint32_t BindlessHeap::addStorageImage(VkImageView view) {
    TV_ASSERT(view != VK_NULL_HANDLE, "addStorageImage: null view");
    const uint32_t index = allocateIndex(m_freeStorage, m_nextStorage, m_storageCapacity, "storage image");
    writeImageSlot(m_context.device(), m_set, kStorageBinding, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, index, view,
                   VK_IMAGE_LAYOUT_GENERAL);
    return index;
}

uint32_t BindlessHeap::addSampledImage(VkImageView view) {
    TV_ASSERT(view != VK_NULL_HANDLE, "addSampledImage: null view");
    const uint32_t index = allocateIndex(m_freeSampled, m_nextSampled, m_sampledCapacity, "sampled image");
    writeImageSlot(m_context.device(), m_set, kSampledBinding, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, index, view,
                   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    return index;
}

void BindlessHeap::freeStorageImage(uint32_t index) {
    TV_ASSERT(index < m_storageCapacity, "freeStorageImage: index %u out of range (%u slots)", index,
              m_storageCapacity);
    releaseIndex(m_freeStorage, m_nextStorage, index, "storage image");
}

void BindlessHeap::freeSampledImage(uint32_t index) {
    TV_ASSERT(index < m_sampledCapacity, "freeSampledImage: index %u out of range (%u slots)", index,
              m_sampledCapacity);
    releaseIndex(m_freeSampled, m_nextSampled, index, "sampled image");
}

void BindlessHeap::bind(VkCommandBuffer cmd, VkPipelineBindPoint bindPoint) const {
    vkCmdBindDescriptorSets(cmd, bindPoint, m_pipelineLayout, 0, 1, &m_set, 0, nullptr);
}

void BindlessHeap::pushConstants(VkCommandBuffer cmd, const void* data, uint32_t size) const {
    TV_ASSERT(size > 0 && size <= kPushConstantSize && size % 4 == 0,
              "pushConstants: size %u must be a multiple of 4 in (0, %u]", size, kPushConstantSize);
    vkCmdPushConstants(cmd, m_pipelineLayout, VK_SHADER_STAGE_ALL, 0, size, data);
}

} // namespace tv
