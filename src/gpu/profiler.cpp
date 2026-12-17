#include "gpu/profiler.hpp"

#include <algorithm>
#include <array>
#include <string>
#include <unordered_map>
#include <utility>

#include "core/log.hpp"
#include "gpu/context.hpp"

namespace tv {

namespace {

constexpr uint32_t kQueriesPerSlot = 2 * GpuProfiler::kMaxScopes;
constexpr uint32_t kNoScope = ~0u;
constexpr double kSmoothing = 0.1; // EMA alpha for GpuTiming::smoothedMs and totalMs

} // namespace

// Per frame slot: one timestamp query pool plus the scope bookkeeping for the frame that
// was recorded into it. Results are read back in beginFrame, after the slot's fence wait.
struct GpuProfiler::Slot {
    VkQueryPool pool = VK_NULL_HANDLE;
    std::vector<std::string> names;  // scope names in beginScope order
    std::vector<uint32_t> depths;    // nesting depth of each scope
    uint32_t count = 0;              // scopes recorded in this slot's pool
    std::vector<uint32_t> openScopes; // scope indices begun but not ended, outermost first
};

GpuProfiler::GpuProfiler(const Context& context, uint32_t frameSlots) : m_context(context) {
    TV_ASSERT(frameSlots > 0, "profiler needs at least one frame slot");
    const uint32_t validBits = context.timestampValidBits();
    const float period = context.timestampPeriodNs();
    m_supported = validBits != 0 && period > 0.0f;
    if (!m_supported) {
        TV_LOG_INFO("GPU timestamps unsupported on this queue family; profiler disabled");
        return;
    }
    m_periodNs = static_cast<double>(period);
    m_validMask = validBits >= 64 ? ~uint64_t{0} : (uint64_t{1} << validBits) - 1;

    VkQueryPoolCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    info.queryType = VK_QUERY_TYPE_TIMESTAMP;
    info.queryCount = kQueriesPerSlot;

    m_slots.reserve(frameSlots);
    for (uint32_t i = 0; i < frameSlots; ++i) {
        Slot* slot = new Slot();
        m_slots.push_back(slot);
        TV_VK_CHECK(vkCreateQueryPool(context.device(), &info, nullptr, &slot->pool));
    }
}

GpuProfiler::~GpuProfiler() {
    // The owning Context must still be alive; it waits for the device to go idle on destruction
    // only after this, so the pools are not in use when they are destroyed here.
    for (Slot* slot : m_slots) {
        if (slot->pool != VK_NULL_HANDLE)
            vkDestroyQueryPool(m_context.device(), slot->pool, nullptr);
        delete slot;
    }
}

void GpuProfiler::beginFrame(VkCommandBuffer cmd, uint32_t frameSlot) {
    if (!m_supported)
        return;
    TV_ASSERT(frameSlot < m_slots.size(), "profiler frame slot %u out of range", frameSlot);
    m_current = frameSlot;
    m_frameBegun = true;
    Slot& slot = *m_slots[frameSlot];

    if (slot.count > 0) {
        // The fence for this slot has been waited, so its queries are normally complete.
        // Without WAIT, a not-ready result simply drops this frame's timings.
        const uint32_t queryCount = 2 * slot.count;
        std::array<uint64_t, kQueriesPerSlot> results{};
        const VkResult result = vkGetQueryPoolResults(
            m_context.device(), slot.pool, 0, queryCount, queryCount * sizeof(uint64_t),
            results.data(), sizeof(uint64_t), VK_QUERY_RESULT_64_BIT);
        if (result == VK_SUCCESS) {
            const bool hadPrevious = !m_timings.empty();
            std::vector<GpuTiming> timings;
            timings.reserve(slot.count);
            std::unordered_map<std::string, uint32_t> occurrences; // per name, within this frame
            double topLevelMs = 0.0;
            for (uint32_t i = 0; i < slot.count; ++i) {
                const uint64_t begin = results[2 * i] & m_validMask;
                const uint64_t end = results[2 * i + 1] & m_validMask;
                // Subtraction is modulo 2^64, masking makes it modulo 2^validBits (counter wrap).
                const uint64_t ticks = (end - begin) & m_validMask;

                GpuTiming timing;
                timing.name = slot.names[i];
                timing.depth = slot.depths[i];
                timing.lastMs = static_cast<double>(ticks) * m_periodNs * 1e-6;

                // Smoothing history is per "<name>#<occurrence>", so it survives frames in which
                // a scope is absent and repeated names do not share one average.
                const uint32_t occurrence = occurrences[timing.name]++;
                const std::string key = timing.name + "#" + std::to_string(occurrence);
                const auto [smoothed, inserted] = m_smoothed.try_emplace(key, timing.lastMs);
                if (!inserted)
                    smoothed->second += kSmoothing * (timing.lastMs - smoothed->second);
                timing.smoothedMs = smoothed->second;

                if (timing.depth == 0)
                    topLevelMs += timing.lastMs;
                timings.push_back(std::move(timing));
            }
            m_totalMs = hadPrevious ? m_totalMs + kSmoothing * (topLevelMs - m_totalMs) : topLevelMs;
            m_timings = std::move(timings);
        } else if (result != VK_NOT_READY) {
            TV_FATAL("vkGetQueryPoolResults failed: %s", vkResultString(result));
        }
    }

    vkCmdResetQueryPool(cmd, slot.pool, 0, kQueriesPerSlot);
    slot.names.clear();
    slot.depths.clear();
    slot.count = 0;
    slot.openScopes.clear();
}

uint32_t GpuProfiler::beginScope(VkCommandBuffer cmd, const char* name) {
    if (!m_supported)
        return kNoScope;
    if (!m_frameBegun) {
#ifndef NDEBUG
        TV_ASSERT(false, "GpuProfiler::beginScope called before beginFrame");
#endif
        return kNoScope;
    }
    Slot& slot = *m_slots[m_current];
    if (slot.count >= kMaxScopes) {
        static bool warned = false;
        if (!warned) {
            warned = true;
            TV_LOG_WARN("GPU profiler: more than %u scopes in one frame; extra scopes are dropped",
                        kMaxScopes);
        }
        return kNoScope;
    }
    const uint32_t index = slot.count++;
    slot.names.emplace_back(name != nullptr ? name : "");
    slot.depths.push_back(static_cast<uint32_t>(slot.openScopes.size()));
    slot.openScopes.push_back(index);
    vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, slot.pool, 2 * index);
    return index;
}

void GpuProfiler::endScope(VkCommandBuffer cmd, uint32_t scope) {
    if (!m_supported || scope == kNoScope)
        return;
    Slot& slot = *m_slots[m_current];
    TV_ASSERT(scope < slot.count, "profiler scope %u was not begun this frame", scope);

    const auto open = std::find(slot.openScopes.rbegin(), slot.openScopes.rend(), scope);
    if (open == slot.openScopes.rend()) {
        static bool warned = false;
        if (!warned) {
            warned = true;
            TV_LOG_WARN("GPU profiler: endScope(%u) for a scope that is not open; ignored", scope);
        }
        return;
    }
    if (open != slot.openScopes.rbegin()) {
        // Scopes opened after `scope` are still open. Pop down to `scope`: those inner scopes
        // never get an end timestamp, so this frame's results are dropped as not ready.
        static bool warned = false;
        if (!warned) {
            warned = true;
            TV_LOG_WARN("GPU profiler: scopes must end in LIFO order; closing scope %u dropped "
                        "the scopes opened inside it",
                        scope);
        }
    }
    slot.openScopes.erase(open.base() - 1, slot.openScopes.end());
    vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, slot.pool, 2 * scope + 1);
}

} // namespace tv
