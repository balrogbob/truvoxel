#pragma once
// GPU timestamp profiler. One query pool per frame slot (2 queries per scope).
// Results for a slot are read when the slot is reused, i.e. after its fence was waited,
// so they never stall. Timestamps are written with vkCmdWriteTimestamp2 at
// VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT; raw values are masked to timestampValidBits and
// scaled by limits.timestampPeriod.
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "gpu/vk.hpp"

namespace tv {

class Context;

struct GpuTiming {
    std::string name;
    double lastMs = 0.0;     // most recent resolved value
    // Exponential moving average, alpha 0.1, seeded by the first sample. Kept per key
    // "<name>#<k>" where k is the occurrence of that name within the frame (0 for the first),
    // so repeated names smooth independently and history survives frames where a scope is absent.
    double smoothedMs = 0.0;
    uint32_t depth = 0;      // nesting depth (0 = top level)
};

class GpuProfiler {
public:
    static constexpr uint32_t kMaxScopes = 64;

    GpuProfiler(const Context& context, uint32_t frameSlots);
    ~GpuProfiler();
    GpuProfiler(const GpuProfiler&) = delete;
    GpuProfiler& operator=(const GpuProfiler&) = delete;

    // False when the queue family has timestampValidBits == 0 or timestampPeriod == 0;
    // then every other call is a no-op and timings() stays empty.
    bool supported() const { return m_supported; }

    // Call right after the slot's fence wait, at the start of recording `cmd` for that
    // slot: resolves the slot's previous results into timings(), then vkCmdResetQueryPool.
    void beginFrame(VkCommandBuffer cmd, uint32_t frameSlot);
    // Scopes may nest and must end in LIFO order; returns a scope id for endScope. Returns ~0u
    // (ignored by endScope) beyond kMaxScopes (warns once) or when beginFrame has not been
    // called for the current recording (asserts in debug builds). A scope left open drops
    // that frame's results (its end query never becomes available).
    uint32_t beginScope(VkCommandBuffer cmd, const char* name);
    void endScope(VkCommandBuffer cmd, uint32_t scope);

    // Per-scope timings of the most recently resolved frame, in beginScope order. Smoothed
    // values are kept per scope name across frames.
    const std::vector<GpuTiming>& timings() const { return m_timings; }
    // Sum of top-level (depth 0) scopes of the most recently resolved frame, smoothed.
    double totalMs() const { return m_totalMs; }

private:
    struct Slot;
    const Context& m_context;
    bool m_supported = false;
    double m_periodNs = 0.0;
    uint64_t m_validMask = 0;
    std::vector<Slot*> m_slots; // owned; implementation-defined
    uint32_t m_current = 0;
    bool m_frameBegun = false; // set by beginFrame; scopes are only recorded after it
    std::unordered_map<std::string, double> m_smoothed; // key "<name>#<occurrence>"
    std::vector<GpuTiming> m_timings;
    double m_totalMs = 0.0;
};

} // namespace tv
