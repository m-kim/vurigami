#pragma once
#include <vurigami/vulkan.hpp>

namespace vurigami::detail {
inline void require(bool condition, const char* message) {
    if(!condition) throw Error(Status::invalid_argument,message);
}
inline constexpr uint32_t reduction_threads=256;
inline bool supports_reduction(const VkPhysicalDeviceLimits& limits) {
    return limits.maxComputeWorkGroupInvocations>=reduction_threads &&
           limits.maxComputeWorkGroupSize[0]>=reduction_threads;
}
void use_portable(Capabilities&);
KernelDispatch reduction_dispatch(uint32_t groups,bool bda);
void require_bda(const Capabilities&);
} // namespace vurigami::detail
