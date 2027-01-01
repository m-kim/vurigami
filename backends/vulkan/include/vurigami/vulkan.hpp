#pragma once
#include <vurigami/core/gemm.hpp>
#include <vulkan/vulkan.h>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>

namespace vurigami {
enum class Status { unsupported_device, unsupported_operation, invalid_argument, vulkan_error };
class Error : public std::runtime_error {
public:
    Status status;
    Error(Status s, const std::string& message) : std::runtime_error(message), status(s) {}
};
using vurigami_layouts::Orientation;
using vurigami_layouts::InputType;
struct Gemm {
    uint32_t m=0, n=0, k=0, lda=0, ldb=0, ldc=0;
    Orientation orientation=Orientation::TN;
    InputType input_type=InputType::FP16;
    // FP16 or BF16 A/B, FP32 accumulation and output.
};
struct BufferView { VkBuffer buffer=VK_NULL_HANDLE; VkDeviceSize offset=0, bytes=0; };
struct Bindings { BufferView a, b, c, workspace; };
struct EnabledFeatures {
    // Explicit declaration of features enabled when the borrowed VkDevice was created.
    // Supported features cannot be used unless the application enabled them.
    bool cooperative_matrix=false, shader_float16=false, storage_buffer_16bit=false;
    bool vulkan_memory_model=false, vulkan_memory_model_device_scope=false;
    bool compute_full_subgroups=false, subgroup_size_control=false;
};
struct Capabilities {
    bool supported=false;
    std::string reason, family;
    uint32_t vendor_id=0, device_id=0, subgroup_size=0; // Device default.
    uint32_t matrix_size=0; // 16 or 8 for cooperative matrices, 4 for portable FP32 vectors.
    bool requires_subgroup_size_control=false, extrapolated_profile=false;
    uint32_t max_compute_workgroup_subgroups=0, api_version=0;
};
Capabilities query(VkInstance instance, VkPhysicalDevice physical_device);
struct AttachInfo {
    VkInstance instance=VK_NULL_HANDLE;
    VkPhysicalDevice physical_device=VK_NULL_HANDLE;
    VkDevice device=VK_NULL_HANDLE;
    EnabledFeatures enabled;
    // Borrowed; caller externally synchronizes access shared with other pipeline builders.
    VkPipelineCache pipeline_cache=VK_NULL_HANDLE;
};
struct PrepareOptions {
    VkDeviceSize workspace_limit=32ULL*1024*1024;
    bool warm_cache=false;
};
struct PlanInfo {
    std::string kernel, family;
    uint32_t tile_m=0, tile_n=0, depth_u=0, groups=0, split_tiles=0;
    VkDeviceSize workspace_bytes=0, a_bytes=0, b_bytes=0, c_bytes=0;
    bool extrapolated_profile=false;
    uint32_t matrix_size=0;
};
namespace detail { struct Context; struct Plan; struct Invocation; }
class Invocation {
    std::shared_ptr<detail::Invocation> impl_;
    explicit Invocation(std::shared_ptr<detail::Invocation>);
    friend class Plan;
public:
    Invocation()=default;
    // Records only. Caller handles submission and dependencies before/after this operation.
    // Retain this object, all buffers and VkDevice until recorded work completes.
    void record(VkCommandBuffer command_buffer) const;
};
class Plan {
    std::shared_ptr<detail::Plan> impl_;
    explicit Plan(std::shared_ptr<detail::Plan>);
    friend class Context;
public:
    Plan()=default;
    const PlanInfo& info() const;
    // Allocates immutable descriptors. No descriptor update occurs during record().
    Invocation bind(const Bindings&) const;
};
class Context {
    std::shared_ptr<detail::Context> impl_;
public:
    explicit Context(const AttachInfo&);
    Plan prepare(const Gemm&, const PrepareOptions& = {}) const;
};
} // namespace vurigami
