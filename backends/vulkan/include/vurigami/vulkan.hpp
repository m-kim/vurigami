#pragma once
#include <vurigami/core/gemm.hpp>
#include <vulkan/vulkan.h>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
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
    // Gemm{m,n,k} describes packed TN. Strides are in elements.
    uint32_t m=0, n=0, k=0, lda=k, ldb=k, ldc=m;
    Orientation orientation=Orientation::TN;
    InputType input_type=InputType::FP16;
    // FP16 or BF16 A/B, FP32 accumulation and output.
    static Gemm packed(uint32_t m,uint32_t n,uint32_t k,Orientation orientation=Orientation::TN,
                       InputType input_type=InputType::FP16) {
        const bool trans_a=orientation==Orientation::TN || orientation==Orientation::TT;
        const bool trans_b=orientation==Orientation::NT || orientation==Orientation::TT;
        return {m,n,k,trans_a?k:m,trans_b?n:k,m,orientation,input_type};
    }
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
    VkPhysicalDeviceLimits limits{};
    // Restrict the physical-device snapshot to the features of an existing VkDevice.
    Capabilities with_enabled(const EnabledFeatures&) const;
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
    // a_bytes and b_bytes include the last full 32-bit word for odd input sizes.
    VkDeviceSize workspace_bytes=0, a_bytes=0, b_bytes=0, c_bytes=0;
    bool extrapolated_profile=false;
    uint32_t matrix_size=0;
};
// The SPIR-V is read-only library storage, valid for the lifetime of the library.
// The module, specialization values and subgroup requirements identify a pipeline.
struct KernelDispatch {
    const uint32_t* spirv=nullptr;
    std::size_t spirv_bytes=0;
    static constexpr const char* entry_point="main";
    VkDispatchIndirectCommand grid{1,1,1};
    VkPipelineShaderStageCreateFlags stage_flags=0;
    uint32_t required_subgroup_size=0; // Zero means no subgroup size override.
    std::array<uint32_t,9> specialization{}; // Indexed by constant ID.
    uint32_t specialization_count=0;
    // The returned view borrows this dispatch's specialization values.
    VkSpecializationInfo specialization_info() const &;
    VkSpecializationInfo specialization_info() const && = delete;
};

struct KernelPlan {
    PlanInfo info;
    EnabledFeatures required_features;
    KernelDispatch gemm;
    // When present, insert a compute shader write -> read barrier and dispatch
    // the reduction with the same descriptor set and push constants.
    std::optional<KernelDispatch> reduction;
    std::array<uint32_t,13> push_constants{};
    static constexpr VkPushConstantRange push_range{VK_SHADER_STAGE_COMPUTE_BIT,0,13*sizeof(uint32_t)};
    static constexpr VkMemoryBarrier reduction_barrier{
        VK_STRUCTURE_TYPE_MEMORY_BARRIER,nullptr,VK_ACCESS_SHADER_WRITE_BIT,VK_ACCESS_SHADER_READ_BIT};
    // Set 0, in binding order: B, A, C, workspace (aliases C when unused).
    static constexpr std::array<VkDescriptorSetLayoutBinding,4> descriptor_layout{{
        {0,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1,VK_SHADER_STAGE_COMPUTE_BIT,nullptr},
        {1,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1,VK_SHADER_STAGE_COMPUTE_BIT,nullptr},
        {2,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1,VK_SHADER_STAGE_COMPUTE_BIT,nullptr},
        {3,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1,VK_SHADER_STAGE_COMPUTE_BIT,nullptr}
    }};
    VkDeviceSize storage_alignment=1;
    // Validate caller-owned buffer views and return descriptor ranges without Vulkan calls.
    std::array<VkDescriptorBufferInfo,4> descriptors(const Bindings&) const;
};

// CPU-only. Reuse query()'s snapshot for any number of shapes. Before device
// creation, enable the returned required_features. For an existing device,
// pass caps.with_enabled(enabled) to restrict selection to usable features.
KernelPlan select_kernel(const Capabilities&,const Gemm&,const PrepareOptions& = {});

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
