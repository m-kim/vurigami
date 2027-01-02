#pragma once
#include <vurigami/core/gemm.hpp>
#include <webgpu/webgpu.h>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
namespace vurigami::webgpu {
enum class Status { unsupported_device, unsupported_operation, invalid_argument, webgpu_error };
class Error : public std::runtime_error { public: Status status; Error(Status s,const std::string& m):std::runtime_error(m),status(s){} };
using vurigami_layouts::Orientation;
using vurigami_layouts::InputType;
struct Gemm {
    // Gemm{m,n,k} describes packed TN. Strides are in elements.
    uint32_t m=0, n=0, k=0, lda=k, ldb=k, ldc=m;
    Orientation orientation=Orientation::TN;
    InputType input_type=InputType::FP16;
    static Gemm packed(uint32_t m,uint32_t n,uint32_t k,Orientation orientation=Orientation::TN,
                       InputType input_type=InputType::FP16) {
        const bool trans_a=orientation==Orientation::TN || orientation==Orientation::TT;
        const bool trans_b=orientation==Orientation::NT || orientation==Orientation::TT;
        return {m,n,k,trans_a?k:m,trans_b?n:k,m,orientation,input_type};
    }
};
struct BufferView { WGPUBuffer buffer=nullptr; uint64_t offset=0,bytes=0; };
struct Bindings { BufferView a,b,c,workspace; };
struct Capabilities {
    bool supported=false;
    std::string reason,family;
    uint32_t vendor_id=0,device_id=0,subgroup_size=0;
    // True for a selected FP16 to FP32 subgroup matrix configuration.
    bool subgroup_matrix=false;
    // Request SubgroupSizeControl when the matrix kernel must pin 32 lanes.
    bool requires_subgroup_size_control=false;
    // A matching matrix exists, but its subgroup limits were omitted.
    bool matrix_probe_required=false;
    uint32_t matrix_size=0; // Selected square M/N/K, or zero for portable WGSL.
};
Capabilities query(WGPUAdapter adapter);
struct AttachInfo { WGPUAdapter adapter=nullptr; WGPUDevice device=nullptr; bool allow_extrapolated_profile=false;
    // Only opt in when validating the pipeline before dispatch.
    bool probe_matrix=false;
    bool force_portable=false;
};
struct PrepareOptions {
    uint64_t workspace_limit=32ULL*1024*1024;
    bool warm_cache=false;
    // On portable devices use independent whole tiles without shared memory.
    bool portable_direct=false;
};
// a_bytes and b_bytes include the last full 32-bit word for odd input sizes.
struct PlanInfo { std::string kernel,family; uint32_t tile_m=0,tile_n=0,depth_u=0,groups=0,split_tiles=0; uint64_t workspace_bytes=0,a_bytes=0,b_bytes=0,c_bytes=0; bool extrapolated_profile=false; };
namespace detail { struct Context; struct Plan; struct Invocation; struct Access; }
class Invocation {
    std::shared_ptr<detail::Invocation> impl_;
    explicit Invocation(std::shared_ptr<detail::Invocation>); friend class Plan;
public:
    Invocation()=default;
    // Records separate producer/reduction compute passes; never submits or waits.
    void record(WGPUCommandEncoder) const;
};
class Plan {
    std::shared_ptr<detail::Plan> impl_;
    explicit Plan(std::shared_ptr<detail::Plan>); friend class Context; friend struct detail::Access;
public:
    Plan()=default; const PlanInfo& info() const;
    // Creates an immutable bind group and a small mapped-at-creation uniform buffer.
    Invocation bind(const Bindings&) const;
};
class Context {
    std::shared_ptr<detail::Context> impl_; friend struct detail::Access;
public:
    Capabilities capabilities() const;
    explicit Context(const AttachInfo&); Plan prepare(const Gemm&,const PrepareOptions& = {}) const;
};
}
