#include "kernels.hpp"
#include <vurigami/core/layouts.hpp>
#include <algorithm>
#include <type_traits>

namespace vurigami {
using detail::require;
namespace {
const uint32_t tn_code[]={
#include "tn_spv.inc"
};
const uint32_t nt_code[]={
#include "nt_spv.inc"
};
const uint32_t portable_code[]={
#include "portable_spv.inc"
};
const uint32_t edge_code[]={
#include "edge_spv.inc"
};
const uint32_t reduction_code[]={
#include "reduce_spv.inc"
};
const uint32_t tn_bda[]={
#include "tn_bda_spv.inc"
};
const uint32_t nt_bda[]={
#include "nt_bda_spv.inc"
};
const uint32_t portable_bda[]={
#include "portable_bda_spv.inc"
};
const uint32_t edge_bda[]={
#include "edge_bda_spv.inc"
};
const uint32_t reduction_bda[]={
#include "reduce_bda_spv.inc"
};

template<std::size_t N>
KernelDispatch module(const uint32_t (&code)[N]) {
    return {code,sizeof(code)};
}
}

namespace detail {
void use_portable(Capabilities& caps){
    caps.supported=true;
    caps.matrix_size=4;
    caps.family="portable-vulkan";
    caps.extrapolated_profile=true;
    caps.requires_subgroup_size_control=false;
    caps.max_compute_workgroup_subgroups=0;
}

void require_bda(const Capabilities& caps) {
    if(!caps.buffer_device_address)
        throw Error(Status::unsupported_device,"bufferDeviceAddress is unavailable or disabled");
    if(caps.limits.maxPushConstantsSize<BdaKernelPlan::push_range.size)
        throw Error(Status::unsupported_device,"insufficient push constant space for device addresses");
}

KernelDispatch reduction_dispatch(uint32_t groups,bool bda) {
    auto dispatch=bda?module(reduction_bda):module(reduction_code);
    dispatch.grid.x=groups;
    return dispatch;
}
} // namespace detail

Capabilities Capabilities::with_enabled(const EnabledFeatures& e) const {
    auto caps=*this;
    caps.buffer_device_address=buffer_device_address && e.buffer_device_address;
    if(supported && matrix_size!=4 &&
       (!e.cooperative_matrix || !e.shader_float16 || !e.storage_buffer_16bit ||
        !e.vulkan_memory_model || !e.vulkan_memory_model_device_scope ||
        !e.compute_full_subgroups || (requires_subgroup_size_control && !e.subgroup_size_control))){
        detail::use_portable(caps);
        caps.reason="Portable 4x4 selected. Required cooperative matrix features were not enabled.";
    }
    return caps;
}

VkSpecializationInfo KernelDispatch::specialization_info() const & {
    if(!specialization_count) return {};
    static constexpr auto entries=[] {
        std::array<VkSpecializationMapEntry,9> map{};
        for(uint32_t i=0;i<map.size();++i) map[i]={i,i*4,4};
        return map;
    }();
    return {specialization_count,entries.data(),specialization_count*sizeof(uint32_t),specialization.data()};
}

template<class Result>
static Result select(const Capabilities& caps,const Gemm& g,const PrepareOptions& options) {
    constexpr bool bda=std::is_same_v<Result,BdaKernelPlan>;
    if(!caps.supported) throw Error(Status::unsupported_device,caps.reason);
    if constexpr(bda)detail::require_bda(caps);
    require(caps.matrix_size==4 || caps.matrix_size==8 || caps.matrix_size==16,"invalid matrix size");
    const vurigami_layouts::Problem problem{g.m,g.n,g.k,g.lda,g.ldb,g.ldc,g.orientation,g.input_type};
    require(problem.valid_format(),"unknown orientation or input type");
    require(g.m&&g.n&&g.k,"zero GEMM dimension");
    require(problem.valid_strides(),"invalid leading dimensions");
    if(!problem.fits_index())
        throw Error(Status::unsupported_operation,"operation exceeds 32-bit shader indexing");
    const auto a=problem.a_bytes(),b=problem.b_bytes(),c=4*problem.c_elements();
    const bool tn=g.orientation==Orientation::TN;
    const auto& limits=caps.limits;
    const auto reduction_groups=uint32_t((uint64_t(g.m)*g.n+detail::reduction_threads-1)/detail::reduction_threads);
    const bool can_reduce=detail::supports_reduction(limits) && reduction_groups<=limits.maxComputeWorkGroupCount[0];
    const auto best=vurigami_layouts::select_plan(problem,caps.matrix_size!=4,false,options.warm_cache,
        limits.maxComputeWorkGroupCount[0],[&](const vurigami_layouts::Plan& candidate){
            const auto& kernel=candidate.kernel;
            if(!kernel.portable() && caps.requires_subgroup_size_control &&
               kernel.threads/32>caps.max_compute_workgroup_subgroups)return false;
            if(candidate.split_tiles && !can_reduce)return false;
            if(candidate.workspace>options.workspace_limit || (!bda && candidate.workspace>limits.maxStorageBufferRange))return false;
            return kernel.shared<=limits.maxComputeSharedMemorySize &&
                   kernel.threads<=limits.maxComputeWorkGroupInvocations &&
                   kernel.threads<=limits.maxComputeWorkGroupSize[0];
        });
    if(!best || (!bda && std::max({a,b,c})>limits.maxStorageBufferRange))
        throw Error(Status::unsupported_operation,"no legal kernel within shape, device and workspace limits");

    const auto& k=best->kernel;
    const bool portable=k.portable();
    Result result;
    result.info={k.id,portable?"portable-vulkan":caps.family,k.tm,k.tn,k.depth_u,
                 best->groups,best->split_tiles,best->workspace,a,b,c,
                 portable || !tn || caps.extrapolated_profile,portable?4u:caps.matrix_size};
    if constexpr(!bda)result.storage_alignment=std::max<VkDeviceSize>(1,limits.minStorageBufferOffsetAlignment);
    auto& dispatch=result.gemm;
    if(k.guarded()){
        dispatch=bda?module(edge_bda):module(edge_code);
    }else if(portable){
        dispatch=bda?module(portable_bda):module(portable_code);
    }else{
        dispatch=tn?(bda?module(tn_bda):module(tn_code)):(bda?module(nt_bda):module(nt_code));
        result.required_features={true,true,true,true,true,true,caps.requires_subgroup_size_control};
        dispatch.stage_flags=VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
        if(caps.requires_subgroup_size_control) dispatch.required_subgroup_size=32;
    }
    result.required_features.buffer_device_address=bda;
    // Both shader variants compute the transposed product.
    dispatch.specialization={k.tn,k.tm,k.depth_u,k.wn,k.wm,8,k.threads,
                             portable?problem.portable_format():0u,result.info.matrix_size};
    dispatch.specialization_count=uint32_t(dispatch.specialization.size());
    dispatch.grid.x=best->groups;
    const std::array<uint32_t,13> shape{g.n,g.m,g.k,g.ldb,g.lda,g.ldc,k.tn,k.tm,k.depth_u,2,0,best->groups,best->slots};
    if constexpr(bda)result.shape=shape;
    else result.push_constants=shape;
    if(best->split_tiles) result.reduction=detail::reduction_dispatch(reduction_groups,bda);
    return result;
}

KernelPlan select_kernel(const Capabilities& caps,const Gemm& g,const PrepareOptions& options) {
    return select<KernelPlan>(caps,g,options);
}

BdaKernelPlan select_bda_kernel(const Capabilities& caps,const Gemm& g,const PrepareOptions& options) {
    return select<BdaKernelPlan>(caps,g,options);
}

void BdaPushConstants::validate() const {
    require(arguments && arguments%alignof(GemmArguments)==0,"missing or misaligned GEMM argument address");
    require(arguments<=UINT64_MAX-sizeof(GemmArguments),"GEMM argument address range overflow");
}

GemmArguments BdaKernelPlan::pack(const DeviceAddresses& addresses) const {
    require(gemm.spirv,"empty BDA kernel plan");
    const std::array<VkDeviceAddress,4> start{addresses.a,addresses.b,addresses.c,addresses.workspace};
    const std::array<VkDeviceSize,4> bytes{info.a_bytes,info.b_bytes,info.c_bytes,info.workspace_bytes};
    const std::array<VkDeviceSize,4> alignment{input_alignment(),input_alignment(),output_alignment,workspace_alignment};
    for(unsigned i=0;i<start.size();++i){
        if(!bytes[i])continue;
        require(start[i]!=0,"missing buffer device address");
        require(start[i]%alignment[i]==0,"misaligned buffer device address");
        require(start[i]<=UINT64_MAX-bytes[i],"device address range overflow");
        // A and B may alias. C and active workspace must be disjoint from all earlier ranges.
        if(i>=2)for(unsigned j=0;j<i;++j)
            require(start[i]>=start[j]+bytes[j] || start[j]>=start[i]+bytes[i],
                    "writable device address ranges overlap");
    }
    GemmArguments result{addresses.a,addresses.b,addresses.c,info.workspace_bytes?addresses.workspace:0};
    std::copy(shape.begin(),shape.end(),result.parameters);
    return result;
}

std::array<VkDescriptorBufferInfo,4> KernelPlan::descriptors(const Bindings& bindings) const {
    std::array<BufferView,4> views{bindings.b,bindings.a,bindings.c,bindings.workspace};
    std::array<VkDeviceSize,4> bytes{info.b_bytes,info.a_bytes,info.c_bytes,info.workspace_bytes};
    // A direct-store plan still has a statically declared, unused scratch binding.
    if(!bytes[3]){views[3]=bindings.c;bytes[3]=4;}
    for(unsigned i=0;i<4;++i){
        require(views[i].buffer&&views[i].bytes>=bytes[i],"missing or undersized buffer view");
        require(views[i].offset%storage_alignment==0,"buffer offset violates minStorageBufferOffsetAlignment");
        require(views[i].offset<=UINT64_MAX-bytes[i],"buffer view address overflow");
    }
    auto overlaps=[&](unsigned i,unsigned j){return views[i].buffer==views[j].buffer&&views[i].offset<views[j].offset+bytes[j]&&views[j].offset<views[i].offset+bytes[i];};
    require(!overlaps(0,2)&&!overlaps(1,2),"output must not overlap inputs");
    if(info.workspace_bytes)require(!overlaps(0,3)&&!overlaps(1,3)&&!overlaps(2,3),"workspace must not overlap operands");
    std::array<VkDescriptorBufferInfo,4> buffers{};
    for(unsigned i=0;i<buffers.size();++i) buffers[i]={views[i].buffer,views[i].offset,bytes[i]};
    return buffers;
}
} // namespace vurigami
