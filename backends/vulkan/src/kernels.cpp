#include "kernels.hpp"
#include <vurigami/core/layouts.hpp>
#include <algorithm>
#include <limits>
#include <vector>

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
const uint32_t reduction_code[]={
#include "reduce_spv.inc"
};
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

KernelDispatch reduction_dispatch(uint32_t groups) {
    KernelDispatch dispatch{reduction_code,sizeof(reduction_code)};
    dispatch.grid.x=groups;
    return dispatch;
}
} // namespace detail

Capabilities Capabilities::with_enabled(const EnabledFeatures& e) const {
    auto caps=*this;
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

KernelPlan select_kernel(const Capabilities& caps,const Gemm& g,const PrepareOptions& options) {
    if(!caps.supported) throw Error(Status::unsupported_device,caps.reason);
    require(caps.matrix_size==4 || caps.matrix_size==8 || caps.matrix_size==16,"invalid matrix size");
    const vurigami_layouts::Problem problem{g.m,g.n,g.k,g.lda,g.ldb,g.ldc,g.orientation,g.input_type};
    require(problem.valid_format(),"unknown orientation or input type");
    require(g.m&&g.n&&g.k,"zero GEMM dimension");
    require(problem.valid_strides(),"invalid leading dimensions");
    if(!problem.fits_index())
        throw Error(Status::unsupported_operation,"operation exceeds 32-bit shader indexing");
    const auto a=2*problem.a_elements(),b=2*problem.b_elements(),c=4*problem.c_elements();
    const bool tn=g.orientation==Orientation::TN;
    const auto& limits=caps.limits;
    const auto reduction_groups=uint32_t((uint64_t(g.m)*g.n+detail::reduction_threads-1)/detail::reduction_threads);
    const bool can_reduce=detail::supports_reduction(limits) && reduction_groups<=limits.maxComputeWorkGroupCount[0];
    const vurigami_layouts::Plan* best=nullptr;
    std::vector<vurigami_layouts::Plan> candidates;
    bool portable=caps.matrix_size==4 || !vurigami_layouts::cooperative(g.orientation,g.input_type);
    for(;;){
        candidates=portable?vurigami_layouts::portable_plans(problem):vurigami_layouts::enumerate(problem);
        double best_score=std::numeric_limits<double>::infinity();
        for(auto& candidate:candidates){
            if(portable)vurigami_layouts::portable_geometry(candidate.kernel);
            const auto& kernel=candidate.kernel;
            if(!portable && caps.requires_subgroup_size_control && kernel.threads/32>caps.max_compute_workgroup_subgroups)continue;
            if(candidate.split_tiles && !can_reduce)continue;
            if(candidate.workspace>options.workspace_limit||candidate.workspace>limits.maxStorageBufferRange||candidate.groups>limits.maxComputeWorkGroupCount[0]||
               kernel.shared>limits.maxComputeSharedMemorySize||kernel.threads>limits.maxComputeWorkGroupInvocations||kernel.threads>limits.maxComputeWorkGroupSize[0])continue;
            double score=portable?vurigami_layouts::portable_score(candidate,options.warm_cache):vurigami_layouts::score(problem,candidate,options.warm_cache);
            if(score<best_score || (score==best_score&&best&&candidate.id<best->id)){best=&candidate;best_score=score;}
        }
        if(best || portable)break;
        // A usable matrix device may still lack a legal tile for this GEMM.
        portable=true;
    }
    if(a>limits.maxStorageBufferRange||b>limits.maxStorageBufferRange||c>limits.maxStorageBufferRange||!best)
        throw Error(Status::unsupported_operation,"no legal kernel within shape, descriptor and workspace limits");

    const auto& k=best->kernel;
    KernelPlan result;
    result.info={k.id,portable?"portable-vulkan":caps.family,k.tm,k.tn,k.depth_u,
                 best->groups,best->split_tiles,best->workspace,a,b,c,
                 portable || !tn || caps.extrapolated_profile,portable?4u:caps.matrix_size};
    result.storage_alignment=std::max<VkDeviceSize>(1,limits.minStorageBufferOffsetAlignment);
    auto& dispatch=result.gemm;
    if(portable){
        dispatch={portable_code,sizeof(portable_code)};
    }else{
        dispatch=tn?KernelDispatch{tn_code,sizeof(tn_code)}:KernelDispatch{nt_code,sizeof(nt_code)};
        result.required_features={true,true,true,true,true,true,caps.requires_subgroup_size_control};
        dispatch.stage_flags=VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
        if(caps.requires_subgroup_size_control) dispatch.required_subgroup_size=32;
    }
    // The shaders compute the transposed product. Swap both axes and operands
    // once here, so all consumers use the same shader ABI.
    dispatch.specialization={k.tn,k.tm,k.depth_u,k.wn,k.wm,8,k.threads,
                             portable?problem.portable_format():0u,result.info.matrix_size};
    dispatch.specialization_count=uint32_t(dispatch.specialization.size());
    dispatch.grid.x=best->groups;
    result.push_constants={g.n,g.m,g.k,g.ldb,g.lda,g.ldc,k.tn,k.tm,k.depth_u,2,0,best->groups,best->slots};
    if(best->split_tiles) result.reduction=detail::reduction_dispatch(reduction_groups);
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
