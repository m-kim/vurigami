#include <vurigami/vulkan.hpp>
#include <vurigami/core/portable.hpp>
#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <map>
#include <mutex>
#include <vector>

namespace vurigami {
namespace {
void check(VkResult result, const char* action) {
    if(result!=VK_SUCCESS) throw Error(Status::vulkan_error,std::string(action)+": VkResult "+std::to_string(result));
}
void require(bool condition, const char* message) {
    if(!condition) throw Error(Status::invalid_argument,message);
}
const uint32_t tn_code[]={
#include "tn_spv.inc"
};
const uint32_t nt_code[]={
#include "nt_spv.inc"
};
const uint32_t portable_code[]={
#include "portable_spv.inc"
};
void use_portable(Capabilities& caps){
    caps.supported=true;
    caps.matrix_size=4;
    caps.family="portable-vulkan";
    caps.extrapolated_profile=true;
    caps.requires_subgroup_size_control=false;
    caps.max_compute_workgroup_subgroups=0;
}
const uint32_t reduction_code[]={
#include "reduce_spv.inc"
};
VkDeviceSize extent(uint32_t outer,uint32_t stride,uint32_t element_bytes) {
    return uint64_t(outer)*stride*element_bytes;
}
}

static Capabilities probe_matrix(VkInstance instance,VkPhysicalDevice physical) {
    require(instance && physical,"query requires instance and physical device");
    Capabilities out;
    VkPhysicalDeviceSubgroupProperties subgroup{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
    VkPhysicalDeviceSubgroupSizeControlProperties sizes{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES};
    VkPhysicalDeviceCooperativeMatrixPropertiesKHR matrix{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_PROPERTIES_KHR};
    VkPhysicalDeviceProperties2 props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};props.pNext=&subgroup;
    vkGetPhysicalDeviceProperties2(physical,&props);
    out.vendor_id=props.properties.vendorID;out.device_id=props.properties.deviceID;out.subgroup_size=subgroup.subgroupSize;
    out.api_version=props.properties.apiVersion;
    if(props.properties.apiVersion<VK_API_VERSION_1_2){out.reason="Vulkan 1.2 required";return out;}
    if(!(subgroup.supportedStages&VK_SHADER_STAGE_COMPUTE_BIT) || !(subgroup.supportedOperations&VK_SUBGROUP_FEATURE_BASIC_BIT)){
        out.reason="32-lane compute subgroups with basic operations required";return out;
    }
    uint32_t count=0;check(vkEnumerateDeviceExtensionProperties(physical,nullptr,&count,nullptr),"enumerate extensions");
    std::vector<VkExtensionProperties> extensions(count);
    check(vkEnumerateDeviceExtensionProperties(physical,nullptr,&count,extensions.data()),"enumerate extensions");
    bool found=false,subgroup_extension=false;
    for(const auto& e:extensions){found|=!std::strcmp(e.extensionName,VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);subgroup_extension|=!std::strcmp(e.extensionName,VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME);}
    if(!found){out.reason="VK_KHR_cooperative_matrix required";return out;}
    if(props.properties.apiVersion<VK_API_VERSION_1_3&&!subgroup_extension){out.reason="VK_EXT_subgroup_size_control or Vulkan 1.3 required";return out;}
    props.pNext=&sizes;sizes.pNext=&matrix;
    vkGetPhysicalDeviceProperties2(physical,&props);
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR cm{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
    VkPhysicalDeviceSubgroupSizeControlFeatures subgroup_features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES};subgroup_features.pNext=&cm;
    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};f12.pNext=&subgroup_features;
    VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};f11.pNext=&f12;
    VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};features.pNext=&f11;
    vkGetPhysicalDeviceFeatures2(physical,&features);
    if(!(matrix.cooperativeMatrixSupportedStages&VK_SHADER_STAGE_COMPUTE_BIT)){
        out.reason="compute cooperative matrices required";return out;
    }
    out.requires_subgroup_size_control=subgroup.subgroupSize!=32;
    if(out.requires_subgroup_size_control){
        if(!subgroup_features.subgroupSizeControl || sizes.minSubgroupSize>32 || sizes.maxSubgroupSize<32 ||
           !(sizes.requiredSubgroupSizeStages&VK_SHADER_STAGE_COMPUTE_BIT)){
            out.reason="cannot request 32-lane compute subgroups";return out;
        }
        out.max_compute_workgroup_subgroups=sizes.maxComputeWorkgroupSubgroups;
    }
    if(!subgroup_features.computeFullSubgroups){out.reason="computeFullSubgroups required for cooperative-matrix pipelines";return out;}
    if(!cm.cooperativeMatrix || !f12.shaderFloat16 || !f11.storageBuffer16BitAccess || !f12.vulkanMemoryModel || !f12.vulkanMemoryModelDeviceScope){
        out.reason="required FP16 storage/arithmetic and Vulkan memory-model features absent";return out;
    }
    auto get=reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>(vkGetInstanceProcAddr(instance,"vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));
    if(!get){out.reason="cooperative matrix query unavailable";return out;}
    check(get(physical,&count,nullptr),"query matrix shapes");
    std::vector<VkCooperativeMatrixPropertiesKHR> shapes(count);
    for(auto& s:shapes)s.sType=VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
    check(get(physical,&count,shapes.data()),"query matrix shapes");
    for(const auto& s:shapes){
        if((s.MSize==16 || s.MSize==8) && s.NSize==s.MSize && s.KSize==s.MSize &&
           s.AType==VK_COMPONENT_TYPE_FLOAT16_KHR && s.BType==VK_COMPONENT_TYPE_FLOAT16_KHR &&
           s.CType==VK_COMPONENT_TYPE_FLOAT32_KHR && s.ResultType==VK_COMPONENT_TYPE_FLOAT32_KHR &&
           s.scope==VK_SCOPE_SUBGROUP_KHR && !s.saturatingAccumulation)
            out.matrix_size=std::max(out.matrix_size,s.MSize);
    }
    out.supported=out.matrix_size!=0;
    out.reason=out.supported?"supported":"16x16x16 or 8x8x8 FP16/FP32 subgroup matrix operations required";
    out.extrapolated_profile=out.vendor_id!=0x10de || out.device_id!=0x1f15 || out.matrix_size!=16;
    out.family=out.extrapolated_profile?"vulkan-cooperative-matrix":"nvidia-sm75-10de-1f15";
    return out;
}

Capabilities query(VkInstance instance,VkPhysicalDevice physical){
    auto caps=probe_matrix(instance,physical);
    if(!caps.supported && caps.api_version>=VK_API_VERSION_1_2){
        caps.reason="Portable 4x4 selected. "+caps.reason;
        use_portable(caps);
    }
    return caps;
}

namespace detail {
struct Context {
    AttachInfo attach;
    Capabilities caps;
    VkPhysicalDeviceProperties properties{};
    VkDescriptorSetLayout descriptors=VK_NULL_HANDLE;
    VkPipelineLayout layout=VK_NULL_HANDLE;
    VkPipeline reduction=VK_NULL_HANDLE;
    std::map<std::string,VkPipeline> pipelines;
    std::mutex mutex;
    ~Context(){
        for(auto& p:pipelines)vkDestroyPipeline(attach.device,p.second,nullptr);
        if(reduction)vkDestroyPipeline(attach.device,reduction,nullptr);
        if(layout)vkDestroyPipelineLayout(attach.device,layout,nullptr);
        if(descriptors)vkDestroyDescriptorSetLayout(attach.device,descriptors,nullptr);
    }
    VkPipeline pipeline(const uint32_t* code,size_t bytes,const vurigami_layouts::Plan* plan,bool transpose=false){
        const bool portable=code==portable_code;
        VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};mi.codeSize=bytes;mi.pCode=code;
        VkShaderModule module;check(vkCreateShaderModule(attach.device,&mi,nullptr,&module),"create shader module");
        std::array<uint32_t,9> values{};std::array<VkSpecializationMapEntry,9> entries{};
        if(plan){const auto& c=plan->kernel;values={c.tn,c.tm,c.depth_u,c.wn,c.wm,8,c.threads,transpose?1u:0u,portable?4u:caps.matrix_size};}
        for(uint32_t i=0;i<9;++i)entries[i]={i,i*4,4};
        VkSpecializationInfo specialization{uint32_t(entries.size()),entries.data(),sizeof(values),values.data()};
        VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        ci.stage.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;ci.stage.stage=VK_SHADER_STAGE_COMPUTE_BIT;ci.stage.module=module;ci.stage.pName="main";
        ci.stage.pSpecializationInfo=plan?&specialization:nullptr;ci.layout=layout;
        VkPipelineShaderStageRequiredSubgroupSizeCreateInfo size{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};
        size.requiredSubgroupSize=32;
        if(plan && !portable && caps.requires_subgroup_size_control)ci.stage.pNext=&size;
        if(plan && !portable)ci.stage.flags=VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
        VkPipeline result=VK_NULL_HANDLE;auto status=vkCreateComputePipelines(attach.device,attach.pipeline_cache,1,&ci,nullptr,&result);
        vkDestroyShaderModule(attach.device,module,nullptr);
        if(status!=VK_SUCCESS){if(result)vkDestroyPipeline(attach.device,result,nullptr);check(status,"create compute pipeline");}
        return result;
    }
};
struct Plan {
    std::shared_ptr<Context> context;
    Gemm problem;
    PlanInfo info;
    vurigami_layouts::Plan selection;
    VkPipeline pipeline=VK_NULL_HANDLE;
};
struct Invocation {
    std::shared_ptr<Plan> plan;
    VkDescriptorPool pool=VK_NULL_HANDLE;
    VkDescriptorSet set=VK_NULL_HANDLE;
    ~Invocation(){if(pool)vkDestroyDescriptorPool(plan->context->attach.device,pool,nullptr);}
};
}

Context::Context(const AttachInfo& attach):impl_(std::make_shared<detail::Context>()) {
    require(attach.device!=VK_NULL_HANDLE,"attach requires a live logical device");
    impl_->attach=attach;impl_->caps=query(attach.instance,attach.physical_device);
    if(!impl_->caps.supported)throw Error(Status::unsupported_device,impl_->caps.reason);
    const auto& e=attach.enabled;
    if(!e.cooperative_matrix || !e.shader_float16 || !e.storage_buffer_16bit || !e.vulkan_memory_model ||
       !e.vulkan_memory_model_device_scope || !e.compute_full_subgroups ||
       (impl_->caps.requires_subgroup_size_control && !e.subgroup_size_control))
        use_portable(impl_->caps);
    vkGetPhysicalDeviceProperties(attach.physical_device,&impl_->properties);
    std::array<VkDescriptorSetLayoutBinding,4> bindings{};
    for(uint32_t i=0;i<4;++i)bindings[i]={i,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1,VK_SHADER_STAGE_COMPUTE_BIT,nullptr};
    VkDescriptorSetLayoutCreateInfo di{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};di.bindingCount=4;di.pBindings=bindings.data();
    check(vkCreateDescriptorSetLayout(attach.device,&di,nullptr,&impl_->descriptors),"create descriptor layout");
    VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT,0,52};
    VkPipelineLayoutCreateInfo li{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};li.setLayoutCount=1;li.pSetLayouts=&impl_->descriptors;li.pushConstantRangeCount=1;li.pPushConstantRanges=&push;
    check(vkCreatePipelineLayout(attach.device,&li,nullptr,&impl_->layout),"create pipeline layout");
    // The fixed reduction shader needs 256 lanes. Smaller devices can still use direct plans.
    const auto& limits=impl_->properties.limits;
    if(limits.maxComputeWorkGroupInvocations>=256 && limits.maxComputeWorkGroupSize[0]>=256)
        impl_->reduction=impl_->pipeline(reduction_code,sizeof(reduction_code),nullptr);
}

Plan Context::prepare(const Gemm& g,const PrepareOptions& options) const {
    require(impl_!=nullptr,"empty context");
    require(g.orientation==Orientation::TN||g.orientation==Orientation::NT,"unknown orientation");
    require(g.m&&g.n&&g.k,"zero GEMM dimension");
    const bool tn=g.orientation==Orientation::TN;
    require(g.lda>=(tn?g.k:g.m)&&g.ldb>=(tn?g.k:g.n)&&g.ldc>=g.m,"invalid leading dimensions");
    // Reject overflow before invoking the historical 32-bit indexing model.
    if(uint64_t(tn?g.m:g.k)*g.lda>UINT32_MAX||uint64_t(tn?g.n:g.k)*g.ldb>UINT32_MAX||uint64_t(g.n)*g.ldc>UINT32_MAX)
        throw Error(Status::unsupported_operation,"operation exceeds 32-bit shader indexing");
    const auto a=extent(tn?g.m:g.k,g.lda,2),b=extent(tn?g.n:g.k,g.ldb,2),c=extent(g.n,g.ldc,4);
    auto o=tn?vurigami_layouts::Orientation::TN:vurigami_layouts::Orientation::NT;
    vurigami_layouts::Problem problem{g.m,g.n,g.k,g.lda,g.ldb,g.ldc,o};
    const auto& limits=impl_->properties.limits;
    const vurigami_layouts::Plan* best=nullptr;
    std::vector<vurigami_layouts::Plan> candidates;
    bool portable=impl_->caps.matrix_size==4;
    for(;;){
        candidates=portable?vurigami_layouts::portable_plans(problem):vurigami_layouts::enumerate(problem);
        double best_score=std::numeric_limits<double>::infinity();
        for(auto& candidate:candidates){
            if(portable)vurigami_layouts::portable_geometry(candidate.kernel);
            const auto& kernel=candidate.kernel;
            if(!portable && impl_->caps.requires_subgroup_size_control && kernel.threads/32>impl_->caps.max_compute_workgroup_subgroups)continue;
            if(candidate.split_tiles && !impl_->reduction)continue;
            if(candidate.workspace>options.workspace_limit||candidate.workspace>limits.maxStorageBufferRange||candidate.groups>limits.maxComputeWorkGroupCount[0]||
               kernel.shared>limits.maxComputeSharedMemorySize||kernel.threads>limits.maxComputeWorkGroupInvocations||kernel.threads>limits.maxComputeWorkGroupSize[0]||
               (candidate.split_tiles&&(uint64_t(g.m)*g.n+255)/256>limits.maxComputeWorkGroupCount[0]))continue;
            double score=portable?vurigami_layouts::portable_score(candidate,options.warm_cache):vurigami_layouts::score(problem,candidate,options.warm_cache);
            if(score<best_score || (score==best_score&&best&&candidate.id<best->id)){best=&candidate;best_score=score;}
        }
        if(best || portable)break;
        // A usable matrix device may still lack a legal tile for this GEMM.
        portable=true;
    }
    if(a>limits.maxStorageBufferRange||b>limits.maxStorageBufferRange||c>limits.maxStorageBufferRange||!best)
        throw Error(Status::unsupported_operation,"no legal kernel within shape, descriptor and workspace limits");
    auto p=std::make_shared<detail::Plan>();p->context=impl_;p->problem=g;p->selection=*best;
    p->info={best->kernel.id,portable?"portable-vulkan":impl_->caps.family,best->kernel.tm,best->kernel.tn,best->kernel.depth_u,best->groups,best->split_tiles,best->workspace,a,b,c,portable || !tn || impl_->caps.extrapolated_profile,portable?4u:impl_->caps.matrix_size};
    std::lock_guard<std::mutex> guard(impl_->mutex);
    auto found=impl_->pipelines.find(best->kernel.id);
    if(found==impl_->pipelines.end()){
        auto pipeline=portable?impl_->pipeline(portable_code,sizeof(portable_code),best,!tn):
                      tn?impl_->pipeline(tn_code,sizeof(tn_code),best):impl_->pipeline(nt_code,sizeof(nt_code),best);
        try{found=impl_->pipelines.emplace(best->kernel.id,pipeline).first;}
        catch(...){vkDestroyPipeline(impl_->attach.device,pipeline,nullptr);throw;}
    }
    p->pipeline=found->second;return Plan(p);
}
Plan::Plan(std::shared_ptr<detail::Plan> p):impl_(std::move(p)){}
const PlanInfo& Plan::info() const {require(impl_!=nullptr,"empty plan");return impl_->info;}
Invocation::Invocation(std::shared_ptr<detail::Invocation> p):impl_(std::move(p)){}
Invocation Plan::bind(const Bindings& bindings) const {
    require(impl_!=nullptr,"empty plan");const auto& p=*impl_;const auto& ctx=*p.context;
    const auto alignment=ctx.properties.limits.minStorageBufferOffsetAlignment;
    std::array<BufferView,4> views{bindings.b,bindings.a,bindings.c,bindings.workspace};
    std::array<VkDeviceSize,4> bytes{p.info.b_bytes,p.info.a_bytes,p.info.c_bytes,p.info.workspace_bytes};
    // A direct-store plan still has a statically declared, unused scratch binding.
    if(!bytes[3]){views[3]=bindings.c;bytes[3]=4;}
    for(unsigned i=0;i<4;++i){
        require(views[i].buffer&&views[i].bytes>=bytes[i],"missing or undersized buffer view");
        require(views[i].offset%alignment==0,"buffer offset violates minStorageBufferOffsetAlignment");
        require(views[i].offset<=UINT64_MAX-bytes[i],"buffer view address overflow");
    }
    auto overlaps=[&](unsigned i,unsigned j){return views[i].buffer==views[j].buffer&&views[i].offset<views[j].offset+bytes[j]&&views[j].offset<views[i].offset+bytes[i];};
    require(!overlaps(0,2)&&!overlaps(1,2),"output must not overlap inputs");
    if(p.info.workspace_bytes)require(!overlaps(0,3)&&!overlaps(1,3)&&!overlaps(2,3),"workspace must not overlap operands");
    auto invocation=std::make_shared<detail::Invocation>();invocation->plan=impl_;
    VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,4};VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};pi.maxSets=1;pi.poolSizeCount=1;pi.pPoolSizes=&size;
    check(vkCreateDescriptorPool(ctx.attach.device,&pi,nullptr,&invocation->pool),"create invocation descriptor pool");
    VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};ai.descriptorPool=invocation->pool;ai.descriptorSetCount=1;ai.pSetLayouts=&ctx.descriptors;
    check(vkAllocateDescriptorSets(ctx.attach.device,&ai,&invocation->set),"allocate invocation descriptors");
    std::array<VkDescriptorBufferInfo,4> buffers{};std::array<VkWriteDescriptorSet,4> writes{};
    for(unsigned i=0;i<4;++i){buffers[i]={views[i].buffer,views[i].offset,bytes[i]};writes[i].sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;writes[i].dstSet=invocation->set;writes[i].dstBinding=i;writes[i].descriptorCount=1;writes[i].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;writes[i].pBufferInfo=&buffers[i];}
    vkUpdateDescriptorSets(ctx.attach.device,4,writes.data(),0,nullptr);return Invocation(invocation);
}
void Invocation::record(VkCommandBuffer command) const {
    require(impl_!=nullptr&&command,"record requires invocation and command buffer");
    const auto& p=*impl_->plan;const auto& c=*p.context;const auto& g=p.problem;const auto& s=p.selection;
    uint32_t push[]{g.n,g.m,g.k,g.ldb,g.lda,g.ldc,s.kernel.tn,s.kernel.tm,s.kernel.depth_u,2,0,s.groups,s.slots};
    vkCmdBindPipeline(command,VK_PIPELINE_BIND_POINT_COMPUTE,p.pipeline);
    vkCmdBindDescriptorSets(command,VK_PIPELINE_BIND_POINT_COMPUTE,c.layout,0,1,&impl_->set,0,nullptr);
    vkCmdPushConstants(command,c.layout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(push),push);
    vkCmdDispatch(command,s.groups,1,1);
    if(s.split_tiles){
        VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};barrier.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;barrier.dstAccessMask=VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(command,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,0,1,&barrier,0,nullptr,0,nullptr);
        vkCmdBindPipeline(command,VK_PIPELINE_BIND_POINT_COMPUTE,c.reduction);
        vkCmdDispatch(command,uint32_t((uint64_t(g.m)*g.n+255)/256),1,1);
    }
}
} // namespace vurigami
