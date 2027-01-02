#include "kernels.hpp"
#include <algorithm>
#include <array>
#include <cstring>
#include <map>
#include <mutex>
#include <variant>
#include <vector>

namespace vurigami {
using detail::require;
namespace {
void check(VkResult result, const char* action) {
    if(result!=VK_SUCCESS) throw Error(Status::vulkan_error,std::string(action)+": VkResult "+std::to_string(result));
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
    out.limits=props.properties.limits;
    if(props.properties.apiVersion<VK_API_VERSION_1_2){out.reason="Vulkan 1.2 required";return out;}
    // Also query on devices that will take the portable path.
    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};features.pNext=&f12;
    vkGetPhysicalDeviceFeatures2(physical,&features);
    out.buffer_device_address=f12.bufferDeviceAddress;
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
    VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};f11.pNext=&subgroup_features;
    features.pNext=&f11;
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
        detail::use_portable(caps);
    }
    return caps;
}

namespace detail {
struct Context {
    AttachInfo attach;
    Capabilities caps;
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
    VkPipeline pipeline(const KernelDispatch& dispatch){
        VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        mi.codeSize=dispatch.spirv_bytes;
        mi.pCode=dispatch.spirv;
        VkShaderModule module;
        check(vkCreateShaderModule(attach.device,&mi,nullptr,&module),"create shader module");
        const auto specialization=dispatch.specialization_info();
        VkPipelineShaderStageRequiredSubgroupSizeCreateInfo size{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};
        size.requiredSubgroupSize=dispatch.required_subgroup_size;
        VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        ci.layout=layout;
        ci.stage.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        ci.stage.stage=VK_SHADER_STAGE_COMPUTE_BIT;
        ci.stage.module=module;
        ci.stage.pName=dispatch.entry_point;
        ci.stage.flags=dispatch.stage_flags;
        if(size.requiredSubgroupSize) ci.stage.pNext=&size;
        if(specialization.mapEntryCount) ci.stage.pSpecializationInfo=&specialization;
        VkPipeline result=VK_NULL_HANDLE;auto status=vkCreateComputePipelines(attach.device,attach.pipeline_cache,1,&ci,nullptr,&result);
        vkDestroyShaderModule(attach.device,module,nullptr);
        if(status!=VK_SUCCESS){if(result)vkDestroyPipeline(attach.device,result,nullptr);check(status,"create compute pipeline");}
        return result;
    }
};
struct Plan {
    std::shared_ptr<Context> context;
    std::variant<KernelPlan,BdaKernelPlan> selection;
    VkPipeline pipeline=VK_NULL_HANDLE;
    const KernelDispatchPlan& dispatch() const {
        return std::visit([](const auto& k)->const KernelDispatchPlan&{return k;},selection);
    }
    void record(VkCommandBuffer,VkDescriptorSet,const VkPushConstantRange&,const void*) const;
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
    impl_->attach=attach;
    impl_->caps=query(attach.instance,attach.physical_device).with_enabled(attach.enabled);
    if(!impl_->caps.supported)throw Error(Status::unsupported_device,impl_->caps.reason);
    const bool bda=attach.addressing==Addressing::device_address;
    require(bda || attach.addressing==Addressing::descriptors,"unknown addressing mode");
    VkPipelineLayoutCreateInfo li{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    if(bda){
        detail::require_bda(impl_->caps);
        li.pPushConstantRanges=&BdaKernelPlan::push_range;
    }else{
        VkDescriptorSetLayoutCreateInfo di{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        di.bindingCount=uint32_t(KernelPlan::descriptor_layout.size());
        di.pBindings=KernelPlan::descriptor_layout.data();
        check(vkCreateDescriptorSetLayout(attach.device,&di,nullptr,&impl_->descriptors),"create descriptor layout");
        li.setLayoutCount=1;li.pSetLayouts=&impl_->descriptors;
        li.pPushConstantRanges=&KernelPlan::push_range;
    }
    li.pushConstantRangeCount=1;
    check(vkCreatePipelineLayout(attach.device,&li,nullptr,&impl_->layout),"create pipeline layout");
    if(detail::supports_reduction(impl_->caps.limits))
        impl_->reduction=impl_->pipeline(detail::reduction_dispatch(1,bda));
}

Plan Context::prepare(const Gemm& g,const PrepareOptions& options) const {
    require(impl_!=nullptr,"empty context");
    auto p=std::make_shared<detail::Plan>();
    p->context=impl_;
    if(impl_->attach.addressing==Addressing::device_address)
        p->selection=select_bda_kernel(impl_->caps,g,options);
    else
        p->selection=select_kernel(impl_->caps,g,options);
    const auto& kernel=p->dispatch();
    const auto& id=kernel.info.kernel;
    std::lock_guard<std::mutex> guard(impl_->mutex);
    auto found=impl_->pipelines.find(id);
    if(found==impl_->pipelines.end()){
        auto pipeline=impl_->pipeline(kernel.gemm);
        try{found=impl_->pipelines.emplace(id,pipeline).first;}
        catch(...){vkDestroyPipeline(impl_->attach.device,pipeline,nullptr);throw;}
    }
    p->pipeline=found->second;return Plan(p);
}
Plan::Plan(std::shared_ptr<detail::Plan> p):impl_(std::move(p)){}
const PlanInfo& Plan::info() const {require(impl_!=nullptr,"empty plan");return impl_->dispatch().info;}
Invocation::Invocation(std::shared_ptr<detail::Invocation> p):impl_(std::move(p)){}
Invocation Plan::bind(const Bindings& bindings) const {
    require(impl_!=nullptr,"empty plan");const auto& p=*impl_;const auto& ctx=*p.context;
    const auto* kernel=std::get_if<KernelPlan>(&p.selection);
    require(kernel,"bind requires a descriptor plan");
    const auto buffers=kernel->descriptors(bindings);
    auto invocation=std::make_shared<detail::Invocation>();invocation->plan=impl_;
    VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,4};VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};pi.maxSets=1;pi.poolSizeCount=1;pi.pPoolSizes=&size;
    check(vkCreateDescriptorPool(ctx.attach.device,&pi,nullptr,&invocation->pool),"create invocation descriptor pool");
    VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};ai.descriptorPool=invocation->pool;ai.descriptorSetCount=1;ai.pSetLayouts=&ctx.descriptors;
    check(vkAllocateDescriptorSets(ctx.attach.device,&ai,&invocation->set),"allocate invocation descriptors");
    std::array<VkWriteDescriptorSet,4> writes{};
    for(unsigned i=0;i<writes.size();++i){
        const auto& binding=KernelPlan::descriptor_layout[i];
        writes[i].sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet=invocation->set;
        writes[i].dstBinding=binding.binding;
        writes[i].descriptorCount=binding.descriptorCount;
        writes[i].descriptorType=binding.descriptorType;
        writes[i].pBufferInfo=&buffers[i];
    }
    vkUpdateDescriptorSets(ctx.attach.device,4,writes.data(),0,nullptr);return Invocation(invocation);
}
void Invocation::record(VkCommandBuffer command) const {
    require(impl_!=nullptr&&command,"record requires invocation and command buffer");
    const auto& p=*impl_->plan;
    const auto& kernel=std::get<KernelPlan>(p.selection);
    p.record(command,impl_->set,kernel.push_range,kernel.push_constants.data());
}
GemmArguments Plan::pack(const DeviceAddresses& addresses) const {
    require(impl_!=nullptr,"empty plan");
    const auto* kernel=std::get_if<BdaKernelPlan>(&impl_->selection);
    require(kernel,"device addresses require a device_address context");
    return kernel->pack(addresses);
}
void Plan::record(VkCommandBuffer command,const BdaPushConstants& push) const {
    require(impl_!=nullptr&&command,"record requires a plan and command buffer");
    const auto* kernel=std::get_if<BdaKernelPlan>(&impl_->selection);
    require(kernel,"device addresses require a device_address context");
    push.validate();
    impl_->record(command,VK_NULL_HANDLE,kernel->push_range,&push);
}
void detail::Plan::record(VkCommandBuffer command,VkDescriptorSet set,const VkPushConstantRange& push,
                          const void* constants) const {
    const auto& c=*context;
    const auto& kernel=dispatch();
    const auto& grid=kernel.gemm.grid;
    vkCmdBindPipeline(command,VK_PIPELINE_BIND_POINT_COMPUTE,pipeline);
    if(set)vkCmdBindDescriptorSets(command,VK_PIPELINE_BIND_POINT_COMPUTE,c.layout,0,1,&set,0,nullptr);
    vkCmdPushConstants(command,c.layout,push.stageFlags,push.offset,push.size,constants);
    vkCmdDispatch(command,grid.x,grid.y,grid.z);
    if(kernel.reduction){
        vkCmdPipelineBarrier(command,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0,1,&kernel.reduction_barrier,0,nullptr,0,nullptr);
        vkCmdBindPipeline(command,VK_PIPELINE_BIND_POINT_COMPUTE,c.reduction);
        const auto& reduce=kernel.reduction->grid;
        vkCmdDispatch(command,reduce.x,reduce.y,reduce.z);
    }
}
} // namespace vurigami
