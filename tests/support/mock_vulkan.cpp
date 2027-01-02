#include "mock_vulkan.hpp"
#include <algorithm>
#include <array>
#include <cstring>
#include <map>
#include <mutex>
#include <set>
#include <stdexcept>
namespace mock {
std::recursive_mutex mutex;
Json config=Json::Object{},events=Json::Array{};
std::map<std::string,uint64_t> calls,created,destroyed;
std::map<uint64_t,std::string> live,shaders;
std::map<uint64_t,uint64_t> set_pools;
std::map<uint64_t,Json> descriptors;
uint64_t next=1000;
void reset(const Json& c){std::lock_guard<std::recursive_mutex> guard(mutex);if(!live.empty())throw std::runtime_error("mock reset with live resources");config=c;events=Json::Array{};calls.clear();created.clear();destroyed.clear();shaders.clear();set_pools.clear();descriptors.clear();next=1000;}
bool call(const std::string& name){++calls[name];return config.has("fail")&&config.at("fail").text("function","")==name&&calls[name]==config.at("fail").integer("nth",1);}
uint64_t create(const std::string& kind){auto h=++next;live[h]=kind;++created[kind];return h;}
void destroy(uint64_t h,const char* kind){if(!h)return;if(!live.count(h)||live.at(h)!=kind)throw std::runtime_error("invalid or double Vulkan destruction");live.erase(h);++destroyed[kind];}
void event(Json j){std::get<Json::Array>(events.value).push_back(std::move(j));}
Json snapshot(){std::lock_guard<std::recursive_mutex> guard(mutex);Json out=Json::Object{{"events",events},{"live",live.size()}};for(auto pair:{std::pair{"calls",&calls},std::pair{"created",&created},std::pair{"destroyed",&destroyed}}){Json object=Json::Object{};for(auto& item:*pair.second)object[item.first]=item.second;out[pair.first]=object;}return out;}
void clear_events(){std::lock_guard<std::recursive_mutex> guard(mutex);events=Json::Array{};}
const Json& caps(){static Json empty=Json::Object{};return config.has("caps")?config.at("caps"):empty;}
const Json& limits(){static Json empty=Json::Object{};return config.has("limits")?config.at("limits"):empty;}
const uint32_t tn[]={
#include "tn_spv.inc"
};
const uint32_t nt[]={
#include "nt_spv.inc"
};
const uint32_t portable[]={
#include "portable_spv.inc"
};
const uint32_t edge[]={
#include "edge_spv.inc"
};
const uint32_t reduce[]={
#include "reduce_spv.inc"
};
}
#define LOCK std::lock_guard<std::recursive_mutex> guard(mock::mutex)
extern "C" {
VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceProperties(VkPhysicalDevice,VkPhysicalDeviceProperties* p){LOCK;mock::call("properties");*p={};const auto& c=mock::caps();const auto& l=mock::limits();p->apiVersion=uint32_t(c.integer("api_version",VK_API_VERSION_1_3));p->vendorID=uint32_t(c.integer("vendor_id",0x10de));p->deviceID=uint32_t(c.integer("device_id",0x1f15));
 p->limits.maxPushConstantsSize=uint32_t(l.integer("max_push_constants",128));p->limits.maxStorageBufferRange=uint32_t(l.integer("max_storage_buffer_range",UINT32_MAX));p->limits.minStorageBufferOffsetAlignment=l.integer("storage_alignment",256);p->limits.maxComputeSharedMemorySize=uint32_t(l.integer("max_shared",49152));p->limits.maxComputeWorkGroupInvocations=uint32_t(l.integer("max_invocations",1024));p->limits.maxComputeWorkGroupSize[0]=uint32_t(l.integer("max_workgroup_x",1024));p->limits.maxComputeWorkGroupCount[0]=uint32_t(l.integer("max_dispatch_x",65535));}
VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceProperties2(VkPhysicalDevice d,VkPhysicalDeviceProperties2* p){LOCK;vkGetPhysicalDeviceProperties(d,&p->properties);for(auto* q=static_cast<VkBaseOutStructure*>(p->pNext);q;q=q->pNext)if(q->sType==VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES){auto* s=reinterpret_cast<VkPhysicalDeviceSubgroupProperties*>(q);s->subgroupSize=uint32_t(mock::caps().integer("subgroup_size",32));s->supportedStages=uint32_t(mock::caps().integer("subgroup_stages",VK_SHADER_STAGE_COMPUTE_BIT));s->supportedOperations=uint32_t(mock::caps().integer("subgroup_operations",VK_SUBGROUP_FEATURE_BASIC_BIT));}
 else if(q->sType==VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_PROPERTIES_KHR)
    reinterpret_cast<VkPhysicalDeviceCooperativeMatrixPropertiesKHR*>(q)->cooperativeMatrixSupportedStages=mock::caps().integer("matrix_stages",VK_SHADER_STAGE_COMPUTE_BIT);
 else if(q->sType==VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES){
    auto* sizes=reinterpret_cast<VkPhysicalDeviceSubgroupSizeControlProperties*>(q);
    sizes->minSubgroupSize=mock::caps().integer("min_subgroup_size",32);
    sizes->maxSubgroupSize=mock::caps().integer("max_subgroup_size",64);
    sizes->requiredSubgroupSizeStages=mock::caps().integer("required_size_stages",VK_SHADER_STAGE_COMPUTE_BIT);
    sizes->maxComputeWorkgroupSubgroups=mock::caps().integer("max_subgroups",32);
 }
}
VKAPI_ATTR VkResult VKAPI_CALL vkEnumerateDeviceExtensionProperties(VkPhysicalDevice,const char*,uint32_t* count,VkExtensionProperties* out){LOCK;if(mock::call("extensions"))return VK_ERROR_OUT_OF_HOST_MEMORY;std::vector<const char*> names;if(mock::caps().flag("cooperative_matrix_extension",true))names.push_back(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);if(mock::caps().flag("subgroup_control_extension",true))names.push_back(VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME);if(!out){*count=uint32_t(names.size());return VK_SUCCESS;}uint32_t size=std::min(*count,uint32_t(names.size()));for(uint32_t i=0;i<size;++i){out[i]={};std::strcpy(out[i].extensionName,names[i]);}*count=size;return VK_SUCCESS;}
VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceFeatures2(VkPhysicalDevice,VkPhysicalDeviceFeatures2* p){LOCK;mock::call("features");auto flag=[](const char* key){return mock::caps().flag(key,true)?VK_TRUE:VK_FALSE;};for(auto* q=static_cast<VkBaseOutStructure*>(p->pNext);q;q=q->pNext){if(q->sType==VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES)reinterpret_cast<VkPhysicalDeviceVulkan11Features*>(q)->storageBuffer16BitAccess=flag("storage_buffer_16bit");else if(q->sType==VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES){auto* f=reinterpret_cast<VkPhysicalDeviceVulkan12Features*>(q);f->bufferDeviceAddress=flag("buffer_device_address");f->shaderFloat16=flag("shader_float16");f->vulkanMemoryModel=flag("vulkan_memory_model");f->vulkanMemoryModelDeviceScope=flag("vulkan_memory_model_device_scope");}else if(q->sType==VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES){
    auto* f=reinterpret_cast<VkPhysicalDeviceSubgroupSizeControlFeatures*>(q);
    f->computeFullSubgroups=flag("compute_full_subgroups");
    f->subgroupSizeControl=mock::caps().flag("subgroup_size_control",false);
 }else if(q->sType==VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR)reinterpret_cast<VkPhysicalDeviceCooperativeMatrixFeaturesKHR*>(q)->cooperativeMatrix=flag("cooperative_matrix");}}
VKAPI_ATTR VkResult VKAPI_CALL mock_matrix(VkPhysicalDevice,uint32_t* count,VkCooperativeMatrixPropertiesKHR* out){LOCK;if(mock::call("matrix_shapes"))return VK_ERROR_OUT_OF_HOST_MEMORY;const auto& c=mock::caps();if(!out){*count=c.flag("matrix_shapes",true)?(c.flag("also_16",false)?2:1):0;return VK_SUCCESS;}if(*count){auto& s=*out;s.MSize=uint32_t(c.integer("matrix_m",16));s.NSize=uint32_t(c.integer("matrix_n",16));s.KSize=uint32_t(c.integer("matrix_k",16));s.AType=static_cast<VkComponentTypeKHR>(c.integer("matrix_a",VK_COMPONENT_TYPE_FLOAT16_KHR));s.BType=static_cast<VkComponentTypeKHR>(c.integer("matrix_b",VK_COMPONENT_TYPE_FLOAT16_KHR));s.CType=static_cast<VkComponentTypeKHR>(c.integer("matrix_c",VK_COMPONENT_TYPE_FLOAT32_KHR));s.ResultType=static_cast<VkComponentTypeKHR>(c.integer("matrix_result",VK_COMPONENT_TYPE_FLOAT32_KHR));s.scope=static_cast<VkScopeKHR>(c.integer("matrix_scope",VK_SCOPE_SUBGROUP_KHR));s.saturatingAccumulation=c.flag("saturating",false)?VK_TRUE:VK_FALSE;
 if(*count==2){out[1]=s;out[1].MSize=out[1].NSize=out[1].KSize=16;}}return VK_SUCCESS;}
VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetInstanceProcAddr(VkInstance,const char* name){LOCK;mock::call("get_proc");if(std::strcmp(name,"vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR")==0&&mock::caps().flag("matrix_query",true))return reinterpret_cast<PFN_vkVoidFunction>(mock_matrix);return nullptr;}
VKAPI_ATTR VkResult VKAPI_CALL vkCreateDescriptorSetLayout(VkDevice,const VkDescriptorSetLayoutCreateInfo* p,const VkAllocationCallbacks*,VkDescriptorSetLayout* out){LOCK;if(mock::call("create_descriptor_layout"))return VK_ERROR_OUT_OF_HOST_MEMORY;*out=mock::handle<VkDescriptorSetLayout>(mock::create("descriptor_layout"));mock::event(test::Json::Object{{"kind","descriptor_layout"},{"bindings",p->bindingCount}});return VK_SUCCESS;}
VKAPI_ATTR void VKAPI_CALL vkDestroyDescriptorSetLayout(VkDevice,VkDescriptorSetLayout h,const VkAllocationCallbacks*){LOCK;mock::call("destroy_descriptor_layout");mock::destroy(mock::id(h),"descriptor_layout");}
VKAPI_ATTR VkResult VKAPI_CALL vkCreatePipelineLayout(VkDevice,const VkPipelineLayoutCreateInfo* p,const VkAllocationCallbacks*,VkPipelineLayout* out){LOCK;if(mock::call("create_pipeline_layout"))return VK_ERROR_OUT_OF_HOST_MEMORY;*out=mock::handle<VkPipelineLayout>(mock::create("pipeline_layout"));mock::event(test::Json::Object{{"kind","pipeline_layout"},{"set_count",p->setLayoutCount},{"push_bytes",p->pPushConstantRanges[0].size}});return VK_SUCCESS;}
VKAPI_ATTR void VKAPI_CALL vkDestroyPipelineLayout(VkDevice,VkPipelineLayout h,const VkAllocationCallbacks*){LOCK;mock::call("destroy_pipeline_layout");mock::destroy(mock::id(h),"pipeline_layout");}
VKAPI_ATTR VkResult VKAPI_CALL vkCreateShaderModule(VkDevice,const VkShaderModuleCreateInfo* p,const VkAllocationCallbacks*,VkShaderModule* out){LOCK;if(mock::call("create_shader"))return VK_ERROR_OUT_OF_HOST_MEMORY;auto h=mock::create("shader");*out=mock::handle<VkShaderModule>(h);mock::shaders[h]=p->codeSize==sizeof(mock::tn)&&!std::memcmp(p->pCode,mock::tn,p->codeSize)?"TN":p->codeSize==sizeof(mock::nt)&&!std::memcmp(p->pCode,mock::nt,p->codeSize)?"NT":p->codeSize==sizeof(mock::reduce)&&!std::memcmp(p->pCode,mock::reduce,p->codeSize)?"reduce":p->codeSize==sizeof(mock::portable)&&!std::memcmp(p->pCode,mock::portable,p->codeSize)?"portable":p->codeSize==sizeof(mock::edge)&&!std::memcmp(p->pCode,mock::edge,p->codeSize)?"edge":"unknown";return VK_SUCCESS;}
VKAPI_ATTR void VKAPI_CALL vkDestroyShaderModule(VkDevice,VkShaderModule h,const VkAllocationCallbacks*){LOCK;mock::call("destroy_shader");mock::destroy(mock::id(h),"shader");}
VKAPI_ATTR VkResult VKAPI_CALL vkCreateComputePipelines(VkDevice,VkPipelineCache cache,uint32_t n,const VkComputePipelineCreateInfo* p,const VkAllocationCallbacks*,VkPipeline* out){LOCK;bool fail=mock::call("create_pipeline");for(uint32_t i=0;i<n;++i){out[i]=(!fail||mock::config.flag("partial_pipeline",false))?mock::handle<VkPipeline>(mock::create("pipeline")):VK_NULL_HANDLE;test::Json values=test::Json::Array{};if(p[i].stage.pSpecializationInfo){const auto& s=*p[i].stage.pSpecializationInfo;for(uint32_t j=0;j<s.mapEntryCount;++j){uint32_t value;std::memcpy(&value,static_cast<const unsigned char*>(s.pData)+s.pMapEntries[j].offset,4);std::get<test::Json::Array>(values.value).push_back(value);}}
 auto* size=static_cast<const VkPipelineShaderStageRequiredSubgroupSizeCreateInfo*>(p[i].stage.pNext);
 mock::event(test::Json::Object{{"kind","pipeline"},{"required_size",size?size->requiredSubgroupSize:0},{"shader",mock::shaders.at(mock::id(p[i].stage.module))},{"full_subgroups",bool(p[i].stage.flags&VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT)},{"specialization",values},{"cache",mock::id(cache)}});}return fail?VK_ERROR_OUT_OF_HOST_MEMORY:VK_SUCCESS;}
VKAPI_ATTR void VKAPI_CALL vkDestroyPipeline(VkDevice,VkPipeline h,const VkAllocationCallbacks*){LOCK;mock::call("destroy_pipeline");mock::destroy(mock::id(h),"pipeline");}
VKAPI_ATTR VkResult VKAPI_CALL vkCreateDescriptorPool(VkDevice,const VkDescriptorPoolCreateInfo*,const VkAllocationCallbacks*,VkDescriptorPool* out){LOCK;if(mock::call("create_pool"))return VK_ERROR_OUT_OF_HOST_MEMORY;*out=mock::handle<VkDescriptorPool>(mock::create("pool"));return VK_SUCCESS;}
VKAPI_ATTR void VKAPI_CALL vkDestroyDescriptorPool(VkDevice,VkDescriptorPool h,const VkAllocationCallbacks*){LOCK;mock::call("destroy_pool");auto id=mock::id(h);for(auto it=mock::set_pools.begin();it!=mock::set_pools.end();){if(it->second==id){mock::destroy(it->first,"set");mock::descriptors.erase(it->first);it=mock::set_pools.erase(it);}else ++it;}mock::destroy(id,"pool");}
VKAPI_ATTR VkResult VKAPI_CALL vkAllocateDescriptorSets(VkDevice,const VkDescriptorSetAllocateInfo* p,VkDescriptorSet* out){LOCK;if(mock::call("allocate_sets"))return VK_ERROR_OUT_OF_HOST_MEMORY;for(uint32_t i=0;i<p->descriptorSetCount;++i){auto h=mock::create("set");mock::set_pools[h]=mock::id(p->descriptorPool);out[i]=mock::handle<VkDescriptorSet>(h);}return VK_SUCCESS;}
VKAPI_ATTR void VKAPI_CALL vkUpdateDescriptorSets(VkDevice,uint32_t count,const VkWriteDescriptorSet* p,uint32_t,const VkCopyDescriptorSet*){LOCK;mock::call("update_sets");for(uint32_t i=0;i<count;++i){auto set=mock::id(p[i].dstSet);if(!mock::live.count(set))throw std::runtime_error("descriptor update after destruction");if(!mock::descriptors.count(set))mock::descriptors[set]=test::Json::Object{};auto b=*p[i].pBufferInfo;mock::descriptors[set][std::to_string(p[i].dstBinding)]=test::Json::Object{{"buffer",mock::id(b.buffer)},{"offset",b.offset},{"bytes",b.range}};}}
VKAPI_ATTR void VKAPI_CALL vkCmdBindPipeline(VkCommandBuffer,VkPipelineBindPoint,VkPipeline h){LOCK;mock::call("cmd_pipeline");if(!mock::live.count(mock::id(h)))throw std::runtime_error("record references dead pipeline");mock::event(test::Json::Object{{"kind","bind_pipeline"}});}
VKAPI_ATTR void VKAPI_CALL vkCmdBindDescriptorSets(VkCommandBuffer,VkPipelineBindPoint,VkPipelineLayout,uint32_t,uint32_t count,const VkDescriptorSet* sets,uint32_t,const uint32_t*){LOCK;mock::call("cmd_descriptors");if(count!=1)throw std::runtime_error("unexpected descriptor set count");mock::event(test::Json::Object{{"kind","bind_descriptors"},{"bindings",mock::descriptors.at(mock::id(*sets))}});}
VKAPI_ATTR void VKAPI_CALL vkCmdPushConstants(VkCommandBuffer,VkPipelineLayout,VkShaderStageFlags,uint32_t,uint32_t bytes,const void* data){LOCK;mock::call("cmd_push");test::Json::Array values;for(uint32_t i=0;i<bytes;i+=4){
 uint32_t word;std::memcpy(&word,static_cast<const unsigned char*>(data)+i,4);values.emplace_back(word);
}mock::event(test::Json::Object{{"kind","push"},{"values",values}});}
VKAPI_ATTR void VKAPI_CALL vkCmdDispatch(VkCommandBuffer,uint32_t x,uint32_t y,uint32_t z){LOCK;mock::call("cmd_dispatch");mock::event(test::Json::Object{{"kind","dispatch"},{"grid",test::Json::Array{x,y,z}}});}
VKAPI_ATTR void VKAPI_CALL vkCmdPipelineBarrier(VkCommandBuffer,VkPipelineStageFlags src,VkPipelineStageFlags dst,VkDependencyFlags,uint32_t count,const VkMemoryBarrier* barriers,uint32_t,const VkBufferMemoryBarrier*,uint32_t,const VkImageMemoryBarrier*){LOCK;mock::call("cmd_barrier");mock::event(test::Json::Object{{"kind","barrier"},{"src_stage",src},{"dst_stage",dst},{"src_access",count?barriers[0].srcAccessMask:0},{"dst_access",count?barriers[0].dstAccessMask:0}});}
}
