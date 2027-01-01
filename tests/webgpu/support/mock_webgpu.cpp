#include "mock_webgpu.hpp"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <stdexcept>
using test::Json;
namespace mock {
std::recursive_mutex mutex;Json config,events=Json::Array{};
std::map<uint64_t,std::string> live,shader_names;std::map<std::string,uint64_t> calls,created,destroyed;
std::map<uint64_t,std::vector<uint8_t>> buffers;std::map<uint64_t,Json> groups;uint64_t next=1000;
Json empty=Json::Object{};
const Json& caps(){return config.has("caps")?config.at("caps"):empty;}
const Json& limits(){return config.has("limits")?config.at("limits"):empty;}
bool call(const char* name){return ++calls[name]&&config.has("fail")&&config.at("fail").text("function","")==name&&calls[name]==config.at("fail").integer("nth",1);}
uint64_t create(const char* kind){auto h=++next;live[h]=kind;++created[kind];return h;}
void destroy(uint64_t h,const char* kind){if(!h)return;if(!live.count(h)||live.at(h)!=kind)throw std::runtime_error("dead/double WebGPU release");live.erase(h);++destroyed[kind];}
void event(Json j){std::get<Json::Array>(events.value).push_back(std::move(j));}
void reset(const Json& c){std::lock_guard<std::recursive_mutex> guard(mutex);if(!live.empty())throw std::runtime_error("mock reset with live resources");config=c;events=Json::Array{};calls.clear();created.clear();destroyed.clear();shader_names.clear();buffers.clear();groups.clear();next=1000;}
Json snapshot(){std::lock_guard<std::recursive_mutex> guard(mutex);Json out=Json::Object{{"live",live.size()},{"events",events}};for(auto pair:{std::pair{"calls",&calls},std::pair{"created",&created},std::pair{"destroyed",&destroyed}}){Json obj=Json::Object{};for(auto& x:*pair.second)obj[x.first]=x.second;out[pair.first]=obj;}return out;}
}
#define LOCK std::lock_guard<std::recursive_mutex> guard(mock::mutex)
extern "C" {
WGPUStatus wgpuAdapterGetInfo(WGPUAdapter,WGPUAdapterInfo* p){LOCK;if(mock::call("adapter_info"))return WGPUStatus_Error;const auto& c=mock::caps();p->vendorID=uint32_t(c.integer("vendor_id",0x10de));p->deviceID=uint32_t(c.integer("device_id",0x1f15));p->subgroupMinSize=uint32_t(c.integer("subgroup_min",c.integer("subgroup_size",32)));p->subgroupMaxSize=uint32_t(c.integer("subgroup_size",32));
 if(p->nextInChain){auto* out=reinterpret_cast<WGPUAdapterPropertiesSubgroupMatrixConfigs*>(p->nextInChain);out->configCount=c.flag("matrix_shapes",true)?1:0;out->configs=nullptr;if(out->configCount){auto* s=static_cast<WGPUSubgroupMatrixConfig*>(std::calloc(1,sizeof(WGPUSubgroupMatrixConfig)));s->M=uint32_t(c.integer("matrix_m",16));s->N=uint32_t(c.integer("matrix_n",16));s->K=uint32_t(c.integer("matrix_k",16));s->componentType=static_cast<WGPUSubgroupMatrixComponentType>(c.integer("matrix_input",WGPUSubgroupMatrixComponentType_F16));s->resultComponentType=static_cast<WGPUSubgroupMatrixComponentType>(c.integer("matrix_result",WGPUSubgroupMatrixComponentType_F32));s->minSubgroupSize=uint32_t(c.integer("matrix_min",32));s->maxSubgroupSize=uint32_t(c.integer("matrix_max",32));out->configs=s;}}return WGPUStatus_Success;}
void wgpuAdapterInfoFreeMembers(WGPUAdapterInfo p){LOCK;if(p.nextInChain){auto* out=reinterpret_cast<WGPUAdapterPropertiesSubgroupMatrixConfigs*>(p.nextInChain);std::free(const_cast<WGPUSubgroupMatrixConfig*>(out->configs));}}
WGPUBool wgpuAdapterHasFeature(WGPUAdapter,WGPUFeatureName f){LOCK;mock::call("adapter_feature");return mock::caps().flag(f==WGPUFeatureName_SubgroupSizeControl?"size_control":f==WGPUFeatureName_ShaderF16?"shader_f16":f==WGPUFeatureName_Subgroups?"subgroups":"subgroup_matrix",true);}
WGPUBool wgpuDeviceHasFeature(WGPUDevice,WGPUFeatureName f){LOCK;mock::call("device_feature");const auto& e=mock::config.has("enabled")?mock::config.at("enabled"):mock::empty;return e.flag(f==WGPUFeatureName_SubgroupSizeControl?"size_control":f==WGPUFeatureName_ShaderF16?"shader_f16":f==WGPUFeatureName_Subgroups?"subgroups":"subgroup_matrix",true);}
WGPUStatus wgpuDeviceGetLimits(WGPUDevice,WGPULimits* p){LOCK;if(mock::call("device_limits"))return WGPUStatus_Error;const auto& l=mock::limits();p->maxStorageBufferBindingSize=l.integer("max_storage_buffer_range",UINT32_MAX);p->maxBufferSize=UINT64_MAX;p->minStorageBufferOffsetAlignment=uint32_t(l.integer("storage_alignment",256));p->maxComputeWorkgroupStorageSize=uint32_t(l.integer("max_shared",49152));p->maxComputeInvocationsPerWorkgroup=uint32_t(l.integer("max_invocations",1024));p->maxComputeWorkgroupSizeX=uint32_t(l.integer("max_workgroup_x",1024));p->maxComputeWorkgroupsPerDimension=uint32_t(l.integer("max_dispatch_x",65535));p->maxStorageBuffersPerShaderStage=uint32_t(l.integer("storage_bindings",8));p->maxUniformBuffersPerShaderStage=uint32_t(l.integer("uniform_bindings",12));p->maxBindingsPerBindGroup=uint32_t(l.integer("bindings",1000));p->maxUniformBufferBindingSize=l.integer("uniform_bytes",65536);return WGPUStatus_Success;}
WGPUBindGroupLayout wgpuDeviceCreateBindGroupLayout(WGPUDevice,const WGPUBindGroupLayoutDescriptor* p){LOCK;if(mock::call("create_bind_group_layout"))return nullptr;mock::event(Json::Object{{"kind","bind_group_layout"},{"bindings",p->entryCount}});return mock::handle<WGPUBindGroupLayout>(mock::create("bind_group_layout"));}
void wgpuBindGroupLayoutRelease(WGPUBindGroupLayout p){LOCK;mock::destroy(mock::id(p),"bind_group_layout");}
WGPUPipelineLayout wgpuDeviceCreatePipelineLayout(WGPUDevice,const WGPUPipelineLayoutDescriptor*){LOCK;if(mock::call("create_pipeline_layout"))return nullptr;return mock::handle<WGPUPipelineLayout>(mock::create("pipeline_layout"));}
void wgpuPipelineLayoutRelease(WGPUPipelineLayout p){LOCK;mock::destroy(mock::id(p),"pipeline_layout");}
WGPUBuffer wgpuDeviceCreateBuffer(WGPUDevice,const WGPUBufferDescriptor* p){LOCK;if(mock::call("create_buffer"))return nullptr;auto h=mock::create("buffer");mock::buffers[h].resize(size_t(p->size));return mock::handle<WGPUBuffer>(h);}
void wgpuBufferRelease(WGPUBuffer p){LOCK;auto h=mock::id(p);mock::destroy(h,"buffer");mock::buffers.erase(h);}
void* wgpuBufferGetMappedRange(WGPUBuffer p,size_t offset,size_t){LOCK;if(mock::call("map_buffer"))return nullptr;return mock::buffers.at(mock::id(p)).data()+offset;}
void wgpuBufferUnmap(WGPUBuffer){LOCK;mock::call("unmap_buffer");}
uint64_t wgpuBufferGetSize(WGPUBuffer p){LOCK;auto h=mock::id(p);if(mock::buffers.count(h))return mock::buffers.at(h).size();const auto& c=mock::config;return c.has("buffer_sizes")?c.at("buffer_sizes").integer(std::to_string(h),UINT64_MAX):UINT64_MAX;}
WGPUBufferUsage wgpuBufferGetUsage(WGPUBuffer p){LOCK;const auto& c=mock::config;return c.has("buffer_usages")?c.at("buffer_usages").integer(std::to_string(mock::id(p)),WGPUBufferUsage_Storage):WGPUBufferUsage_Storage;}
WGPUShaderModule wgpuDeviceCreateShaderModule(WGPUDevice,const WGPUShaderModuleDescriptor* p){LOCK;if(mock::call("create_shader"))return nullptr;if(mock::config.flag("capture_shader",false)){
    const auto& code=reinterpret_cast<const WGPUShaderSourceWGSL*>(p->nextInChain)->code;
    mock::event(Json::Object{{"kind","shader"},{"source",std::string(code.data,code.length)}});
 }
 auto h=mock::create("shader");mock::shader_names[h]=std::string(p->label.data,p->label.length);return mock::handle<WGPUShaderModule>(h);}
void wgpuShaderModuleRelease(WGPUShaderModule p){LOCK;mock::destroy(mock::id(p),"shader");mock::shader_names.erase(mock::id(p));}
WGPUComputePipeline wgpuDeviceCreateComputePipeline(WGPUDevice,const WGPUComputePipelineDescriptor* p){LOCK;if(mock::call("create_pipeline"))return nullptr;auto h=mock::create("pipeline");mock::shader_names[h]=mock::shader_names.at(mock::id(p->compute.module));mock::event(Json::Object{{"kind","pipeline"},{"kernel",mock::shader_names[h]}});return mock::handle<WGPUComputePipeline>(h);}
void wgpuComputePipelineRelease(WGPUComputePipeline p){LOCK;mock::destroy(mock::id(p),"pipeline");mock::shader_names.erase(mock::id(p));}
WGPUBindGroup wgpuDeviceCreateBindGroup(WGPUDevice,const WGPUBindGroupDescriptor* p){LOCK;if(mock::call("create_bind_group"))return nullptr;Json bindings=Json::Object{};for(size_t i=0;i<p->entryCount;i++){auto& e=p->entries[i];bindings[std::to_string(e.binding)]=Json::Object{{"buffer",mock::id(e.buffer)},{"offset",e.offset},{"bytes",e.size}};}auto h=mock::create("bind_group");mock::groups[h]=bindings;return mock::handle<WGPUBindGroup>(h);}
void wgpuBindGroupRelease(WGPUBindGroup p){LOCK;mock::destroy(mock::id(p),"bind_group");mock::groups.erase(mock::id(p));}
WGPUComputePassEncoder wgpuCommandEncoderBeginComputePass(WGPUCommandEncoder,const WGPUComputePassDescriptor*){LOCK;if(mock::call("begin_pass"))return nullptr;mock::event(Json::Object{{"kind","begin_pass"}});return mock::handle<WGPUComputePassEncoder>(mock::create("pass"));}
void wgpuComputePassEncoderSetPipeline(WGPUComputePassEncoder,WGPUComputePipeline p){LOCK;if(!mock::live.count(mock::id(p)))throw std::runtime_error("dead pipeline");mock::event(Json::Object{{"kind","bind_pipeline"},{"kernel",mock::shader_names.at(mock::id(p))}});}
void wgpuComputePassEncoderSetBindGroup(WGPUComputePassEncoder,uint32_t,WGPUBindGroup group,size_t,const uint32_t*){LOCK;auto bindings=mock::groups.at(mock::id(group));auto h=bindings.at("4").at("buffer").u64();Json::Array values;auto& data=mock::buffers.at(h);for(size_t i=0;i<64;i+=4){uint32_t v;std::memcpy(&v,data.data()+i,4);values.emplace_back(v);}mock::event(Json::Object{{"kind","bind_group"},{"bindings",bindings},{"params",values}});}
void wgpuComputePassEncoderDispatchWorkgroups(WGPUComputePassEncoder,uint32_t x,uint32_t y,uint32_t z){LOCK;mock::event(Json::Object{{"kind","dispatch"},{"grid",Json::Array{x,y,z}}});}
void wgpuComputePassEncoderEnd(WGPUComputePassEncoder){LOCK;mock::event(Json::Object{{"kind","end_pass"}});}
void wgpuComputePassEncoderRelease(WGPUComputePassEncoder p){LOCK;mock::destroy(mock::id(p),"pass");}
}
