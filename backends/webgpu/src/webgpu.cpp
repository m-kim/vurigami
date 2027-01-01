#include <vurigami/webgpu.hpp>
#include "backend.hpp"
#include <vurigami/core/portable.hpp>
#include "shaders.hpp"
#include "shader_source.hpp"
#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <map>
#include <mutex>
#include <vector>
#ifdef __EMSCRIPTEN__
#include <emscripten.h>
// The pinned Emdawn bridge copies M/N/K and types but omits the two
// subgroup bounds. Read them from the same adapter and config index.
EM_JS(int, vurigami_matrix_lanes, (WGPUAdapter adapter, size_t index, int fixed), {
    if (typeof WebGPU === 'undefined') return -1;
    const a = WebGPU.getJsObject(adapter);
    if (!a) return -1;
    const cfg = a.info.subgroupMatrixConfigs[index];
    // 0 excludes 32, 1 confirms it, 2 needs pipeline validation.
    if (cfg.minSubgroupSize > 32 || (cfg.maxSubgroupSize != null && cfg.maxSubgroupSize < 32)) return 0;
    if (cfg.minSubgroupSize == null || cfg.maxSubgroupSize == null) return fixed ? 1 : 2;
    return 1;
});
#endif
namespace vurigami::webgpu {
namespace {
void require(bool x,const char* text){if(!x)throw Error(Status::invalid_argument,text);}
void gpu(bool x,const char* text){if(!x)throw Error(Status::webgpu_error,text);}
WGPUStringView text(const std::string& s){return {s.data(),s.size()};}
Capabilities portable(Capabilities& c,const char* reason){
    c.supported=true;
    c.subgroup_matrix=false;
    c.matrix_size=0;
    c.family="portable-wgsl";
    c.requires_subgroup_size_control=false;
    c.reason=reason;
    return c;
}
vurigami_layouts::Problem validate(const Gemm& g){
    const vurigami_layouts::Problem problem{g.m,g.n,g.k,g.lda,g.ldb,g.ldc,g.orientation,g.input_type};
    require(problem.valid_format(),"unknown orientation or input type");
    require(g.m&&g.n&&g.k,"zero GEMM dimension");
    require(problem.valid_strides(),"invalid leading dimensions");
    if(!problem.fits_index())
        throw Error(Status::unsupported_operation,"operation exceeds 32-bit shader indexing");
    return problem;
}
}
static Capabilities query_adapter(WGPUAdapter adapter,bool probe){
    require(adapter,"query requires an adapter");Capabilities c;
    WGPUAdapterInfo info=WGPU_ADAPTER_INFO_INIT;
    gpu(wgpuAdapterGetInfo(adapter,&info)==WGPUStatus_Success,"query adapter info");
    c.vendor_id=info.vendorID;c.device_id=info.deviceID;c.subgroup_size=info.subgroupMaxSize;
    const bool fixed=info.subgroupMinSize==32 && info.subgroupMaxSize==32;
    const bool includes32=info.subgroupMinSize>0 && info.subgroupMinSize<=32 && info.subgroupMaxSize>=32;
    wgpuAdapterInfoFreeMembers(info);
    c.family=c.vendor_id==0x10de&&c.device_id==0x1f15?"nvidia-sm75-10de-1f15":"unvalidated-sm75-transfer";
    if(!wgpuAdapterHasFeature(adapter,WGPUFeatureName_ChromiumExperimentalSubgroupMatrix))
        return portable(c,"Adapter does not expose chromium-experimental-subgroup-matrix");
    if(!wgpuAdapterHasFeature(adapter,WGPUFeatureName_ShaderF16))return portable(c,"Missing shader-f16");
    if(!wgpuAdapterHasFeature(adapter,WGPUFeatureName_Subgroups))return portable(c,"Missing subgroups");
    if(!includes32)return portable(c,"Adapter subgroup range excludes 32 lanes");
    if(!fixed && !wgpuAdapterHasFeature(adapter,WGPUFeatureName_SubgroupSizeControl))
        return portable(c,"Variable subgroup size requires subgroup-size-control");
    WGPUAdapterPropertiesSubgroupMatrixConfigs configs=WGPU_ADAPTER_PROPERTIES_SUBGROUP_MATRIX_CONFIGS_INIT;
    info=WGPU_ADAPTER_INFO_INIT;info.nextInChain=&configs.chain;
    gpu(wgpuAdapterGetInfo(adapter,&info)==WGPUStatus_Success,"query matrix configurations");
    // Prefer a confirmed configuration over one requiring a pipeline probe.
    // Within each set prefer the original 16-wide path, regardless of list order.
    unsigned confirmed=0,unverified=0;
    bool shape=false;
    for(size_t i=0;i<configs.configCount;i++){
        const auto& s=configs.configs[i];
        if((s.M!=16 && s.M!=8) || s.N!=s.M || s.K!=s.M ||
           s.componentType!=WGPUSubgroupMatrixComponentType_F16 ||
           s.resultComponentType!=WGPUSubgroupMatrixComponentType_F32)continue;
        shape=true;
        int lanes=-1;
#ifdef __EMSCRIPTEN__
        lanes=vurigami_matrix_lanes(adapter,i,fixed);
#endif
        if(lanes<0){
            if(!s.minSubgroupSize && !s.maxSubgroupSize)lanes=fixed?1:2;
            else lanes=s.minSubgroupSize<=32 && s.maxSubgroupSize>=32;
        }
        if(lanes==1)confirmed=std::max(confirmed,s.M);
        if(lanes==2)unverified=std::max(unverified,s.M);
    }
    wgpuAdapterInfoFreeMembers(info);
    if(!shape)return portable(c,"No 16x16x16 or 8x8x8 FP16 to FP32 matrix configuration");
    if(!confirmed && !unverified)return portable(c,"Matrix configuration excludes 32 lanes");
    c.matrix_probe_required=!confirmed;
    if(!confirmed && !probe)return portable(c,"Matrix subgroup bounds missing, pipeline validation required");
    c.matrix_size=confirmed?confirmed:unverified;
    c.subgroup_matrix=true;
    if(c.matrix_size==8)c.family="matrix8-wgsl";
    c.requires_subgroup_size_control=!fixed;
    c.subgroup_size=32;
    c.supported=true;
    c.reason=std::string(c.matrix_size==8?"8x8x8":"16x16x16")+
             (fixed?" with fixed 32-lane subgroups":" with explicit 32-lane subgroups");
    return c;
}
Capabilities query(WGPUAdapter adapter){return query_adapter(adapter,false);}
namespace detail {
struct Context {
    AttachInfo attach;Capabilities caps;WGPULimits limits=WGPU_LIMITS_INIT;
    WGPUBindGroupLayout descriptors=nullptr;WGPUPipelineLayout layout=nullptr;WGPUComputePipeline reduction=nullptr;WGPUBuffer dummy=nullptr;
    std::map<std::string,WGPUComputePipeline> pipelines;std::mutex mutex;
    ~Context(){
        for(auto& p:pipelines)wgpuComputePipelineRelease(p.second);
        if(reduction)wgpuComputePipelineRelease(reduction);
        if(dummy)wgpuBufferRelease(dummy);
        if(layout)wgpuPipelineLayoutRelease(layout);
        if(descriptors)wgpuBindGroupLayoutRelease(descriptors);
    }
    WGPUComputePipeline pipeline(const vurigami_layouts::Kernel* kernel,const vurigami_layouts::Problem& problem,
                                 bool matrix=false,bool direct=false){
        const bool tn=problem.orientation==Orientation::TN;
        std::string id=kernel?kernel->id:"reduce",source;
        if(kernel && !matrix){
            source="const TM:u32="+std::to_string(kernel->tn)+"u;const TN:u32="+std::to_string(kernel->tm)+
                   "u;const INPUT_FORMAT:u32="+std::to_string(problem.portable_format())+"u;\n"+portable_wgsl;
        }else if(kernel){
            source="enable f16;enable chromium_experimental_subgroup_matrix;\nconst TM:u32="+std::to_string(kernel->tn)+"u;const TN:u32="+std::to_string(kernel->tm)+"u;const TK:u32="+std::to_string(kernel->depth_u)+"u;const WM:u32="+std::to_string(kernel->wn)+"u;const WN:u32="+std::to_string(kernel->wm)+"u;const THREADS:u32="+std::to_string(kernel->threads)+"u;const TRANSPOSE:bool="+(tn?"false;\n":"true;\n")+gemm_wgsl;
            if(caps.requires_subgroup_size_control){
                source="enable subgroups;enable subgroup_size_control;\n"+source;
                source.insert(source.find("@compute"),"@subgroup_size(32) ");
            }
            source=specialize_gemm(std::move(source),kernel->tn,kernel->tm,kernel->depth_u,kernel->wn,kernel->wm,!tn,caps.matrix_size);
        }else source=reduce_wgsl;
        WGPUShaderSourceWGSL wgsl=WGPU_SHADER_SOURCE_WGSL_INIT;wgsl.code=text(source);
        WGPUShaderModuleDescriptor mi=WGPU_SHADER_MODULE_DESCRIPTOR_INIT;mi.nextInChain=&wgsl.chain;mi.label=text(id);
        auto module=wgpuDeviceCreateShaderModule(attach.device,&mi);gpu(module,"create shader module");
        WGPUComputePipelineDescriptor ci=WGPU_COMPUTE_PIPELINE_DESCRIPTOR_INIT;ci.layout=layout;ci.label=text(id);ci.compute.module=module;ci.compute.entryPoint=direct?WGPUStringView{"direct",6}:WGPUStringView{"main",4};
        auto result=wgpuDeviceCreateComputePipeline(attach.device,&ci);wgpuShaderModuleRelease(module);gpu(result,"create compute pipeline");return result;
    }
};
struct Plan {std::shared_ptr<Context> context;Gemm problem;PlanInfo info;vurigami_layouts::Plan selection;WGPUComputePipeline pipeline=nullptr;};
struct Invocation {
    std::shared_ptr<Plan> plan;WGPUBindGroup group=nullptr;WGPUBuffer params=nullptr;
    ~Invocation(){if(group)wgpuBindGroupRelease(group);if(params)wgpuBufferRelease(params);}
};
}
Capabilities Context::capabilities()const{require(impl_!=nullptr,"empty context");return impl_->caps;}
Context::Context(const AttachInfo& attach):impl_(std::make_shared<detail::Context>()){
    require(attach.device,"attach requires a device");impl_->attach=attach;impl_->caps=query_adapter(attach.adapter,attach.probe_matrix);
    if(!impl_->caps.supported)throw Error(Status::unsupported_device,impl_->caps.reason);
    if(attach.force_portable)portable(impl_->caps,"Portable WGSL requested");
    if(impl_->caps.subgroup_matrix){
        for(auto f:{WGPUFeatureName_ShaderF16,WGPUFeatureName_Subgroups,WGPUFeatureName_ChromiumExperimentalSubgroupMatrix})
            if(!wgpuDeviceHasFeature(attach.device,f)){portable(impl_->caps,"Device missing required matrix features");break;}
        if(impl_->caps.requires_subgroup_size_control && !wgpuDeviceHasFeature(attach.device,WGPUFeatureName_SubgroupSizeControl))
            portable(impl_->caps,"Device missing subgroup-size-control");
    }
    require(!impl_->caps.subgroup_matrix||attach.allow_extrapolated_profile||impl_->caps.family=="nvidia-sm75-10de-1f15","unknown device requires explicit permission to use the extrapolated SM75 profile");
    gpu(wgpuDeviceGetLimits(attach.device,&impl_->limits)==WGPUStatus_Success,"query enabled device limits");
    const auto& l=impl_->limits;
    if(l.maxStorageBuffersPerShaderStage<4||l.maxUniformBuffersPerShaderStage<1||l.maxBindingsPerBindGroup<5||l.maxUniformBufferBindingSize<64||l.maxComputeInvocationsPerWorkgroup<256||l.maxComputeWorkgroupSizeX<256)
        throw Error(Status::unsupported_device,"insufficient enabled device binding/reduction limits");
    std::array<WGPUBindGroupLayoutEntry,5> entries{};
    for(unsigned i=0;i<5;i++){entries[i]=WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT;entries[i].binding=i;entries[i].visibility=WGPUShaderStage_Compute;entries[i].buffer.type=i<2?WGPUBufferBindingType_ReadOnlyStorage:i<4?WGPUBufferBindingType_Storage:WGPUBufferBindingType_Uniform;entries[i].buffer.minBindingSize=i==4?64:0;}
    WGPUBindGroupLayoutDescriptor di=WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;di.entryCount=5;di.entries=entries.data();
    impl_->descriptors=wgpuDeviceCreateBindGroupLayout(attach.device,&di);gpu(impl_->descriptors,"create bind group layout");
    WGPUPipelineLayoutDescriptor li=WGPU_PIPELINE_LAYOUT_DESCRIPTOR_INIT;li.bindGroupLayoutCount=1;li.bindGroupLayouts=&impl_->descriptors;
    impl_->layout=wgpuDeviceCreatePipelineLayout(attach.device,&li);gpu(impl_->layout,"create pipeline layout");
    WGPUBufferDescriptor bi=WGPU_BUFFER_DESCRIPTOR_INIT;bi.size=1024;bi.usage=WGPUBufferUsage_Storage;
    impl_->dummy=wgpuDeviceCreateBuffer(attach.device,&bi);gpu(impl_->dummy,"create unused scratch buffer");
    impl_->reduction=impl_->pipeline(nullptr,{});
}
Plan detail::Access::prepare_exact(const vurigami::webgpu::Context& owner,const Gemm& g,const vurigami_layouts::Plan& choice,bool direct){
    require(owner.impl_!=nullptr,"empty context");auto problem=validate(g);auto ctx=owner.impl_;const auto& l=ctx->limits;auto k=choice.kernel;
    const bool matrix=ctx->caps.subgroup_matrix && vurigami_layouts::cooperative(g.orientation,g.input_type);
    if(direct)require(!matrix && choice.groups==choice.tiles,"direct requires whole portable tiles");
    if(!matrix)portable_geometry(k,direct);
    if(matrix && ctx->caps.matrix_size==8)k.id="matrix8_"+k.id;
    const bool tn=g.orientation==Orientation::TN;
    const auto a=2*problem.a_elements(),b=2*problem.b_elements(),c=4*problem.c_elements();
    if(a>l.maxStorageBufferBindingSize||b>l.maxStorageBufferBindingSize||c>l.maxStorageBufferBindingSize||choice.workspace>l.maxStorageBufferBindingSize||k.shared>l.maxComputeWorkgroupStorageSize||k.threads>l.maxComputeInvocationsPerWorkgroup||k.threads>l.maxComputeWorkgroupSizeX||choice.groups>l.maxComputeWorkgroupsPerDimension||(choice.split_tiles&&(uint64_t(g.m)*g.n+255)/256>l.maxComputeWorkgroupsPerDimension))
        throw Error(Status::unsupported_operation,"no legal kernel within enabled WebGPU limits");
    auto p=std::make_shared<detail::Plan>();p->context=ctx;p->problem=g;p->selection=choice;
    p->info={k.id,matrix?ctx->caps.family:"portable-wgsl",k.tm,k.tn,k.depth_u,choice.groups,choice.split_tiles,choice.workspace,a,b,c,!matrix||!tn||ctx->caps.family!="nvidia-sm75-10de-1f15"};
    std::lock_guard<std::mutex> lock(ctx->mutex);auto found=ctx->pipelines.find(k.id);
    if(found==ctx->pipelines.end()){
        auto pipeline=ctx->pipeline(&k,problem,matrix,direct);
        try{found=ctx->pipelines.emplace(k.id,pipeline).first;}catch(...){wgpuComputePipelineRelease(pipeline);throw;}
    }
    p->pipeline=found->second;return vurigami::webgpu::Plan(p);
}
Plan Context::prepare(const Gemm& g,const PrepareOptions& options) const {
    require(impl_!=nullptr,"empty context");const auto problem=validate(g);
    const bool matrix=impl_->caps.subgroup_matrix && vurigami_layouts::cooperative(g.orientation,g.input_type);
    const bool direct=!matrix && options.portable_direct;
    auto candidates=matrix?vurigami_layouts::enumerate(problem):vurigami_layouts::portable_plans(problem);const auto& l=impl_->limits;
    const vurigami_layouts::Plan* best=nullptr;double best_score=std::numeric_limits<double>::infinity();
    for(const auto& p:candidates){
        auto k=p.kernel;
        if(direct && p.groups!=p.tiles)continue;
        if(!matrix)vurigami_layouts::portable_geometry(k,direct);
        if(p.workspace>options.workspace_limit||p.workspace>l.maxStorageBufferBindingSize||p.groups>l.maxComputeWorkgroupsPerDimension||k.shared>l.maxComputeWorkgroupStorageSize||k.threads>l.maxComputeInvocationsPerWorkgroup||k.threads>l.maxComputeWorkgroupSizeX||(p.split_tiles&&(uint64_t(g.m)*g.n+255)/256>l.maxComputeWorkgroupsPerDimension))continue;
        double score=matrix?vurigami_layouts::score(problem,p,options.warm_cache):vurigami_layouts::portable_score(p,options.warm_cache);
        if(score<best_score||(score==best_score&&best&&p.id<best->id)){best=&p;best_score=score;}
    }
    if(!best)throw Error(Status::unsupported_operation,"no legal kernel within shape, workspace and enabled device limits");
    return detail::Access::prepare_exact(*this,g,*best,direct);
}
Plan::Plan(std::shared_ptr<detail::Plan> p):impl_(std::move(p)){}
const PlanInfo& Plan::info()const{require(impl_!=nullptr,"empty plan");return impl_->info;}
Invocation::Invocation(std::shared_ptr<detail::Invocation> p):impl_(std::move(p)){}
Invocation Plan::bind(const Bindings& bindings)const{
    require(impl_!=nullptr,"empty plan");const auto& p=*impl_;const auto& ctx=*p.context;const auto& g=p.problem;const auto& s=p.selection;
    std::array<BufferView,4> views{bindings.b,bindings.a,bindings.c,bindings.workspace};std::array<uint64_t,4> bytes{p.info.b_bytes,p.info.a_bytes,p.info.c_bytes,p.info.workspace_bytes};
    if(!bytes[3]){views[3]={ctx.dummy,0,1024};bytes[3]=1024;}
    for(unsigned i=0;i<4;i++){
        require(views[i].buffer&&views[i].bytes>=bytes[i],"missing or undersized buffer view");
        require(views[i].offset%ctx.limits.minStorageBufferOffsetAlignment==0,"buffer offset violates device alignment");
        require(views[i].offset<=UINT64_MAX-bytes[i],"buffer view address overflow");
        require(views[i].offset+bytes[i]<=wgpuBufferGetSize(views[i].buffer),"buffer view exceeds physical buffer size");
        require((wgpuBufferGetUsage(views[i].buffer)&WGPUBufferUsage_Storage)!=0,"buffer lacks STORAGE usage");
    }
    auto overlaps=[&](unsigned i,unsigned j){return views[i].buffer==views[j].buffer&&views[i].offset<views[j].offset+bytes[j]&&views[j].offset<views[i].offset+bytes[i];};
    require(!overlaps(0,2)&&!overlaps(1,2),"output must not overlap inputs");
    if(p.info.workspace_bytes)require(!overlaps(0,3)&&!overlaps(1,3)&&!overlaps(2,3),"workspace must not overlap operands");
    auto invocation=std::make_shared<detail::Invocation>();invocation->plan=impl_;
    WGPUBufferDescriptor bi=WGPU_BUFFER_DESCRIPTOR_INIT;bi.size=64;bi.usage=WGPUBufferUsage_Uniform;bi.mappedAtCreation=true;
    invocation->params=wgpuDeviceCreateBuffer(ctx.attach.device,&bi);gpu(invocation->params,"create immutable uniform buffer");
    uint32_t params[]{g.n,g.m,g.k,g.ldb,g.lda,g.ldc,s.kernel.tn,s.kernel.tm,s.kernel.depth_u,2,0,s.groups,s.slots,0,0,0};
    void* mapped=wgpuBufferGetMappedRange(invocation->params,0,64);gpu(mapped,"map uniform buffer");std::memcpy(mapped,params,64);wgpuBufferUnmap(invocation->params);
    std::array<WGPUBindGroupEntry,5> entries{};
    for(unsigned i=0;i<5;i++){entries[i]=WGPU_BIND_GROUP_ENTRY_INIT;entries[i].binding=i;entries[i].buffer=i<4?views[i].buffer:invocation->params;entries[i].offset=i<4?views[i].offset:0;entries[i].size=i<4?bytes[i]:64;}
    WGPUBindGroupDescriptor di=WGPU_BIND_GROUP_DESCRIPTOR_INIT;di.layout=ctx.descriptors;di.entryCount=5;di.entries=entries.data();
    invocation->group=wgpuDeviceCreateBindGroup(ctx.attach.device,&di);gpu(invocation->group,"create immutable bind group");return Invocation(invocation);
}
void Invocation::record(WGPUCommandEncoder command)const{
    require(impl_!=nullptr&&command,"record requires invocation and command encoder");const auto& p=*impl_->plan;
    auto pass=[&](WGPUComputePipeline pipeline,uint32_t groups){
        auto encoder=wgpuCommandEncoderBeginComputePass(command,nullptr);gpu(encoder,"begin compute pass");
        wgpuComputePassEncoderSetPipeline(encoder,pipeline);wgpuComputePassEncoderSetBindGroup(encoder,0,impl_->group,0,nullptr);wgpuComputePassEncoderDispatchWorkgroups(encoder,groups,1,1);wgpuComputePassEncoderEnd(encoder);wgpuComputePassEncoderRelease(encoder);
    };
    pass(p.pipeline,p.selection.groups);
    if(p.selection.split_tiles)pass(p.context->reduction,uint32_t((uint64_t(p.problem.m)*p.problem.n+255)/256));
}
}
