#include "app.hpp"
#include "json.hpp"
#include "timing.hpp"
#include <array>
#include <cmath>
#include <limits>
using test::Json;
namespace {
using Clock=std::chrono::steady_clock;
double us(Clock::duration d){return std::chrono::duration<double,std::micro>(d).count();}
WGPUStringView text(const std::string& s){return {s.data(),s.size()};}
struct Buffer {
    WGPUBuffer value=nullptr;uint64_t bytes=0,offset=256,total=0;
    Buffer(demo::App& app,uint64_t n,WGPUBufferUsage usage,bool guards=true):bytes(std::max<uint64_t>(n,4)){
        offset=guards?std::max<uint64_t>(256,app.limits.minStorageBufferOffsetAlignment):0;total=offset+bytes+(guards?256:0);
        WGPUBufferDescriptor d=WGPU_BUFFER_DESCRIPTOR_INIT;d.size=total;d.usage=usage;
        demo::expect(total<=app.limits.maxBufferSize,"buffer exceeds enabled maxBufferSize");value=wgpuDeviceCreateBuffer(app.device,&d);demo::expect(value,"buffer allocation");
    }
    vurigami::webgpu::BufferView view()const{return {value,offset,bytes};}
    ~Buffer(){if(value){wgpuBufferDestroy(value);wgpuBufferRelease(value);}}
};
struct Initializer {
    demo::App& app;WGPUComputePipeline pipeline=nullptr;WGPUBindGroupLayout layout=nullptr;
    explicit Initializer(demo::App& a):app(a){
        const std::string source=R"WGSL(
struct Params {role:u32, words:u32, offset:u32, m:u32, n:u32, k:u32, tn:u32, grid:u32}
@group(0) @binding(0) var<storage,read_write> dst:array<u32>;
@group(0) @binding(1) var<uniform> p:Params;
fn element(i:u32)->f32 {
    if(p.role==0u){
        var row=i%p.m;var q=i/p.m;if(p.tn==1u){row=i/p.k;q=i%p.k;}
        let a=i32(row%17u)-8;let b=i32(row%11u)-5;
        return f32(a*i32(q%7u+1u)+2*b*i32(q%3u+1u))/64.0;
    }
    var col=i%p.n;var q=i/p.n;if(p.tn==1u){col=i/p.k;q=i%p.k;}
    let a=i32(col%13u)-6;let b=i32(col%19u)-9;
    return f32(a*i32(q%5u+1u)+2*b*i32(q%2u+1u))/64.0;
}
@compute @workgroup_size(256) fn main(@builtin(workgroup_id) group:vec3<u32>,@builtin(local_invocation_index) lane:u32){
    let i=(group.y*p.grid+group.x)*256u+lane;if(i>=arrayLength(&dst)){return;}
    if(i<p.offset||i>=p.offset+p.words){dst[i]=0xa5a5a5a5u;return;}
    if(p.role>=2u){dst[i]=0x7fc00000u;return;}
    let at=2u*(i-p.offset);dst[i]=pack2x16float(vec2<f32>(element(at),element(at+1u)));
})WGSL";
        WGPUShaderSourceWGSL wgsl=WGPU_SHADER_SOURCE_WGSL_INIT;wgsl.code=text(source);WGPUShaderModuleDescriptor md=WGPU_SHADER_MODULE_DESCRIPTOR_INIT;md.nextInChain=&wgsl.chain;
        auto module=wgpuDeviceCreateShaderModule(app.device,&md);WGPUComputePipelineDescriptor pd=WGPU_COMPUTE_PIPELINE_DESCRIPTOR_INIT;pd.compute.module=module;pd.compute.entryPoint={"main",4};
        pipeline=wgpuDeviceCreateComputePipeline(app.device,&pd);wgpuShaderModuleRelease(module);demo::expect(pipeline,"initializer pipeline");layout=wgpuComputePipelineGetBindGroupLayout(pipeline,0);
    }
    void fill(Buffer& buffer,const vurigami::webgpu::Gemm& g,unsigned role){
        uint32_t groups=uint32_t((buffer.total/4+255)/256),gx=std::min(groups,app.limits.maxComputeWorkgroupsPerDimension);
        uint32_t params[]={role,uint32_t(buffer.bytes/4),uint32_t(buffer.offset/4),g.m,g.n,g.k,g.orientation==vurigami::webgpu::Orientation::TN?1u:0u,gx};
        WGPUBufferDescriptor d=WGPU_BUFFER_DESCRIPTOR_INIT;d.size=sizeof(params);d.usage=WGPUBufferUsage_Uniform;d.mappedAtCreation=true;auto uniform=wgpuDeviceCreateBuffer(app.device,&d);
        auto mapped=wgpuBufferGetMappedRange(uniform,0,sizeof(params));demo::expect(mapped,"initializer uniform");std::memcpy(mapped,params,sizeof(params));wgpuBufferUnmap(uniform);
        std::array<WGPUBindGroupEntry,2> entries{};for(auto& e:entries)e=WGPU_BIND_GROUP_ENTRY_INIT;entries[0].binding=0;entries[0].buffer=buffer.value;entries[0].size=buffer.total;entries[1].binding=1;entries[1].buffer=uniform;entries[1].size=sizeof(params);
        WGPUBindGroupDescriptor bd=WGPU_BIND_GROUP_DESCRIPTOR_INIT;bd.layout=layout;bd.entryCount=entries.size();bd.entries=entries.data();auto group=wgpuDeviceCreateBindGroup(app.device,&bd);
        auto encoder=wgpuDeviceCreateCommandEncoder(app.device,nullptr);auto pass=wgpuCommandEncoderBeginComputePass(encoder,nullptr);wgpuComputePassEncoderSetPipeline(pass,pipeline);wgpuComputePassEncoderSetBindGroup(pass,0,group,0,nullptr);wgpuComputePassEncoderDispatchWorkgroups(pass,gx,(groups+gx-1)/gx,1);wgpuComputePassEncoderEnd(pass);wgpuComputePassEncoderRelease(pass);app.submit(encoder);
        wgpuBindGroupRelease(group);wgpuBufferRelease(uniform);
    }
    ~Initializer(){if(layout)wgpuBindGroupLayoutRelease(layout);if(pipeline)wgpuComputePipelineRelease(pipeline);}
};
std::vector<uint8_t> map(demo::App& app,Buffer& buffer){
    struct Pending {std::atomic<bool> done{false};bool okay=false;};Pending p;
    WGPUBufferMapCallbackInfo cb=WGPU_BUFFER_MAP_CALLBACK_INFO_INIT;cb.mode=WGPUCallbackMode_AllowSpontaneous;cb.userdata1=&p;
    cb.callback=[](WGPUMapAsyncStatus status,WGPUStringView,void* u,void*){auto& p=*static_cast<Pending*>(u);p.okay=status==WGPUMapAsyncStatus_Success;p.done=true;};
    wgpuBufferMapAsync(buffer.value,WGPUMapMode_Read,0,size_t(buffer.total),cb);app.wait(p.done);app.check_errors();demo::expect(p.okay,"benchmark readback map");
    const auto* data=static_cast<const uint8_t*>(wgpuBufferGetConstMappedRange(buffer.value,0,size_t(buffer.total)));demo::expect(data,"benchmark readback pointer");std::vector<uint8_t> result(data,data+buffer.total);wgpuBufferUnmap(buffer.value);return result;
}
struct Timer {
    demo::App& app;WGPUQuerySet queries=nullptr;Buffer resolve,readback;std::array<uint64_t,4> last_ticks{};
    explicit Timer(demo::App& a):app(a),resolve(a,32,WGPUBufferUsage_QueryResolve|WGPUBufferUsage_CopySrc,false),readback(a,32,WGPUBufferUsage_MapRead|WGPUBufferUsage_CopyDst,false){if(!app.gpu_timestamps)return;WGPUQuerySetDescriptor d=WGPU_QUERY_SET_DESCRIPTOR_INIT;d.type=WGPUQueryType_Timestamp;d.count=4;queries=wgpuDeviceCreateQuerySet(app.device,&d);demo::expect(queries,"timestamp query set");}
    std::pair<uint64_t,double> measure(const vurigami::webgpu::Invocation* invocation,unsigned repetitions,bool host=false){
        auto begin=Clock::now();auto encoder=wgpuDeviceCreateCommandEncoder(app.device,nullptr);
        if(host || !queries){
            if(invocation)for(unsigned i=0;i<repetitions;i++)invocation->record(encoder);
            // Mapping a buffer written by this submission waits for completion.
            wgpuCommandEncoderClearBuffer(encoder,readback.value,0,readback.bytes);
            app.submit(encoder);
            map(app,readback);
            double elapsed=us(Clock::now()-begin);
            return {uint64_t(elapsed*1000),elapsed};
        }
        WGPUPassTimestampWrites stamp=WGPU_PASS_TIMESTAMP_WRITES_INIT;stamp.querySet=queries;stamp.beginningOfPassWriteIndex=0;stamp.endOfPassWriteIndex=1;WGPUComputePassDescriptor d=WGPU_COMPUTE_PASS_DESCRIPTOR_INIT;d.timestampWrites=&stamp;
        auto first=wgpuCommandEncoderBeginComputePass(encoder,&d);wgpuComputePassEncoderEnd(first);wgpuComputePassEncoderRelease(first);
        if(invocation)for(unsigned i=0;i<repetitions;i++)invocation->record(encoder);
        stamp.beginningOfPassWriteIndex=2;stamp.endOfPassWriteIndex=3;
        auto last=wgpuCommandEncoderBeginComputePass(encoder,&d);wgpuComputePassEncoderEnd(last);wgpuComputePassEncoderRelease(last);
        wgpuCommandEncoderResolveQuerySet(encoder,queries,0,4,resolve.value,0);wgpuCommandEncoderCopyBufferToBuffer(encoder,resolve.value,0,readback.value,0,32);app.submit(encoder);
        auto result=map(app,readback);uint64_t times[4];std::memcpy(times,result.data(),32);std::copy(std::begin(times),std::end(times),last_ticks.begin());demo::expect(times[3]>=times[0],"nonmonotonic GPU timestamps");return {times[3]-times[0],us(Clock::now()-begin)};
    }
    ~Timer(){if(queries){wgpuQuerySetDestroy(queries);wgpuQuerySetRelease(queries);}}
};
struct SampleMismatch : std::runtime_error {
    bool portable;
    SampleMismatch(const vurigami::webgpu::PlanInfo& info,const std::string& message)
        :std::runtime_error(message),portable(info.family=="portable-wgsl"){}
};
Json check(const vurigami::webgpu::PlanInfo& info,const char* phase,demo::App& app,const vurigami::webgpu::Gemm& g,Buffer& a,Buffer& b,Buffer& c,Buffer& scratch){
    struct Slice {uint32_t row,col,count;};std::vector<Slice> slices;uint32_t seed=0x56555249;
    auto next=[&](){seed=1664525u*seed+1013904223u;return seed;};unsigned count=std::min(32u,g.m);uint64_t bytes=0;
    for(unsigned i=0;i<64;i++){uint32_t row=i==0?0:i==1?g.m-count:next()%(g.m-count+1),col=i==0?0:i==1?g.n-1:next()%g.n;slices.push_back({row,col,count});bytes+=4*count;}
    uint64_t guard_start=bytes;bytes+=8*256;Buffer staging(app,bytes,WGPUBufferUsage_MapRead|WGPUBufferUsage_CopyDst,false);auto encoder=wgpuDeviceCreateCommandEncoder(app.device,nullptr);uint64_t destination=0;
    for(auto s:slices){wgpuCommandEncoderCopyBufferToBuffer(encoder,c.value,c.offset+4ULL*(uint64_t(s.col)*g.ldc+s.row),staging.value,destination,4*s.count);destination+=4*s.count;}
    for(auto p:{&a,&b,&c,&scratch}){wgpuCommandEncoderCopyBufferToBuffer(encoder,p->value,0,staging.value,destination,256);destination+=256;wgpuCommandEncoderCopyBufferToBuffer(encoder,p->value,p->offset+p->bytes,staging.value,destination,256);destination+=256;}
    app.submit(encoder);auto result=map(app,staging);demo::expect(std::all_of(result.begin()+guard_start,result.end(),[](auto x){return x==0xa5;}),"benchmark buffer guard corruption");
    std::array<double,4> sums{};for(uint32_t q=0;q<g.k;q++){double x=q%7+1,y=q%3+1,z=q%5+1,w=q%2+1;sums[0]+=x*z;sums[1]+=2*x*w;sums[2]+=2*y*z;sums[3]+=4*y*w;}
    double maximum_abs=0,maximum_relative=0;destination=0;unsigned checked=0;
    for(auto s:slices)for(unsigned i=0;i<s.count;i++){
        auto row=s.row+i;double ar=int(row%17)-8,as=int(row%11)-5,bc=int(s.col%13)-6,bs=int(s.col%19)-9;
        double expected=(ar*bc*sums[0]+ar*bs*sums[1]+as*bc*sums[2]+as*bs*sums[3])/4096.0;float actual;std::memcpy(&actual,result.data()+destination,4);destination+=4;
        double error=std::abs(actual-expected);maximum_abs=std::max(maximum_abs,error);maximum_relative=std::max(maximum_relative,error/std::max(1.0,std::abs(expected)));
        if(!std::isfinite(actual)||error>0.01+0.001*std::abs(expected)){
            throw SampleMismatch(info,"benchmark CPU sample mismatch "+std::string(phase)+" timing, "+info.kernel+
                " "+std::to_string(g.m)+"x"+std::to_string(g.n)+"x"+std::to_string(g.k)+
                " groups="+std::to_string(info.groups)+" split="+std::to_string(info.split_tiles)+
                " C["+std::to_string(row)+","+std::to_string(s.col)+"] expected "+std::to_string(expected)+
                " got "+std::to_string(actual));
        }
        ++checked;
    }
    return Json::Object{{"checked_elements",checked},{"guards_ok",true},{"max_absolute_error",maximum_abs},{"max_scaled_error",maximum_relative}};
}
Json trial(demo::App& app,Initializer& init,vurigami::webgpu::Context& context,Timer& timer,const Json& r,bool direct){
    auto& p=r.at("problem");bool tn=p.text("orientation","TN")=="TN";vurigami::webgpu::Gemm g{p.at("m").u32(),p.at("n").u32(),p.at("k").u32(),0,0,0,tn?vurigami::webgpu::Orientation::TN:vurigami::webgpu::Orientation::NT};g.lda=tn?g.k:g.m;g.ldb=tn?g.k:g.n;g.ldc=g.m;
    auto begin=Clock::now();auto plan=context.prepare(g,{r.integer("workspace_limit",33554432),false,direct});double prepare_us=us(Clock::now()-begin);auto info=plan.info();
    uint64_t required=info.a_bytes+info.b_bytes+info.c_bytes+std::max<uint64_t>(4,info.workspace_bytes)+2048;
    if(required>r.integer("memory_limit",uint64_t(3.5*1024*1024*1024)))return Json::Object{{"status","excluded"},{"reason","single-bank memory budget"},{"required_bytes",required}};
    auto usage=WGPUBufferUsage_Storage|WGPUBufferUsage_CopySrc|WGPUBufferUsage_CopyDst;
    Buffer a(app,info.a_bytes,usage),b(app,info.b_bytes,usage),c(app,info.c_bytes,usage),scratch(app,info.workspace_bytes,usage);
    init.fill(a,g,0);init.fill(b,g,1);init.fill(c,g,2);init.fill(scratch,g,3);
    const bool host=!app.gpu_timestamps || r.flag("host_timing",false);
    auto invocation=plan.bind({a.view(),b.view(),c.view(),scratch.view()});
    auto measure=[&](unsigned count){return timer.measure(&invocation,count,host);};
    measure(1);
    auto before=check(info,"before",app,g,a,b,c,scratch);
    const auto maximum=r.integer("max_repetitions",4096),rounds=r.integer("samples",7);
    demo::expect(rounds>=3&&rounds<=31&&maximum>=1&&maximum<=262144,"invalid benchmark protocol");
    const auto initial=bench::calibrate(measure,unsigned(maximum),r.integer("target_us",20000));
    Json::Array samples,host_samples,raw,ticks;
    uint64_t measured_ns=0;
    auto reset=[&]{
        measured_ns=0;
        samples.clear();host_samples.clear();raw.clear();ticks.clear();
    };
    auto append=[&](auto t,unsigned count){
        measured_ns+=t.first;
        raw.emplace_back(t.first);
        if(!host){
            Json::Array stamps;
            for(auto tick:timer.last_ticks)stamps.emplace_back(tick);
            ticks.emplace_back(stamps);
        }
        samples.emplace_back(t.first/(1000.0*count));
        host_samples.emplace_back(t.second/count);
    };
    const auto repetitions=bench::collect(measure,initial,unsigned(maximum),unsigned(rounds),
                                          r.integer("minimum_total_us",0)*1000ULL,reset,append);
    init.fill(c,g,2);measure(1);auto after=check(info,"after",app,g,a,b,c,scratch);
    return Json::Object{{"status","measured"},{"kernel",info.kernel},{"family",info.family},{"tile_m",info.tile_m},{"tile_n",info.tile_n},{"depth_u",info.depth_u},{"groups",info.groups},{"split_tiles",info.split_tiles},{"workspace_bytes",info.workspace_bytes},{"allocated_bytes",required},{"extrapolated_profile",info.extrapolated_profile},{"prepare_us",prepare_us},{"repetitions",repetitions},{"samples_us",samples},{"timing",host?"host":"gpu"},{host?"measured_host_ns":"measured_gpu_ns",measured_ns},{"window_ns",raw},{"timestamp_ticks_ns",ticks},{"host_batch_us_per_invocation",host_samples},{"correctness_before",before},{"correctness_after",after}};
}
Json benchmark(demo::App& app,Initializer& init,vurigami::webgpu::Context& context,Timer& timer,const Json& r){
    try{return trial(app,init,context,timer,r,false);}
    catch(const SampleMismatch& first){
        if(!first.portable)throw;
        // Discard all timings and buffers from the failed trial.
        try{
            auto result=trial(app,init,context,timer,r,true);
            result["fallback_reason"]=first.what();
            return result;
        }catch(const SampleMismatch& second){
            throw std::runtime_error(std::string(first.what())+" / direct retry failed: "+second.what());
        }
    }
}
std::string exchange(const std::string& line){
    static std::unique_ptr<demo::App> app;static std::unique_ptr<Initializer> init;static std::unique_ptr<vurigami::webgpu::Context> context;static std::unique_ptr<Timer> timer;
    Json response=Json::Object{{"status","ok"}};
    try{auto r=Json::parse(line);if(r.has("id"))response["id"]=r.at("id");
        if(!app){app=std::make_unique<demo::App>(true,2ULL<<30,r.flag("allow_host_timing",false));init=std::make_unique<Initializer>(*app);context=app->create_context();timer=std::make_unique<Timer>(*app);}
        if(r.at("op").string()=="capabilities"){
            WGPUAdapterInfo info=WGPU_ADAPTER_INFO_INIT;demo::expect(wgpuAdapterGetInfo(app->adapter,&info)==WGPUStatus_Success,"adapter info");auto string=[](WGPUStringView s){return s.data?std::string(s.data,s.length):std::string();};
            Json::Array overhead;for(unsigned i=0;i<7;i++)overhead.emplace_back(timer->measure(nullptr,0).first);
            const auto caps=context->capabilities();
            response["result"]=Json::Object{{"family",caps.family},{"selection_reason",app->probe_result.empty()?caps.reason:app->probe_result},{"subgroup_matrix",caps.subgroup_matrix},{"matrix_size",caps.matrix_size},{"requires_subgroup_size_control",caps.requires_subgroup_size_control},{"vendor_id",info.vendorID},{"device_id",info.deviceID},{"description",string(info.description)},{"device",string(info.device)},{"max_buffer_size",app->limits.maxBufferSize},{"max_storage_buffer_binding_size",app->limits.maxStorageBufferBindingSize},{"workgroup_storage",app->limits.maxComputeWorkgroupStorageSize},{"timestamp_query",app->gpu_timestamps},{"empty_window_ns",overhead}};wgpuAdapterInfoFreeMembers(info);
        }else {demo::expect(r.at("op").string()=="benchmark","unsupported benchmark op");response["result"]=benchmark(*app,*init,*context,*timer,r);}
    }catch(const bench::TimerResolutionError& e){
        response["status"]="timer_unavailable";response["message"]=e.what();
    }catch(const vurigami::webgpu::Error& e){response["status"]=e.status==vurigami::webgpu::Status::unsupported_operation?"unsupported_operation":e.status==vurigami::webgpu::Status::unsupported_device?"unsupported_device":"webgpu_error";response["message"]=e.what();}
    catch(const std::exception& e){response["status"]="benchmark_error";response["message"]=e.what();}
    return response.dump();
}
}
extern "C" const char* vurigami_bench_request(const char* line){static std::string result;result=exchange(line);return result.c_str();}
int main(){std::string line;while(std::getline(std::cin,line))std::cout<<exchange(line)<<std::endl;}
