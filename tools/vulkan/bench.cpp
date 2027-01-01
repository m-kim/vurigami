#include "vulkan_app.hpp"
#include "gemm_problem.hpp"
#include <array>
#include <chrono>
#include <cmath>
#include <memory>
using test::Json;
namespace {
using Clock=std::chrono::steady_clock;
double us(Clock::duration d){return std::chrono::duration<double,std::micro>(d).count();}
void dependency(VkCommandBuffer command,VkPipelineStageFlags src,VkAccessFlags reads,VkPipelineStageFlags dst,VkAccessFlags writes){
    VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};b.srcAccessMask=reads;b.dstAccessMask=writes;
    vkCmdPipelineBarrier(command,src,dst,0,1,&b,0,nullptr,0,nullptr);
}
struct GpuBuffer {
    App& app;VkBuffer value{};VkDeviceMemory memory{};uint64_t bytes,offset,total;void* mapped=nullptr;
    GpuBuffer(App& a,uint64_t n,bool staging=false):app(a),bytes(std::max<uint64_t>(4,n)),offset(staging?0:std::max<uint64_t>(256,a.properties.limits.minStorageBufferOffsetAlignment)),total(bytes+offset+(staging?0:256)){
        VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};bi.size=total;bi.usage=VK_BUFFER_USAGE_TRANSFER_SRC_BIT|VK_BUFFER_USAGE_TRANSFER_DST_BIT|(staging?0:VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        check(vkCreateBuffer(a.device,&bi,nullptr,&value));VkMemoryRequirements req;vkGetBufferMemoryRequirements(a.device,value,&req);
        VkMemoryPropertyFlags flags=staging?VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT:VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        uint32_t type=0;while(type<a.memory.memoryTypeCount&&(!(req.memoryTypeBits&(1u<<type))||(a.memory.memoryTypes[type].propertyFlags&flags)!=flags))++type;
        expect(type<a.memory.memoryTypeCount,"benchmark memory type unavailable");VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};ai.allocationSize=req.size;ai.memoryTypeIndex=type;
        check(vkAllocateMemory(a.device,&ai,nullptr,&memory));check(vkBindBufferMemory(a.device,value,memory,0));
        if(staging)check(vkMapMemory(a.device,memory,0,VK_WHOLE_SIZE,0,&mapped));
    }
    vurigami::BufferView view()const{return {value,offset,bytes};}
    ~GpuBuffer(){if(mapped)vkUnmapMemory(app.device,memory);vkDestroyBuffer(app.device,value,nullptr);vkFreeMemory(app.device,memory,nullptr);}
};
struct Initializer {
    App& app;VkPipeline pipeline{};VkPipelineLayout pipeline_layout{};VkDescriptorSetLayout layout{};VkDescriptorPool pool{};VkDescriptorSet set{};
    explicit Initializer(App& a):app(a){
        const uint32_t code[]={
#include "initialize.inc"
        };
        VkShaderModuleCreateInfo si{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};si.codeSize=sizeof(code);si.pCode=code;VkShaderModule module;check(vkCreateShaderModule(a.device,&si,nullptr,&module));
        VkDescriptorSetLayoutBinding binding{0,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1,VK_SHADER_STAGE_COMPUTE_BIT,nullptr};VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};li.bindingCount=1;li.pBindings=&binding;
        check(vkCreateDescriptorSetLayout(a.device,&li,nullptr,&layout));VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT,0,32};VkPipelineLayoutCreateInfo pi{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};pi.setLayoutCount=1;pi.pSetLayouts=&layout;pi.pushConstantRangeCount=1;pi.pPushConstantRanges=&push;
        check(vkCreatePipelineLayout(a.device,&pi,nullptr,&pipeline_layout));VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};ci.layout=pipeline_layout;ci.stage.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;ci.stage.stage=VK_SHADER_STAGE_COMPUTE_BIT;ci.stage.module=module;ci.stage.pName="main";
        check(vkCreateComputePipelines(a.device,VK_NULL_HANDLE,1,&ci,nullptr,&pipeline));vkDestroyShaderModule(a.device,module,nullptr);
        VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1};VkDescriptorPoolCreateInfo di{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};di.maxSets=1;di.poolSizeCount=1;di.pPoolSizes=&size;check(vkCreateDescriptorPool(a.device,&di,nullptr,&pool));
        VkDescriptorSetAllocateInfo alloc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};alloc.descriptorPool=pool;alloc.descriptorSetCount=1;alloc.pSetLayouts=&layout;check(vkAllocateDescriptorSets(a.device,&alloc,&set));
    }
    void fill(GpuBuffer& buffer,const vurigami::Gemm& g,unsigned role){
        uint32_t groups=uint32_t((buffer.total/4+255)/256),gx=std::min(groups,app.properties.limits.maxComputeWorkGroupCount[0]);
        uint32_t params[]={role,uint32_t(buffer.bytes/4),uint32_t(buffer.offset/4),g.m,g.n,g.k,test::input_flags(g,role),gx};
        VkDescriptorBufferInfo info{buffer.value,0,buffer.total};VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};write.dstSet=set;write.descriptorCount=1;write.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;write.pBufferInfo=&info;vkUpdateDescriptorSets(app.device,1,&write,0,nullptr);
        app.run([&](auto command){
            dependency(command,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_ACCESS_MEMORY_READ_BIT|VK_ACCESS_MEMORY_WRITE_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_WRITE_BIT);
            vkCmdBindPipeline(command,VK_PIPELINE_BIND_POINT_COMPUTE,pipeline);vkCmdBindDescriptorSets(command,VK_PIPELINE_BIND_POINT_COMPUTE,pipeline_layout,0,1,&set,0,nullptr);vkCmdPushConstants(command,pipeline_layout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(params),params);vkCmdDispatch(command,gx,(groups+gx-1)/gx,1);
        });
    }
    ~Initializer(){vkDestroyDescriptorPool(app.device,pool,nullptr);vkDestroyPipeline(app.device,pipeline,nullptr);vkDestroyPipelineLayout(app.device,pipeline_layout,nullptr);vkDestroyDescriptorSetLayout(app.device,layout,nullptr);}
};
struct Timer {
    App& app;VkQueryPool queries{};std::array<uint64_t,4> last_ticks{};
    explicit Timer(App& a):app(a){
        uint32_t count=0;vkGetPhysicalDeviceQueueFamilyProperties(a.physical,&count,nullptr);std::vector<VkQueueFamilyProperties> families(count);vkGetPhysicalDeviceQueueFamilyProperties(a.physical,&count,families.data());
        auto family=std::find_if(families.begin(),families.end(),[](auto f){return f.queueFlags&VK_QUEUE_COMPUTE_BIT;});expect(family!=families.end()&&family->timestampValidBits==64,"benchmark requires 64-bit compute timestamps");
        // This matched protocol stores integer nanoseconds, as WebGPU does.
        expect(a.properties.limits.timestampPeriod>0,"invalid timestamp period");
        VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};qi.queryType=VK_QUERY_TYPE_TIMESTAMP;qi.queryCount=4;check(vkCreateQueryPool(a.device,&qi,nullptr,&queries));
    }
    std::pair<uint64_t,double> measure(const vurigami::Invocation* invocation,unsigned repetitions){
        auto begin=Clock::now();app.run([&](auto command){
            vkCmdResetQueryPool(command,queries,0,4);
            dependency(command,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_ACCESS_MEMORY_READ_BIT|VK_ACCESS_MEMORY_WRITE_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT);
            vkCmdWriteTimestamp(command,VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,queries,0);vkCmdWriteTimestamp(command,VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,queries,1);
            if(invocation)for(unsigned i=0;i<repetitions;i++){
                if(i)dependency(command,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT);
                invocation->record(command);
            }
            vkCmdWriteTimestamp(command,VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,queries,2);vkCmdWriteTimestamp(command,VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,queries,3);
        });
        check(vkGetQueryPoolResults(app.device,queries,0,4,sizeof(last_ticks),last_ticks.data(),8,VK_QUERY_RESULT_64_BIT|VK_QUERY_RESULT_WAIT_BIT));
        // The protocol records nanoseconds. Device ticks on RADV can span
        // several nanoseconds. Convert all endpoints before differencing.
        if(app.properties.limits.timestampPeriod!=1.0f) {
            for(auto& tick:last_ticks)tick=uint64_t(std::round(static_cast<long double>(tick)*app.properties.limits.timestampPeriod));
        }
        expect(last_ticks[3]>=last_ticks[0],"nonmonotonic GPU timestamps");return {last_ticks[3]-last_ticks[0],us(Clock::now()-begin)};
    }
    ~Timer(){vkDestroyQueryPool(app.device,queries,nullptr);}
};
Json verify(App& app,const vurigami::Gemm& g,GpuBuffer& a,GpuBuffer& b,GpuBuffer& c,GpuBuffer& scratch){
    struct Slice {uint32_t row,col,count;};std::vector<Slice> slices;uint32_t seed=0x56555249;
    auto next=[&](){seed=1664525u*seed+1013904223u;return seed;};unsigned count=std::min(32u,g.m);uint64_t bytes=0;
    for(unsigned i=0;i<64;i++){uint32_t row=i==0?0:i==1?g.m-count:next()%(g.m-count+1),col=i==0?0:i==1?g.n-1:next()%g.n;slices.push_back({row,col,count});bytes+=4*count;}
    uint64_t guard_start=bytes;bytes+=8*256;GpuBuffer staging(app,bytes,true);
    app.run([&](auto command){
        dependency(command,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_WRITE_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_TRANSFER_READ_BIT);uint64_t destination=0;
        auto copy=[&](GpuBuffer& buffer,uint64_t offset,uint64_t size){VkBufferCopy region{offset,destination,size};vkCmdCopyBuffer(command,buffer.value,staging.value,1,&region);destination+=size;};
        for(auto s:slices)copy(c,c.offset+4ULL*(uint64_t(s.col)*g.ldc+s.row),4*s.count);
        for(auto p:{&a,&b,&c,&scratch}){copy(*p,0,256);copy(*p,p->offset+p->bytes,256);}
        dependency(command,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_TRANSFER_WRITE_BIT,VK_PIPELINE_STAGE_HOST_BIT,VK_ACCESS_HOST_READ_BIT);
    });
    auto data=static_cast<const unsigned char*>(staging.mapped);expect(std::all_of(data+guard_start,data+bytes,[](auto x){return x==0xa5;}),"benchmark buffer guard corruption");
    std::array<double,4> sums{};for(uint32_t q=0;q<g.k;q++){double x=q%7+1,y=q%3+1,z=q%5+1,w=q%2+1;sums[0]+=x*z;sums[1]+=2*x*w;sums[2]+=2*y*z;sums[3]+=4*y*w;}
    double maximum_abs=0,maximum_relative=0;uint64_t destination=0;unsigned checked=0;
    for(auto s:slices)for(unsigned i=0;i<s.count;i++){
        auto row=s.row+i;double ar=int(row%17)-8,as=int(row%11)-5,bc=int(s.col%13)-6,bs=int(s.col%19)-9;
        double expected=(ar*bc*sums[0]+ar*bs*sums[1]+as*bc*sums[2]+as*bs*sums[3])/4096.0;float actual;std::memcpy(&actual,data+destination,4);destination+=4;
        double error=std::abs(actual-expected);maximum_abs=std::max(maximum_abs,error);maximum_relative=std::max(maximum_relative,error/std::max(1.0,std::abs(expected)));
        expect(std::isfinite(actual)&&error<=0.01+0.001*std::abs(expected),"benchmark CPU sample mismatch");++checked;
    }
    return Json::Object{{"checked_elements",checked},{"guards_ok",true},{"max_absolute_error",maximum_abs},{"max_scaled_error",maximum_relative}};
}
Json benchmark(App& app,Initializer& init,vurigami::Context& context,Timer& timer,const Json& r){
    auto g=test::gemm_problem<vurigami::Gemm>(r.at("problem"));
    auto begin=Clock::now();auto plan=context.prepare(g,{r.integer("workspace_limit",33554432),false});double prepare_us=us(Clock::now()-begin);auto info=plan.info();
    uint64_t required=info.a_bytes+info.b_bytes+info.c_bytes+std::max<uint64_t>(4,info.workspace_bytes)+2048;
    if(required>r.integer("memory_limit",uint64_t(3.5*1024*1024*1024)))return Json::Object{{"status","excluded"},{"reason","single-bank memory budget"},{"required_bytes",required}};
    
    GpuBuffer a(app,info.a_bytes),b(app,info.b_bytes),c(app,info.c_bytes),scratch(app,info.workspace_bytes);
    init.fill(a,g,0);init.fill(b,g,1);init.fill(c,g,2);init.fill(scratch,g,3);
    auto invocation=plan.bind({a.view(),b.view(),c.view(),scratch.view()});timer.measure(&invocation,1);auto before=verify(app,g,a,b,c,scratch);
    auto pilot=timer.measure(&invocation,1);double per_us=pilot.first/1000.0;
    unsigned maximum=unsigned(r.integer("max_repetitions",4096)),repetitions=per_us>0?unsigned(std::ceil(r.integer("target_us",20000)/per_us)):maximum;repetitions=std::clamp(repetitions,1u,maximum);
    auto calibration=timer.measure(&invocation,repetitions);if(calibration.first){double each=calibration.first/(1000.0*repetitions);repetitions=std::clamp(unsigned(std::ceil(r.integer("target_us",20000)/each)),1u,maximum);}
    Json::Array samples,host_samples,raw,ticks;unsigned rounds=unsigned(r.integer("samples",7));expect(rounds>=3&&rounds<=31&&maximum>=1&&maximum<=262144,"invalid benchmark protocol");
    uint64_t measured_ns=0,minimum_ns=r.integer("minimum_total_us",0)*1000ULL;
    for(unsigned round=0;round<rounds||measured_ns<minimum_ns;round++){expect(round<64,"minimum GPU duration not reached within 64 batches");auto t=timer.measure(&invocation,repetitions);measured_ns+=t.first;expect(t.first>0,"GPU timestamp window rounded to zero");raw.emplace_back(t.first);Json::Array stamps;for(auto tick:timer.last_ticks)stamps.emplace_back(tick);ticks.emplace_back(stamps);samples.emplace_back(t.first/(1000.0*repetitions));host_samples.emplace_back(t.second/repetitions);}
    init.fill(c,g,2);timer.measure(&invocation,1);auto after=verify(app,g,a,b,c,scratch);
    return Json::Object{{"status","measured"},{"kernel",info.kernel},{"matrix_size",info.matrix_size},{"family",info.family},{"tile_m",info.tile_m},{"tile_n",info.tile_n},{"depth_u",info.depth_u},{"groups",info.groups},{"split_tiles",info.split_tiles},{"workspace_bytes",info.workspace_bytes},{"allocated_bytes",required},{"extrapolated_profile",info.extrapolated_profile},{"prepare_us",prepare_us},{"repetitions",repetitions},{"samples_us",samples},{"measured_gpu_ns",measured_ns},{"window_ns",raw},{"timestamp_ticks_ns",ticks},{"host_batch_us_per_invocation",host_samples},{"correctness_before",before},{"correctness_after",after}};
}
// Release Vulkan objects before process-wide driver teardown.
struct Session {
    std::unique_ptr<App> app;
    std::unique_ptr<Initializer> init;
    std::unique_ptr<vurigami::Context> context;
    std::unique_ptr<Timer> timer;
    std::string exchange(const std::string& line);
};
std::string Session::exchange(const std::string& line){
    Json response=Json::Object{{"status","ok"}};
    try{auto r=Json::parse(line);if(r.has("id"))response["id"]=r.at("id");
        if(!app){app=std::make_unique<App>();init=std::make_unique<Initializer>(*app);context=std::make_unique<vurigami::Context>(app->attach());timer=std::make_unique<Timer>(*app);}
        if(r.at("op").string()=="capabilities"){
            Json::Array overhead;for(unsigned i=0;i<7;i++)overhead.emplace_back(timer->measure(nullptr,0).first);
            auto& p=app->properties;
            response["result"]=Json::Object{{"vendor_id",p.vendorID},{"device_id",p.deviceID},{"device",p.deviceName},{"family",app->caps.family},{"subgroup_matrix",app->caps.matrix_size!=4},{"matrix_size",app->caps.matrix_size},{"requires_subgroup_size_control",app->caps.requires_subgroup_size_control},{"description","direct Vurigami Vulkan; device-local buffers; GLSL/SPIR-V kernels"},{"driver_version",p.driverVersion},{"max_storage_buffer_binding_size",p.limits.maxStorageBufferRange},{"workgroup_storage",p.limits.maxComputeSharedMemorySize},{"timestamp_query",true},{"timestamp_period_ns",double(p.limits.timestampPeriod)},{"empty_window_ns",overhead}};
        }else {expect(r.at("op").string()=="benchmark","unsupported benchmark op");response["result"]=benchmark(*app,*init,*context,*timer,r);}
    }catch(const vurigami::Error& e){response["status"]=e.status==vurigami::Status::unsupported_operation?"unsupported_operation":e.status==vurigami::Status::unsupported_device?"unsupported_device":"vulkan_error";response["message"]=e.what();}
    catch(const std::exception& e){response["status"]="benchmark_error";response["message"]=e.what();}
    return response.dump();
}
}
int main(){Session session;std::string line;while(std::getline(std::cin,line))std::cout<<session.exchange(line)<<std::endl;}
