#include <origami/vulkan.hpp>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <limits>
#include <vector>

// The application owns every Vulkan object below. The library creates neither
// a device nor a queue and never submits, waits, allocates operand memory or copies.
static void check(VkResult r){if(r!=VK_SUCCESS)throw std::runtime_error("Vulkan "+std::to_string(r));}
static void expect(bool b,const char* m){if(!b)throw std::runtime_error(m);}
struct App {
    VkInstance instance{};VkPhysicalDevice physical{};VkDevice device{};VkQueue queue{};
    VkCommandPool pool{};VkCommandBuffer command{};VkFence fence{};
    VkPhysicalDeviceProperties properties{};VkPhysicalDeviceMemoryProperties memory{};
    App(){
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};app.apiVersion=VK_API_VERSION_1_3;
        VkInstanceCreateInfo ii{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};ii.pApplicationInfo=&app;
        check(vkCreateInstance(&ii,nullptr,&instance));
        uint32_t count=0;check(vkEnumeratePhysicalDevices(instance,&count,nullptr));
        std::vector<VkPhysicalDevice> devices(count);check(vkEnumeratePhysicalDevices(instance,&count,devices.data()));
        for(auto d:devices)if(origami::query(instance,d).supported){physical=d;break;}
        expect(physical,"no supported Origami family package");
        vkGetPhysicalDeviceProperties(physical,&properties);vkGetPhysicalDeviceMemoryProperties(physical,&memory);
        vkGetPhysicalDeviceQueueFamilyProperties(physical,&count,nullptr);std::vector<VkQueueFamilyProperties> families(count);
        vkGetPhysicalDeviceQueueFamilyProperties(physical,&count,families.data());
        uint32_t family=0;while(family<count&&!(families[family].queueFlags&VK_QUEUE_COMPUTE_BIT))++family;
        expect(family<count,"no compute queue");
        float priority=1;VkDeviceQueueCreateInfo qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};qi.queueFamilyIndex=family;qi.queueCount=1;qi.pQueuePriorities=&priority;
        VkPhysicalDeviceCooperativeMatrixFeaturesKHR cm{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};cm.cooperativeMatrix=VK_TRUE;
        VkPhysicalDeviceSubgroupSizeControlFeatures subgroup{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES};subgroup.pNext=&cm;subgroup.computeFullSubgroups=VK_TRUE;
        VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};f12.pNext=&subgroup;f12.shaderFloat16=VK_TRUE;f12.vulkanMemoryModel=VK_TRUE;f12.vulkanMemoryModelDeviceScope=VK_TRUE;
        VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};f11.pNext=&f12;f11.storageBuffer16BitAccess=VK_TRUE;
        const char* extension=VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME;
        VkDeviceCreateInfo di{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};di.pNext=&f11;di.queueCreateInfoCount=1;di.pQueueCreateInfos=&qi;di.enabledExtensionCount=1;di.ppEnabledExtensionNames=&extension;
        check(vkCreateDevice(physical,&di,nullptr,&device));vkGetDeviceQueue(device,family,0,&queue);
        VkCommandPoolCreateInfo pi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};pi.queueFamilyIndex=family;pi.flags=VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        check(vkCreateCommandPool(device,&pi,nullptr,&pool));
        VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};ai.commandPool=pool;ai.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY;ai.commandBufferCount=1;
        check(vkAllocateCommandBuffers(device,&ai,&command));
        VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};check(vkCreateFence(device,&fi,nullptr,&fence));
    }
    origami::AttachInfo attach() const{return {instance,physical,device,{true,true,true,true,true,true},VK_NULL_HANDLE};}
    void run(const std::function<void(VkCommandBuffer)>& record){
        check(vkResetCommandBuffer(command,0));check(vkResetFences(device,1,&fence));
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};check(vkBeginCommandBuffer(command,&begin));
        VkMemoryBarrier before{VK_STRUCTURE_TYPE_MEMORY_BARRIER};before.srcAccessMask=VK_ACCESS_HOST_WRITE_BIT;before.dstAccessMask=VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(command,VK_PIPELINE_STAGE_HOST_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,0,1,&before,0,nullptr,0,nullptr);
        record(command);
        VkMemoryBarrier after{VK_STRUCTURE_TYPE_MEMORY_BARRIER};after.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;after.dstAccessMask=VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(command,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_HOST_BIT,0,1,&after,0,nullptr,0,nullptr);
        check(vkEndCommandBuffer(command));VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};submit.commandBufferCount=1;submit.pCommandBuffers=&command;
        check(vkQueueSubmit(queue,1,&submit,fence));check(vkWaitForFences(device,1,&fence,VK_TRUE,30000000000ULL));
    }
    ~App(){if(device){vkDeviceWaitIdle(device);vkDestroyFence(device,fence,nullptr);vkDestroyCommandPool(device,pool,nullptr);vkDestroyDevice(device,nullptr);}if(instance)vkDestroyInstance(instance,nullptr);}
};
struct Buffer {
    App& app;VkBuffer buffer{};VkDeviceMemory memory{};unsigned char* data=nullptr;VkDeviceSize bytes,offset,total;
    Buffer(App& a,VkDeviceSize n):app(a),bytes(std::max<VkDeviceSize>(4,n)){
        offset=std::max<VkDeviceSize>(256,a.properties.limits.minStorageBufferOffsetAlignment);total=offset+bytes+256;
        VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};bi.size=total;bi.usage=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;bi.sharingMode=VK_SHARING_MODE_EXCLUSIVE;
        check(vkCreateBuffer(a.device,&bi,nullptr,&buffer));VkMemoryRequirements req;vkGetBufferMemoryRequirements(a.device,buffer,&req);
        uint32_t type=0;const auto flags=VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        while(type<a.memory.memoryTypeCount&&(!(req.memoryTypeBits&(1u<<type))||(a.memory.memoryTypes[type].propertyFlags&flags)!=flags))++type;
        expect(type<a.memory.memoryTypeCount,"example requires host-visible coherent storage buffers");
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};ai.allocationSize=req.size;ai.memoryTypeIndex=type;
        check(vkAllocateMemory(a.device,&ai,nullptr,&memory));check(vkBindBufferMemory(a.device,buffer,memory,0));
        void* mapped;check(vkMapMemory(a.device,memory,0,VK_WHOLE_SIZE,0,&mapped));data=static_cast<unsigned char*>(mapped);std::memset(data,0xa5,total);
    }
    origami::BufferView view() const{return {buffer,offset,bytes};}
    void guards()const {for(VkDeviceSize i=0;i<offset;++i)expect(data[i]==0xa5,"prefix overwritten");for(auto i=offset+bytes;i<total;++i)expect(data[i]==0xa5,"suffix overwritten");}
    ~Buffer(){if(data)vkUnmapMemory(app.device,memory);vkDestroyBuffer(app.device,buffer,nullptr);vkFreeMemory(app.device,memory,nullptr);}
};
// Portable host conversion for the example's synthetic inputs; no CUDA headers.
static uint16_t half(float f){
    const uint16_t sign=std::signbit(f)?0x8000:0;const float x=std::abs(f);
    if(x==0)return sign;
    if(std::isnan(x))return sign|0x7e00;
    if(std::isinf(x))return sign|0x7c00;
    int exponent=0;const float fraction=std::frexp(x,&exponent);
    if(exponent < -13)return sign|uint16_t(std::nearbyint(std::ldexp(x,24)));
    int mantissa=int(std::nearbyint(fraction*2048));
    if(mantissa==2048){mantissa=1024;++exponent;}
    if(exponent>16)return sign|0x7c00;
    return sign|uint16_t((exponent+14)*1024+mantissa-1024);
}
static float unhalf(uint16_t bits){
    const unsigned exponent=(bits>>10)&31,mantissa=bits&1023;
    const float value=exponent==0?std::ldexp(float(mantissa),-24):
        exponent==31?(mantissa?std::numeric_limits<float>::quiet_NaN():std::numeric_limits<float>::infinity()):std::ldexp(float(1024+mantissa),int(exponent)-25);
    return bits&0x8000?-value:value;
}
static void rejects(const std::function<void()>& f,origami::Status status){try{f();}catch(const origami::Error& e){expect(e.status==status,"wrong error status");return;}throw std::runtime_error("invalid call accepted");}
static void test(App& app,origami::Context& context,origami::Orientation orientation,uint32_t m,uint32_t n,uint32_t k,bool padded,bool no_workspace,unsigned& split_count){
    const bool tn=orientation==origami::Orientation::TN;
    origami::Gemm gemm{m,n,k,(tn?k:m)+(padded?8u:0u),(tn?k:n)+(padded?16u:0u),m+(padded?7u:0u),orientation};
    auto plan=context.prepare(gemm,{no_workspace?0ULL:32ULL*1024*1024,false});const auto info=plan.info();
    if(info.split_tiles)++split_count;
    Buffer a(app,info.a_bytes),b(app,info.b_bytes),c(app,info.c_bytes),other(app,info.c_bytes),workspace(app,info.workspace_bytes);
    auto* ap=reinterpret_cast<uint16_t*>(a.data+a.offset);auto* bp=reinterpret_cast<uint16_t*>(b.data+b.offset);
    for(size_t i=0;i<info.a_bytes/2;++i)ap[i]=half(float(int(i%29)-14)/19);
    for(size_t i=0;i<info.b_bytes/2;++i)bp[i]=half(float(int(i%23)-11)/17);
    auto poison=[&](Buffer& output){auto* p=reinterpret_cast<uint32_t*>(output.data+output.offset);for(uint32_t col=0;col<n;++col)for(uint32_t row=0;row<m;++row)p[col*gemm.ldc+row]=0x7fc00000;};
    poison(c);poison(other);
    origami::Bindings bindings{a.view(),b.view(),c.view(),workspace.view()};
    auto invalid=bindings;invalid.a.bytes=0;rejects([&]{plan.bind(invalid);},origami::Status::invalid_argument);
    invalid=bindings;invalid.c=a.view();rejects([&]{plan.bind(invalid);},origami::Status::invalid_argument);
    invalid=bindings;invalid.a.offset++;rejects([&]{plan.bind(invalid);},origami::Status::invalid_argument);
    if(info.workspace_bytes){invalid=bindings;invalid.workspace.bytes=0;rejects([&]{plan.bind(invalid);},origami::Status::invalid_argument);}
    auto first=plan.bind(bindings);bindings.c=other.view();auto second=plan.bind(bindings);
    // Both bindings exist before either records. Sharing mutable descriptor sets
    // would leave the first output poisoned and fail this check.
    app.run([&](auto command){first.record(command);
        VkMemoryBarrier reuse{VK_STRUCTURE_TYPE_MEMORY_BARRIER};reuse.srcAccessMask=VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT;reuse.dstAccessMask=reuse.srcAccessMask;
        vkCmdPipelineBarrier(command,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,0,1,&reuse,0,nullptr,0,nullptr);
        second.record(command);
    });
    for(Buffer* out:{&c,&other}){
        auto* cp=reinterpret_cast<float*>(out->data+out->offset);
        for(uint32_t col=0;col<n;++col)for(uint32_t row=0;row<m;++row){
            double reference=0;for(uint32_t q=0;q<k;++q)reference+=double(unhalf(ap[tn?row*gemm.lda+q:q*gemm.lda+row]))*unhalf(bp[tn?col*gemm.ldb+q:q*gemm.ldb+col]);
            float value=cp[col*gemm.ldc+row];
            if(!std::isfinite(value)||std::abs(value-reference)>0.003+0.002*std::abs(reference))throw std::runtime_error("CPU reference mismatch");
        }
        auto* bits=reinterpret_cast<uint32_t*>(out->data+out->offset);
        for(uint32_t col=0;col<n;++col)for(uint32_t row=m;row<gemm.ldc;++row)expect(bits[col*gemm.ldc+row]==0xa5a5a5a5,"output stride padding overwritten");
        out->guards();
    }
    a.guards();b.guards();workspace.guards();
    std::cout<<"PASS "<<(tn?"TN":"NT")<<" "<<m<<"x"<<n<<"x"<<k<<" "<<info.kernel<<" groups="<<info.groups<<" split_tiles="<<info.split_tiles<<" workspace="<<info.workspace_bytes<<" padded="<<padded<<"\n";
}
int main(){try{
    App app;
    auto missing=app.attach();missing.enabled.cooperative_matrix=false;
    rejects([&]{origami::Context unused(missing);},origami::Status::invalid_argument);
    missing=app.attach();missing.enabled.compute_full_subgroups=false;
    rejects([&]{origami::Context unused(missing);},origami::Status::invalid_argument);
    origami::Context context(app.attach());
    rejects([&]{context.prepare({0,32,64,64,64,32});},origami::Status::invalid_argument);
    rejects([&]{context.prepare({1,1,1,1,1,1});},origami::Status::unsupported_operation);
    rejects([&]{context.prepare({64,32,128,1,128,64});},origami::Status::invalid_argument);
    rejects([&]{context.prepare({UINT32_MAX,UINT32_MAX,UINT32_MAX,UINT32_MAX,UINT32_MAX,UINT32_MAX});},origami::Status::unsupported_operation);
    rejects([&]{origami::Plan{}.info();},origami::Status::invalid_argument);
    rejects([&]{origami::Invocation{}.record(app.command);},origami::Status::invalid_argument);
    unsigned split_count=0,cases=0;
    for(auto o:{origami::Orientation::TN,origami::Orientation::NT}){
        for(bool padded:{false,true})for(bool direct:{false,true}){
            test(app,context,o,96,32,640,padded,direct,split_count);++cases;
        }
        test(app,context,o,32,32,8192,true,false,split_count);++cases;
        test(app,context,o,256,128,512,false,false,split_count);++cases;
    }
    expect(split_count>0,"suite did not exercise split Stream-K reduction");
    std::cout<<"PASS: "<<cases<<" operations, "<<2*cases<<" immutable bindings, "<<split_count<<" split Stream-K operations; CPU references, NaN poisoning, offsets, guards, padding, errors\n";
}catch(const std::exception& e){std::cerr<<"FAIL: "<<e.what()<<"\n";return 1;}}
