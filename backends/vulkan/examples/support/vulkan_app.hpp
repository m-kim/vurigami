#pragma once
#include <vurigami/vulkan.hpp>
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
    vurigami::Capabilities caps;
    bool device_addresses=false;
    explicit App(bool request_addresses=false){
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};app.apiVersion=VK_API_VERSION_1_3;
        VkInstanceCreateInfo ii{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};ii.pApplicationInfo=&app;
        uint32_t count=0;
        check(vkEnumerateInstanceExtensionProperties(nullptr,&count,nullptr));
        std::vector<VkExtensionProperties> available(count);
        check(vkEnumerateInstanceExtensionProperties(nullptr,&count,available.data()));
        const char* portability=VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME;
        for(const auto& e:available)if(!std::strcmp(e.extensionName,portability)){
            ii.flags|=VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
            ii.enabledExtensionCount=1;ii.ppEnabledExtensionNames=&portability;
        }
        check(vkCreateInstance(&ii,nullptr,&instance));
        check(vkEnumeratePhysicalDevices(instance,&count,nullptr));
        std::vector<VkPhysicalDevice> devices(count);check(vkEnumeratePhysicalDevices(instance,&count,devices.data()));
        for(auto d:devices){
            auto candidate=vurigami::query(instance,d);
            if(!candidate.supported)continue;
            if(!physical || (request_addresses && candidate.buffer_device_address!=caps.buffer_device_address
                    ? candidate.buffer_device_address : candidate.matrix_size>caps.matrix_size)){
                physical=d;caps=candidate;
            }
        }
        expect(physical,"no compatible Vulkan 1.2 compute device");
        device_addresses=request_addresses && caps.buffer_device_address;
        vkGetPhysicalDeviceProperties(physical,&properties);vkGetPhysicalDeviceMemoryProperties(physical,&memory);
        vkGetPhysicalDeviceQueueFamilyProperties(physical,&count,nullptr);std::vector<VkQueueFamilyProperties> families(count);
        vkGetPhysicalDeviceQueueFamilyProperties(physical,&count,families.data());
        uint32_t family=0;while(family<count&&!(families[family].queueFlags&VK_QUEUE_COMPUTE_BIT))++family;
        expect(family<count,"no compute queue");
        float priority=1;VkDeviceQueueCreateInfo qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};qi.queueFamilyIndex=family;qi.queueCount=1;qi.pQueuePriorities=&priority;
        VkPhysicalDeviceCooperativeMatrixFeaturesKHR cm{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};cm.cooperativeMatrix=VK_TRUE;
        VkPhysicalDeviceSubgroupSizeControlFeatures subgroup{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES};subgroup.pNext=&cm;subgroup.computeFullSubgroups=VK_TRUE;
        subgroup.subgroupSizeControl=caps.requires_subgroup_size_control;
        VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
        f12.bufferDeviceAddress=device_addresses;
        VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};f11.pNext=&f12;f11.storageBuffer16BitAccess=VK_TRUE;
        std::vector<const char*> extensions;
        VkDeviceCreateInfo di{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        di.queueCreateInfoCount=1;di.pQueueCreateInfos=&qi;
        if(caps.matrix_size!=4){
            f12.pNext=&subgroup;f12.shaderFloat16=VK_TRUE;f12.vulkanMemoryModel=VK_TRUE;f12.vulkanMemoryModelDeviceScope=VK_TRUE;
            di.pNext=&f11;
            extensions.push_back(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
            if(properties.apiVersion<VK_API_VERSION_1_3)extensions.push_back(VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME);
        }else if(device_addresses)di.pNext=&f12;
        check(vkEnumerateDeviceExtensionProperties(physical,nullptr,&count,nullptr));
        available.resize(count);
        check(vkEnumerateDeviceExtensionProperties(physical,nullptr,&count,available.data()));
        for(const auto& e:available)if(!std::strcmp(e.extensionName,"VK_KHR_portability_subset"))
            extensions.push_back(e.extensionName);
        di.enabledExtensionCount=uint32_t(extensions.size());di.ppEnabledExtensionNames=extensions.data();
        check(vkCreateDevice(physical,&di,nullptr,&device));vkGetDeviceQueue(device,family,0,&queue);
        VkCommandPoolCreateInfo pi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};pi.queueFamilyIndex=family;pi.flags=VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        check(vkCreateCommandPool(device,&pi,nullptr,&pool));
        VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};ai.commandPool=pool;ai.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY;ai.commandBufferCount=1;
        check(vkAllocateCommandBuffers(device,&ai,&command));
        VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};check(vkCreateFence(device,&fi,nullptr,&fence));
    }
    vurigami::AttachInfo attach() const{
        vurigami::AttachInfo info{instance,physical,device,{}};
        if(caps.matrix_size!=4)info.enabled={true,true,true,true,true,true,caps.requires_subgroup_size_control};
        if(device_addresses){
            info.enabled.buffer_device_address=true;
            info.addressing=vurigami::Addressing::device_address;
        }
        return info;
    }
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
        if(a.device_addresses)bi.usage|=VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        check(vkCreateBuffer(a.device,&bi,nullptr,&buffer));VkMemoryRequirements req;vkGetBufferMemoryRequirements(a.device,buffer,&req);
        uint32_t type=0;const auto flags=VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        while(type<a.memory.memoryTypeCount&&(!(req.memoryTypeBits&(1u<<type))||(a.memory.memoryTypes[type].propertyFlags&flags)!=flags))++type;
        expect(type<a.memory.memoryTypeCount,"example requires host-visible coherent storage buffers");
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};ai.allocationSize=req.size;ai.memoryTypeIndex=type;
        VkMemoryAllocateFlagsInfo flagsInfo{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
        flagsInfo.flags=VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
        if(a.device_addresses)ai.pNext=&flagsInfo;
        check(vkAllocateMemory(a.device,&ai,nullptr,&memory));check(vkBindBufferMemory(a.device,buffer,memory,0));
        void* mapped;check(vkMapMemory(a.device,memory,0,VK_WHOLE_SIZE,0,&mapped));data=static_cast<unsigned char*>(mapped);std::memset(data,0xa5,total);
    }
    vurigami::BufferView view() const{return {buffer,offset,bytes};}
    VkDeviceAddress address() const {
        expect(app.device_addresses,"bufferDeviceAddress disabled");
        VkBufferDeviceAddressInfo info{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
        info.buffer=buffer;
        const auto base=vkGetBufferDeviceAddress(app.device,&info);
        expect(base!=0,"buffer has no device address");
        return base+offset;
    }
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
