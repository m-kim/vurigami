#pragma once
#include <vurigami/webgpu.hpp>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>
#ifdef __EMSCRIPTEN__
#include <emscripten.h>
#else
#include <dawn/native/DawnNative.h>
#endif
namespace demo {
inline void expect(bool x,const char* message){if(!x)throw std::runtime_error(message);}
struct App {
#ifndef __EMSCRIPTEN__
    std::unique_ptr<dawn::native::Instance> native;
#endif
    WGPUInstance instance=nullptr;WGPUAdapter adapter=nullptr;WGPUDevice device=nullptr;WGPUQueue queue=nullptr;
    bool gpu_timestamps=false;
    bool probe_matrix=false;
    std::string probe_result;
    WGPULimits limits=WGPU_LIMITS_INIT;std::mutex mutex;std::string errors;
    void poll(){
#ifdef __EMSCRIPTEN__
        emscripten_sleep(1);
#else
        wgpuInstanceProcessEvents(instance);std::this_thread::sleep_for(std::chrono::milliseconds(1));
#endif
    }
    void wait(const std::atomic<bool>& done){auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(90);while(!done.load()){expect(std::chrono::steady_clock::now()<deadline,"WebGPU callback timeout");poll();}}
    explicit App(bool timestamps=false, uint64_t buffer_limit=1ULL<<30, bool allow_host_timing=false){try{
#ifdef __EMSCRIPTEN__
        instance=wgpuCreateInstance(nullptr);expect(instance,"create WebGPU instance");
        for(unsigned attempt=0;attempt<3&&!adapter;attempt++){
            struct Pending {std::atomic<bool> done{false};WGPUAdapter adapter=nullptr;};Pending result;
            WGPURequestAdapterOptions options=WGPU_REQUEST_ADAPTER_OPTIONS_INIT;options.powerPreference=WGPUPowerPreference_HighPerformance;
            WGPURequestAdapterCallbackInfo callback=WGPU_REQUEST_ADAPTER_CALLBACK_INFO_INIT;callback.mode=WGPUCallbackMode_AllowSpontaneous;callback.userdata1=&result;
            callback.callback=[](WGPURequestAdapterStatus status,WGPUAdapter adapter,WGPUStringView,void* user,void*){auto& p=*static_cast<Pending*>(user);if(status==WGPURequestAdapterStatus_Success)p.adapter=adapter;p.done=true;};
            wgpuInstanceRequestAdapter(instance,&options,callback);wait(result.done);adapter=result.adapter;
            if(!adapter)emscripten_sleep(100);
        }
#else
        const char* toggles_list[]={"allow_unsafe_apis","vulkan_enable_f16_on_nvidia"};bool workaround=std::getenv("VURIGAMI_ALLOW_NVIDIA_F16_WORKAROUND")!=nullptr;
        WGPUDawnTogglesDescriptor toggles=WGPU_DAWN_TOGGLES_DESCRIPTOR_INIT;toggles.enabledToggleCount=workaround?2:1;toggles.enabledToggles=toggles_list;
        WGPUInstanceDescriptor instance_desc=WGPU_INSTANCE_DESCRIPTOR_INIT;instance_desc.nextInChain=&toggles.chain;native=std::make_unique<dawn::native::Instance>(&instance_desc);instance=native->Get();
        WGPURequestAdapterOptions options=WGPU_REQUEST_ADAPTER_OPTIONS_INIT;
        options.nextInChain=&toggles.chain;
#ifdef __APPLE__
        options.backendType=WGPUBackendType_Metal;
#else
        options.backendType=WGPUBackendType_Vulkan;
#endif
        for(auto& candidate:native->EnumerateAdapters(&options)){
#ifndef __APPLE__
            WGPUAdapterInfo info=WGPU_ADAPTER_INFO_INIT;
            if(wgpuAdapterGetInfo(candidate.Get(),&info)!=WGPUStatus_Success)continue;
            bool target=info.vendorID==0x10de&&info.deviceID==0x1f15;
            wgpuAdapterInfoFreeMembers(info);
            if(!target && !std::getenv("VURIGAMI_ALLOW_ANY_ADAPTER"))continue;
#endif
            adapter=candidate.Get();wgpuAdapterAddRef(adapter);break;
        }
#endif
        expect(adapter,"no WebGPU adapter");auto caps=vurigami::webgpu::query(adapter);if(!caps.supported)throw vurigami::webgpu::Error(vurigami::webgpu::Status::unsupported_device,caps.reason);
        WGPULimits available=WGPU_LIMITS_INIT;expect(wgpuAdapterGetLimits(adapter,&available)==WGPUStatus_Success,"query adapter limits");
        WGPULimits requested=WGPU_LIMITS_INIT;requested.maxComputeWorkgroupStorageSize=available.maxComputeWorkgroupStorageSize;requested.maxComputeInvocationsPerWorkgroup=available.maxComputeInvocationsPerWorkgroup;requested.maxComputeWorkgroupSizeX=available.maxComputeWorkgroupSizeX;requested.maxStorageBufferBindingSize=std::min<uint64_t>(available.maxStorageBufferBindingSize,buffer_limit);requested.maxBufferSize=std::min<uint64_t>(available.maxBufferSize,buffer_limit);
        std::vector<WGPUFeatureName> features;
        probe_matrix=caps.matrix_probe_required;
        if(caps.subgroup_matrix || probe_matrix)features={WGPUFeatureName_ShaderF16,WGPUFeatureName_Subgroups,WGPUFeatureName_ChromiumExperimentalSubgroupMatrix};
        if(caps.requires_subgroup_size_control || probe_matrix)features.push_back(WGPUFeatureName_SubgroupSizeControl);
        gpu_timestamps=timestamps && wgpuAdapterHasFeature(adapter,WGPUFeatureName_TimestampQuery);
        expect(!timestamps || gpu_timestamps || allow_host_timing,"timestamp-query unavailable");
        if(gpu_timestamps)features.push_back(WGPUFeatureName_TimestampQuery);
        WGPUDeviceDescriptor desc=WGPU_DEVICE_DESCRIPTOR_INIT;desc.requiredFeatureCount=features.size();desc.requiredFeatures=features.data();desc.requiredLimits=&requested;
        desc.uncapturedErrorCallbackInfo.callback=[](WGPUDevice const*,WGPUErrorType,WGPUStringView message,void* user,void*){auto& app=*static_cast<App*>(user);std::lock_guard<std::mutex> guard(app.mutex);app.errors.append(message.data,message.length);app.errors+='\n';};desc.uncapturedErrorCallbackInfo.userdata1=this;
        struct DevicePending {std::atomic<bool> done{false};WGPUDevice device=nullptr;};DevicePending pending;
        WGPURequestDeviceCallbackInfo callback=WGPU_REQUEST_DEVICE_CALLBACK_INFO_INIT;callback.mode=WGPUCallbackMode_AllowSpontaneous;callback.userdata1=&pending;
        callback.callback=[](WGPURequestDeviceStatus status,WGPUDevice device,WGPUStringView,void* user,void*){auto& p=*static_cast<DevicePending*>(user);if(status==WGPURequestDeviceStatus_Success)p.device=device;p.done=true;};
        wgpuAdapterRequestDevice(adapter,&desc,callback);wait(pending.done);device=pending.device;expect(device,"request WebGPU device/features/limits");
        queue=wgpuDeviceGetQueue(device);expect(wgpuDeviceGetLimits(device,&limits)==WGPUStatus_Success,"query enabled limits");
    }catch(...){cleanup();throw;}}
    std::unique_ptr<vurigami::webgpu::Context> create_context(){
        using namespace vurigami::webgpu;
        auto ctx=std::make_unique<Context>(AttachInfo{adapter,device,true,probe_matrix});
        const auto selected=ctx->capabilities();
        if(!selected.subgroup_matrix || (!probe_matrix && selected.matrix_size!=8))return ctx;

        // Validate the production matrix shaders before any dispatch. Keep
        // successful pipelines cached and discard the entire context on error.
        struct Probe {std::atomic<bool> done{false};bool ok=false;std::string message;};
        auto result=std::make_shared<Probe>();
        WGPUPopErrorScopeCallbackInfo cb=WGPU_POP_ERROR_SCOPE_CALLBACK_INFO_INIT;
        cb.mode=WGPUCallbackMode_AllowSpontaneous;
        // The callback may arrive after the wait times out.
        cb.userdata1=new std::shared_ptr<Probe>(result);
        cb.callback=[](WGPUPopErrorScopeStatus status,WGPUErrorType type,WGPUStringView message,void* data,void*){
            std::unique_ptr<std::shared_ptr<Probe>> owner(static_cast<std::shared_ptr<Probe>*>(data));
            auto& p=**owner;
            p.ok=status==WGPUPopErrorScopeStatus_Success && type==WGPUErrorType_NoError;
            if(!p.ok && message.data){
                const auto length=message.length==WGPU_STRLEN?std::strlen(message.data):message.length;
                p.message.assign(message.data,std::min<size_t>(length,300));
            }
            p.done=true;
        };
        wgpuDevicePushErrorScope(device,WGPUErrorFilter_Validation);
        try{
            ctx->prepare({32,32,1024,1024,1024,32,Orientation::TN});
            ctx->prepare({32,32,1024,32,32,32,Orientation::NT});
        }catch(const Error& e){probe_result=e.what();}
        wgpuDevicePopErrorScope(device,cb);
        wait(result->done);
        if(result->ok && probe_result.empty()){
            probe_result=selected.reason+" validated by the device";
            return ctx;
        }
        probe_result="32-lane matrix pipeline rejected. "+(probe_result.empty()?result->message:probe_result);
        return std::make_unique<Context>(AttachInfo{adapter,device,true,false,true});
    }
    void check_errors(){std::lock_guard<std::mutex> guard(mutex);if(!errors.empty())throw std::runtime_error(errors);}
    void submit(WGPUCommandEncoder encoder){auto command=wgpuCommandEncoderFinish(encoder,nullptr);wgpuQueueSubmit(queue,1,&command);wgpuCommandBufferRelease(command);wgpuCommandEncoderRelease(encoder);}
    void cleanup(){if(queue)wgpuQueueRelease(queue);if(device)wgpuDeviceRelease(device);if(adapter)wgpuAdapterRelease(adapter);
#ifdef __EMSCRIPTEN__
        if(instance)wgpuInstanceRelease(instance);
#endif
        queue=nullptr;device=nullptr;adapter=nullptr;instance=nullptr;
    }
    ~App(){cleanup();}
};
struct Buffer {
    App& app;WGPUBuffer buffer=nullptr;uint64_t bytes,offset,total;std::vector<uint8_t> host;
    Buffer(App& a,uint64_t n):app(a),bytes(std::max<uint64_t>(n,4)),offset(std::max<uint64_t>(256,a.limits.minStorageBufferOffsetAlignment)),total(offset+bytes+256),host(size_t(total),0xa5){WGPUBufferDescriptor d=WGPU_BUFFER_DESCRIPTOR_INIT;d.size=total;d.usage=WGPUBufferUsage_Storage|WGPUBufferUsage_CopySrc|WGPUBufferUsage_CopyDst;buffer=wgpuDeviceCreateBuffer(app.device,&d);expect(buffer,"create storage buffer");}
    vurigami::webgpu::BufferView view()const{return {buffer,offset,bytes};}
    void upload(){wgpuQueueWriteBuffer(app.queue,buffer,0,host.data(),host.size());}
    std::vector<uint8_t> read(){
        WGPUBufferDescriptor d=WGPU_BUFFER_DESCRIPTOR_INIT;d.size=total;d.usage=WGPUBufferUsage_CopyDst|WGPUBufferUsage_MapRead;auto staging=wgpuDeviceCreateBuffer(app.device,&d);expect(staging,"create readback");
        auto command=wgpuDeviceCreateCommandEncoder(app.device,nullptr);wgpuCommandEncoderCopyBufferToBuffer(command,buffer,0,staging,0,total);app.submit(command);
        struct Pending {std::atomic<bool> done{false};bool okay=false;};Pending pending;
        WGPUBufferMapCallbackInfo callback=WGPU_BUFFER_MAP_CALLBACK_INFO_INIT;callback.mode=WGPUCallbackMode_AllowSpontaneous;callback.userdata1=&pending;
        callback.callback=[](WGPUMapAsyncStatus status,WGPUStringView,void* user,void*){auto& p=*static_cast<Pending*>(user);p.okay=status==WGPUMapAsyncStatus_Success;p.done=true;};
        wgpuBufferMapAsync(staging,WGPUMapMode_Read,0,size_t(total),callback);app.wait(pending.done);app.check_errors();expect(pending.okay,"readback map failed");
        auto* data=static_cast<const uint8_t*>(wgpuBufferGetConstMappedRange(staging,0,size_t(total)));expect(data,"readback mapped range");std::vector<uint8_t> result(data,data+total);wgpuBufferUnmap(staging);wgpuBufferRelease(staging);return result;
    }
    bool guards(const std::vector<uint8_t>& data)const{return std::all_of(data.begin(),data.begin()+offset,[](auto x){return x==0xa5;})&&std::all_of(data.begin()+offset+bytes,data.end(),[](auto x){return x==0xa5;});}
    ~Buffer(){if(buffer)wgpuBufferRelease(buffer);}
};
}
