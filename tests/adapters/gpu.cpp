#include "gemm_problem.hpp"
#include "support/vulkan_app.hpp"
#include <array>
#include <map>
using test::Json;
namespace {
const uint32_t tn[]={
#include "tn_spv.inc"
};
const uint32_t nt[]={
#include "nt_spv.inc"
};
const uint32_t portable[]={
#include "portable_spv.inc"
};
const uint32_t reduce[]={
#include "reduce_spv.inc"
};
struct ShaderHarness {
    App& app;VkDescriptorSetLayout descriptors{};VkPipelineLayout layout{};VkPipeline reduction{};
    std::map<std::string,VkPipeline> pipelines;
    ShaderHarness(App& a):app(a){
        std::array<VkDescriptorSetLayoutBinding,4> bindings{};for(uint32_t i=0;i<4;++i)bindings[i]={i,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1,VK_SHADER_STAGE_COMPUTE_BIT,nullptr};
        VkDescriptorSetLayoutCreateInfo di{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};di.bindingCount=4;di.pBindings=bindings.data();check(vkCreateDescriptorSetLayout(a.device,&di,nullptr,&descriptors));
        VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT,0,52};VkPipelineLayoutCreateInfo li{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};li.setLayoutCount=1;li.pSetLayouts=&descriptors;li.pushConstantRangeCount=1;li.pPushConstantRanges=&push;check(vkCreatePipelineLayout(a.device,&li,nullptr,&layout));
        const auto& limits=app.properties.limits;
        if(limits.maxComputeWorkGroupInvocations>=256 && limits.maxComputeWorkGroupSize[0]>=256)
            reduction=compile(reduce,sizeof(reduce),nullptr);
    }
    VkPipeline compile(const uint32_t* code,size_t bytes,const Json* kernel,bool transpose=false){
        VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};mi.codeSize=bytes;mi.pCode=code;VkShaderModule module;check(vkCreateShaderModule(app.device,&mi,nullptr,&module));
        uint32_t values[9]{};std::array<VkSpecializationMapEntry,9> entries{};if(kernel){const auto& k=*kernel;uint32_t v[]={k.at("n").u32(),k.at("m").u32(),k.at("depth_u").u32(),k.at("wave_n").u32(),k.at("wave_m").u32(),8,k.at("threads").u32(),transpose?1u:0u,app.caps.matrix_size};std::copy(std::begin(v),std::end(v),values);}
        for(uint32_t i=0;i<9;++i)entries[i]={i,i*4,4};VkSpecializationInfo spec{9,entries.data(),sizeof(values),values};
        VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};ci.layout=layout;ci.stage.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;ci.stage.stage=VK_SHADER_STAGE_COMPUTE_BIT;ci.stage.pName="main";ci.stage.module=module;ci.stage.pSpecializationInfo=kernel?&spec:nullptr;
        VkPipelineShaderStageRequiredSubgroupSizeCreateInfo size{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};
        size.requiredSubgroupSize=32;
        if(kernel && app.caps.requires_subgroup_size_control)ci.stage.pNext=&size;
        if(kernel && code!=portable)ci.stage.flags=VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
        VkPipeline out{};auto status=vkCreateComputePipelines(app.device,VK_NULL_HANDLE,1,&ci,nullptr,&out);vkDestroyShaderModule(app.device,module,nullptr);check(status);return out;
    }
    VkPipeline pipeline(const Json& k,bool is_tn){auto id=k.at("id").string();auto it=pipelines.find(id);if(it!=pipelines.end())return it->second;auto value=app.caps.matrix_size==4?compile(portable,sizeof(portable),&k,!is_tn):is_tn?compile(tn,sizeof(tn),&k):compile(nt,sizeof(nt),&k);pipelines.emplace(id,value);return value;}
    ~ShaderHarness(){for(auto& p:pipelines)vkDestroyPipeline(app.device,p.second,nullptr);vkDestroyPipeline(app.device,reduction,nullptr);vkDestroyPipelineLayout(app.device,layout,nullptr);vkDestroyDescriptorSetLayout(app.device,descriptors,nullptr);}
};
struct Pool {VkDevice device;VkDescriptorPool pool{};~Pool(){if(pool)vkDestroyDescriptorPool(device,pool,nullptr);}};
Json gemm(App& app,ShaderHarness& harness,const Json& request){
    const auto g=test::gemm_problem<vurigami::Gemm>(request.at("problem"),true);
    const auto m=g.m,n=g.n,depth=g.k,lda=g.lda,ldb=g.ldb,ldc=g.ldc;
    const vurigami_layouts::Problem shape{m,n,depth,lda,ldb,ldc,g.orientation,g.input_type};
    expect(shape.fits_index() && shape.valid_strides(),"invalid physical input");
    const bool automatic=request.flag("use_selector",false);
    const bool bf=g.input_type==vurigami::InputType::BF16;
    const bool is_tn=g.orientation==vurigami::Orientation::TN;
    std::unique_ptr<vurigami::Plan> selected;
    if(automatic) {
        vurigami::Context context(app.attach());
        selected=std::make_unique<vurigami::Plan>(context.prepare(g,{request.integer("workspace_limit",33554432),false}));
    } else {
        expect(vurigami_layouts::cooperative(g.orientation,g.input_type),"portable formats require use_selector");
    }
    auto scratch=selected?selected->info().workspace_bytes:request.at("plan").at("workspace_bytes").u64();
    Buffer a(app,shape.a_bytes()),b(app,shape.b_bytes()),c(app,4*shape.c_elements()),workspace(app,scratch);
    const auto& av=request.at(bf?"a_bf16_bits":"a_f16_bits").array();
    const auto& bv=request.at(bf?"b_bf16_bits":"b_f16_bits").array();
    expect(av.size()==shape.a_elements()&&bv.size()==shape.b_elements(),"input extent mismatch");
    auto* ap=reinterpret_cast<uint16_t*>(a.data+a.offset);auto* bp=reinterpret_cast<uint16_t*>(b.data+b.offset);
    for(size_t i=0;i<av.size();++i)ap[i]=uint16_t(av[i].u32());for(size_t i=0;i<bv.size();++i)bp[i]=uint16_t(bv[i].u32());
    std::vector<unsigned char> a_before(a.data,a.data+a.total),b_before(b.data,b.data+b.total);
    if(selected){
        auto op=selected->bind({a.view(),b.view(),c.view(),workspace.view()});
        for(uint64_t repeat=0;repeat<request.integer("repeats",2);++repeat)
            app.run([&](auto command){op.record(command);});
    }else{
        const auto& k=request.at("kernel");const auto& plan=request.at("plan");
        if(app.caps.matrix_size==4){
            const auto tm=k.at("m").u32(),tn=k.at("n").u32();
            expect(k.at("depth_u").u32()==16 && k.at("threads").u32()==tm*tn/16,
                   "portable shader requires a 4x4 tile per invocation");
        }
        auto pipeline=harness.pipeline(k,is_tn);VkDescriptorSet set{};Pool pool{app.device};
        VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,4};VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};pi.poolSizeCount=1;pi.pPoolSizes=&ps;pi.maxSets=1;check(vkCreateDescriptorPool(app.device,&pi,nullptr,&pool.pool));
        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};ai.descriptorPool=pool.pool;ai.descriptorSetCount=1;ai.pSetLayouts=&harness.descriptors;check(vkAllocateDescriptorSets(app.device,&ai,&set));
        std::array<VkDescriptorBufferInfo,4> infos{{{b.buffer,b.offset,b.bytes},{a.buffer,a.offset,a.bytes},{c.buffer,c.offset,c.bytes},{workspace.buffer,workspace.offset,workspace.bytes}}};
        std::array<VkWriteDescriptorSet,4> writes{};for(uint32_t i=0;i<4;++i){writes[i].sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;writes[i].dstSet=set;writes[i].dstBinding=i;writes[i].descriptorCount=1;writes[i].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;writes[i].pBufferInfo=&infos[i];}vkUpdateDescriptorSets(app.device,4,writes.data(),0,nullptr);
        uint32_t push[]{n,m,depth,ldb,lda,ldc,k.at("n").u32(),k.at("m").u32(),k.at("depth_u").u32(),2,0,plan.at("groups").u32(),plan.at("slots").u32()};
        for(uint64_t repeat=0;repeat<request.integer("repeats",2);++repeat){
            auto* cp=reinterpret_cast<uint32_t*>(c.data+c.offset);for(uint32_t col=0;col<n;++col)for(uint32_t row=0;row<m;++row)cp[col*ldc+row]=0x7fc00000;
            app.run([&](auto command){vkCmdBindPipeline(command,VK_PIPELINE_BIND_POINT_COMPUTE,pipeline);vkCmdBindDescriptorSets(command,VK_PIPELINE_BIND_POINT_COMPUTE,harness.layout,0,1,&set,0,nullptr);vkCmdPushConstants(command,harness.layout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(push),push);vkCmdDispatch(command,plan.at("groups").u32(),1,1);
                if(plan.at("split_tiles").u32()){
                    expect(harness.reduction,"Stream-K reduction requires 256 lanes");
                    VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};barrier.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;barrier.dstAccessMask=VK_ACCESS_SHADER_READ_BIT;
                    vkCmdPipelineBarrier(command,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,0,1,&barrier,0,nullptr,0,nullptr);vkCmdBindPipeline(command,VK_PIPELINE_BIND_POINT_COMPUTE,harness.reduction);vkCmdDispatch(command,(m*n+255)/256,1,1);
                }
            });
        }
    }
    Json::Array output;auto* cp=reinterpret_cast<uint32_t*>(c.data+c.offset);bool padding=true;
    for(uint32_t col=0;col<n;++col){for(uint32_t row=0;row<m;++row)output.emplace_back(cp[col*ldc+row]);for(uint32_t row=m;row<ldc;++row)padding&=cp[col*ldc+row]==0xa5a5a5a5;}
    auto guards=[](const Buffer& value){try{value.guards();return true;}catch(...){return false;}};
    return Json::Object{{"c_f32_bits",output},{"padding_ok",padding},{"guards_ok",guards(a)&&guards(b)&&guards(c)&&guards(workspace)},
        {"inputs_unchanged",std::equal(a_before.begin(),a_before.end(),a.data)&&std::equal(b_before.begin(),b_before.end(),b.data)}};
}
}
int main(){try{App app;ShaderHarness shaders(app);std::string line;while(std::getline(std::cin,line)){
    Json response=Json::Object{{"protocol",1},{"status","ok"}};try{auto r=Json::parse(line);response["id"]=r.at("id");expect(r.at("protocol").u64()==1,"unsupported protocol");
    if(r.at("op").string()=="capabilities")response["result"]=Json::Object{{"matrix_size",app.caps.matrix_size}};
    else {expect(r.at("op").string()=="gemm","unsupported request");response["result"]=gemm(app,shaders,r);}}catch(const std::exception& e){response["status"]="adapter_error";response["message"]=e.what();}std::cout<<response.dump()<<std::endl;
}}catch(const std::exception& e){std::cerr<<"GPU adapter initialization failed: "<<e.what()<<"\n";return 1;}}
