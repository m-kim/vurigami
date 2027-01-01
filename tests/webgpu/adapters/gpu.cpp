#include "json.hpp"
#include "app.hpp"
#include "backend.hpp"
#include <array>
using test::Json;
namespace {
vurigami::webgpu::Gemm problem(const Json& g){auto o=g.text("orientation","TN")=="TN"?vurigami::webgpu::Orientation::TN:vurigami::webgpu::Orientation::NT;return {g.at("m").u32(),g.at("n").u32(),g.at("k").u32(),g.at("lda").u32(),g.at("ldb").u32(),g.at("ldc").u32(),o};}
vurigami::webgpu::Plan prepare(vurigami::webgpu::Context& context,const vurigami::webgpu::Gemm& g,const Json& r){
    if(r.flag("use_selector",false))return context.prepare(g,{r.integer("workspace_limit",33554432),false,r.flag("portable_direct",false)});
    auto orientation=g.orientation==vurigami::webgpu::Orientation::TN?vurigami_layouts::Orientation::TN:vurigami_layouts::Orientation::NT;
    auto catalog=vurigami_layouts::kernels(orientation);auto found=std::find_if(catalog.begin(),catalog.end(),[&](auto& k){return k.id==r.at("kernel").at("id").string();});demo::expect(found!=catalog.end(),"unknown kernel");auto index=size_t(found-catalog.begin());vurigami_layouts::Plan choice;
    if(g.orientation==vurigami::webgpu::Orientation::TN){vurigami_sk::Plan p;demo::expect(vurigami_sk::make_plan({g.n,g.m,g.k,g.ldb,g.lda,g.ldc},vurigami_sk::profile(),vurigami_sk::kernels()[index],r.at("plan").at("groups").u32(),p),"illegal forced plan");choice=vurigami_layouts::view_plan(p,orientation);}
    else {vurigami_nt::Plan p;demo::expect(vurigami_nt::make_plan({g.n,g.m,g.k,g.ldb,g.lda,g.ldc},vurigami_nt::profile(),vurigami_nt::kernels()[index],r.at("plan").at("groups").u32(),p),"illegal forced plan");choice=vurigami_layouts::view_plan(p,orientation);}
    choice.slots=r.at("plan").at("slots").u32();choice.workspace=r.at("plan").at("workspace_bytes").u64();demo::expect(choice.split_tiles==r.at("plan").at("split_tiles").u32(),"split count disagrees with independent oracle");return vurigami::webgpu::detail::Access::prepare_exact(context,g,choice);
}
Json gemm(demo::App& app,vurigami::webgpu::Context& context,const Json& r){
    auto g=problem(r.at("problem"));auto plan=prepare(context,g,r);const auto info=plan.info();
    demo::Buffer a(app,info.a_bytes),b(app,info.b_bytes),c(app,info.c_bytes),scratch(app,info.workspace_bytes);
    const auto& av=r.at("a_f16_bits").array();const auto& bv=r.at("b_f16_bits").array();demo::expect(av.size()*2==a.bytes&&bv.size()*2==b.bytes,"input size mismatch");
    for(size_t i=0;i<av.size();i++){uint16_t v=uint16_t(av[i].u32());std::memcpy(a.host.data()+a.offset+2*i,&v,2);}for(size_t i=0;i<bv.size();i++){uint16_t v=uint16_t(bv[i].u32());std::memcpy(b.host.data()+b.offset+2*i,&v,2);}
    a.upload();b.upload();scratch.upload();auto invocation=plan.bind({a.view(),b.view(),c.view(),scratch.view()});
    for(uint64_t repeat=0;repeat<r.integer("repeats",2);repeat++){
        for(uint32_t col=0;col<g.n;col++)for(uint32_t row=0;row<g.m;row++){uint32_t poison=0x7fc00000;std::memcpy(c.host.data()+c.offset+4ULL*(col*g.ldc+row),&poison,4);}c.upload();
        auto command=wgpuDeviceCreateCommandEncoder(app.device,nullptr);invocation.record(command);app.submit(command);
    }
    auto cv=c.read(),s=scratch.read(),ar=a.read(),br=b.read();app.check_errors();Json::Array values;bool padding=true;
    for(uint32_t col=0;col<g.n;col++)for(uint32_t row=0;row<g.ldc;row++){
        uint32_t bits;std::memcpy(&bits,cv.data()+c.offset+4ULL*(col*g.ldc+row),4);if(row<g.m)values.emplace_back(bits);else padding&=bits==0xa5a5a5a5;
    }
    return Json::Object{{"c_f32_bits",values},{"kernel",info.kernel},{"groups",info.groups},{"split_tiles",info.split_tiles},{"workspace_bytes",info.workspace_bytes},{"guards_ok",a.guards(ar)&&b.guards(br)&&c.guards(cv)&&scratch.guards(s)},{"padding_ok",padding},{"inputs_unchanged",ar==a.host&&br==b.host}};
}
std::string exchange(const std::string& line){static std::unique_ptr<demo::App> app;static std::unique_ptr<vurigami::webgpu::Context> context;Json response=Json::Object{{"protocol",1},{"id",nullptr},{"status","ok"}};
 try{auto r=Json::parse(line);response["id"]=r.at("id");demo::expect(r.at("protocol").u64()==1,"unsupported protocol");if(!app){app=std::make_unique<demo::App>();context=app->create_context();}
    if(r.at("op").string()=="capabilities"){auto c=context->capabilities();response["result"]=Json::Object{{"supported",c.supported},{"family",c.family},{"matrix_size",c.matrix_size},{"selection_reason",app->probe_result.empty()?c.reason:app->probe_result},{"vendor_id",c.vendor_id},{"device_id",c.device_id},{"subgroup_size",c.subgroup_size},{"storage_bytes",app->limits.maxComputeWorkgroupStorageSize},{"workgroup_invocations",app->limits.maxComputeInvocationsPerWorkgroup}};}
    else if(r.at("op").string()=="demo"){
        Json::Array cases;
        for(auto orientation:{"TN","NT"})for(auto shape:{std::array<uint32_t,3>{96,32,640},std::array<uint32_t,3>{32,32,8192}}){
            auto m=shape[0],n=shape[1],k=shape[2];bool tn=std::string(orientation)=="TN";
            Json::Array a(size_t(m)*k,Json(0x3c00u)),b(size_t(n)*k,Json(0x3800u));
            Json request=Json::Object{{"use_selector",true},{"problem",Json::Object{{"m",m},{"n",n},{"k",k},{"lda",tn?k:m},{"ldb",tn?k:n},{"ldc",m},{"orientation",orientation}}},{"a_f16_bits",a},{"b_f16_bits",b},{"repeats",2}};
            auto result=gemm(*app,*context,request);float expected=float(k)/2;uint32_t bits;std::memcpy(&bits,&expected,4);
            for(auto& value:result.at("c_f32_bits").array())demo::expect(value.u32()==bits,"demo CPU reference mismatch");
            demo::expect(result.at("guards_ok").boolean()&&result.at("padding_ok").boolean()&&result.at("inputs_unchanged").boolean(),"demo buffer corruption");
            cases.emplace_back(Json::Object{{"orientation",orientation},{"m",m},{"n",n},{"k",k},{"kernel",result.at("kernel")},{"groups",result.at("groups")},{"split_tiles",result.at("split_tiles")},{"status","PASS"}});
        }
        response["result"]=Json::Object{{"status","PASS"},{"cases",cases}};
    }
    else {demo::expect(r.at("op").string()=="gemm","unsupported operation");response["result"]=gemm(*app,*context,r);}
 }catch(const vurigami::webgpu::Error& e){response["status"]=e.status==vurigami::webgpu::Status::unsupported_device?"unsupported_device":e.status==vurigami::webgpu::Status::unsupported_operation?"unsupported_operation":e.status==vurigami::webgpu::Status::invalid_argument?"invalid_argument":"webgpu_error";response["message"]=e.what();}catch(const std::exception& e){response["status"]="adapter_error";response["message"]=e.what();}return response.dump();}
}
extern "C" const char* vurigami_gpu_request(const char* line){static std::string output;output=exchange(line);return output.c_str();}
int main(){std::string line;while(std::getline(std::cin,line))std::cout<<exchange(line)<<std::endl;return 0;}
