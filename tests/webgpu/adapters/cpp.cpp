#include "mock_webgpu.hpp"
#include <vurigami/core/layouts.hpp>
#include <vurigami/webgpu.hpp>
#include <algorithm>
#include <iostream>
#include <limits>
#include <memory>
#include <thread>
using test::Json;
namespace {
Json kernel(const vurigami_layouts::Kernel& k){return Json::Object{{"id",k.id},{"m",k.tm},{"n",k.tn},{"depth_u",k.depth_u},{"wave_m",k.wm},{"wave_n",k.wn},{"threads",k.threads},{"shared_bytes",k.shared}};}
Json plan(const vurigami_layouts::Plan& p){return Json::Object{{"id",p.id},{"kernel",kernel(p.kernel)},{"tiles",p.tiles},{"iterations",p.iterations},{"groups",p.groups},{"slots",p.slots},{"split_tiles",p.split_tiles},{"partial_segments",p.partial_segments},{"workspace_bytes",p.workspace}};}
Json info(const vurigami::webgpu::PlanInfo& p){return Json::Object{{"kernel",p.kernel},{"family",p.family},{"m",p.tile_m},{"n",p.tile_n},{"depth_u",p.depth_u},{"groups",p.groups},{"split_tiles",p.split_tiles},{"workspace_bytes",p.workspace_bytes},{"a_bytes",p.a_bytes},{"b_bytes",p.b_bytes},{"c_bytes",p.c_bytes},{"extrapolated",p.extrapolated_profile}};}
vurigami::webgpu::Orientation orientation(const Json& r){auto s=r.text("orientation","TN");return s=="TN"?vurigami::webgpu::Orientation::TN:s=="NT"?vurigami::webgpu::Orientation::NT:static_cast<vurigami::webgpu::Orientation>(99);}
vurigami::webgpu::Gemm problem(const Json& r){auto o=orientation(r);uint32_t m=r.at("m").u32(),n=r.at("n").u32(),k=r.at("k").u32();return {m,n,k,(r.has("lda")?r.at("lda").u32():(o==vurigami::webgpu::Orientation::TN?k:m)),(r.has("ldb")?r.at("ldb").u32():(o==vurigami::webgpu::Orientation::TN?k:n)),(r.has("ldc")?r.at("ldc").u32():m),o};}
vurigami_layouts::Orientation layout(const vurigami::webgpu::Gemm& g){return g.orientation==vurigami::webgpu::Orientation::TN?vurigami_layouts::Orientation::TN:vurigami_layouts::Orientation::NT;}
vurigami_layouts::Problem shape(const vurigami::webgpu::Gemm& g){return {g.m,g.n,g.k,g.lda,g.ldb,g.ldc,layout(g)};}
vurigami::webgpu::AttachInfo attach(const Json& r){vurigami::webgpu::AttachInfo a{mock::handle<WGPUAdapter>(2),mock::handle<WGPUDevice>(3),r.flag("allow_extrapolated_profile",false),r.flag("probe_matrix",false)};
 if(r.has("handles")){const auto& h=r.at("handles");if(!h.flag("adapter",true))a.adapter=nullptr;if(!h.flag("device",true))a.device=nullptr;}return a;
}
vurigami::webgpu::BufferView view(const Json& r,vurigami::webgpu::BufferView v){if(r.has("buffer"))v.buffer=mock::handle<WGPUBuffer>(r.at("buffer").u64());v.offset=r.integer("offset",v.offset);v.bytes=r.integer("bytes",v.bytes);return v;}
vurigami::webgpu::Bindings bindings(const Json& r,const vurigami::webgpu::PlanInfo& p){vurigami::webgpu::Bindings b{{mock::handle<WGPUBuffer>(11),256,p.a_bytes},{mock::handle<WGPUBuffer>(12),256,p.b_bytes},{mock::handle<WGPUBuffer>(13),256,p.c_bytes},{mock::handle<WGPUBuffer>(14),256,p.workspace_bytes}};if(r.has("a"))b.a=view(r.at("a"),b.a);if(r.has("b"))b.b=view(r.at("b"),b.b);if(r.has("c"))b.c=view(r.at("c"),b.c);if(r.has("workspace"))b.workspace=view(r.at("workspace"),b.workspace);return b;}
vurigami::webgpu::PrepareOptions options(const Json& r){return {r.integer("workspace_limit",32ULL*1024*1024),r.flag("warm_cache",false)};}
template<class ModelProblem,class ModelProfile,class ModelKernel,class ModelPlan>
bool make(const vurigami::webgpu::Gemm& g,const Json& r,ModelProfile h,ModelKernel c,ModelPlan& p){
 if(r.has("profile")){auto& v=r.at("profile");h.sm=unsigned(v.integer("compute_units",h.sm));h.shared_wg=v.integer("shared_workgroup",h.shared_wg);}
 if(r.has("kernel")){auto& k=r.at("kernel");c.tm=unsigned(k.integer("n",c.tm));c.tn=unsigned(k.integer("m",c.tn));c.tk=unsigned(k.integer("depth_u",c.tk));c.wm=unsigned(k.integer("wave_n",c.wm));c.wn=unsigned(k.integer("wave_m",c.wn));}
 return make_plan(ModelProblem{g.n,g.m,g.k,g.ldb,g.lda,g.ldc},h,c,unsigned(r.integer("groups",1)),p);
}
Json execute(const Json& r){auto op=r.at("op").string();
 if(op=="capabilities"){auto a=attach(r);auto c=vurigami::webgpu::query(a.adapter);return Json::Object{{"supported",c.supported},{"family",c.family},{"vendor_id",c.vendor_id},{"device_id",c.device_id},{"subgroup_size",c.subgroup_size}};}
 if(op=="catalog"){Json::Array out;for(auto o:{vurigami_layouts::Orientation::TN,vurigami_layouts::Orientation::NT})for(auto& k:vurigami_layouts::kernels(o))out.push_back(kernel(k));return out;}
 if(op=="empty"){
  auto method=r.at("method").string();if(method=="query")vurigami::webgpu::query(nullptr);else if(method=="attach")vurigami::webgpu::Context context(vurigami::webgpu::AttachInfo{});else if(method=="info")vurigami::webgpu::Plan{}.info();else if(method=="bind")vurigami::webgpu::Plan{}.bind({});else if(method=="record")vurigami::webgpu::Invocation{}.record(nullptr);else throw std::invalid_argument("unknown empty-object method");return Json::Object{};
 }
 auto g=problem(r.at("problem"));
 if(op=="enumerate"){
  Json::Array out;auto candidates=vurigami_layouts::enumerate(shape(g));for(auto& p:candidates){auto j=plan(p);j["score"]=vurigami_layouts::score(shape(g),p,r.flag("warm_cache",false));out.push_back(j);}return out;
 }
 if(op=="make_plan"){
  bool tn=g.orientation==vurigami::webgpu::Orientation::TN;auto catalog=vurigami_layouts::kernels(layout(g));auto found=std::find_if(catalog.begin(),catalog.end(),[&](auto& k){return k.id==r.at("kernel_id").string();});if(found==catalog.end())throw std::invalid_argument("unknown kernel");auto index=size_t(found-catalog.begin());Json result=Json::Object{{"legal",false}};
  if(tn){vurigami_sk::Plan p;bool ok=make<vurigami_sk::Problem>(g,r,vurigami_sk::profile(),vurigami_sk::kernels()[index],p);result["legal"]=ok;if(ok)result["plan"]=plan(vurigami_layouts::view_plan(p,layout(g)));}
  else {vurigami_nt::Plan p;bool ok=make<vurigami_nt::Problem>(g,r,vurigami_nt::profile(),vurigami_nt::kernels()[index],p);result["legal"]=ok;if(ok)result["plan"]=plan(vurigami_layouts::view_plan(p,layout(g)));}return result;
 }
 if(op=="rank"){
  auto run_rank=[&](auto p,auto h,auto first,auto prediction){using P=decltype(first);using R=decltype(prediction);std::array<P,128> plans;std::array<R,128> rankings;auto count=enumerate(p,h,plans.data(),plans.size());if(r.text("invalid_cost","")=="negative")h.cost[0]=-1;if(r.text("invalid_cost","")=="nan")h.cost[0]=std::numeric_limits<double>::quiet_NaN();if(r.flag("invalid_storage",false))rank(p,h,plans.data(),count,rankings.data(),0,false);else rank(p,h,plans.data(),count,rankings.data(),rankings.size(),r.flag("warm_cache",false));Json::Array out;for(size_t i=0;i<count;++i)out.push_back(Json::Object{{"plan",vurigami_layouts::view_plan(plans[rankings[i].plan],layout(g)).id},{"score",rankings[i].score}});return Json(out);};
  if(g.orientation==vurigami::webgpu::Orientation::TN)return run_rank(vurigami_sk::Problem{g.n,g.m,g.k,g.ldb,g.lda,g.ldc},vurigami_sk::profile(),vurigami_sk::Plan{},vurigami_sk::Prediction{});
  return run_rank(vurigami_nt::Problem{g.n,g.m,g.k,g.ldb,g.lda,g.ldc},vurigami_nt::profile(),vurigami_nt::Plan{},vurigami_nt::Prediction{});
 }
 auto context=std::make_unique<vurigami::webgpu::Context>(attach(r));
 if(op=="moved_context"){auto other=std::move(*context);context->prepare(g);return Json::Object{};}
 if(op=="parallel_prepare"){
#ifdef __EMSCRIPTEN__
  throw vurigami::webgpu::Error(vurigami::webgpu::Status::unsupported_operation,"single-thread WebAssembly build");
#else
  std::vector<std::thread> threads;std::vector<std::string> selected(8);std::vector<std::exception_ptr> failures(8);
  for(unsigned i=0;i<8;++i)threads.emplace_back([&,i]{try{for(unsigned j=0;j<8;++j)selected[i]=context->prepare(g,options(r)).info().kernel;}catch(...){failures[i]=std::current_exception();}});
  for(auto& t:threads)t.join();for(auto& f:failures)if(f)std::rethrow_exception(f);Json::Array out;for(auto& item:selected)out.emplace_back(item);return out;
#endif
 }

 auto prepared=context->prepare(g,options(r));
 if(op=="plan"){for(uint64_t i=1;i<r.integer("repeat",1);++i)prepared=context->prepare(g,options(r));return info(prepared.info());}
 if(op=="bind"||op=="record"){
  auto p=prepared.info();Json result=Json::Object{{"plan",info(p)}};std::vector<vurigami::webgpu::Invocation> invocations;
  if(r.has("bindings"))for(auto& b:r.at("bindings").array())invocations.push_back(prepared.bind(bindings(b,p)));
  else invocations.push_back(prepared.bind(bindings(Json::Object{},p)));
  if(r.flag("release_owners",false)){prepared=vurigami::webgpu::Plan{};context.reset();result["retained_live"]=mock::snapshot().at("live");}
  if(op=="record")for(auto& invocation:invocations)for(uint64_t i=0;i<r.integer("record_repeats",1);++i)invocation.record(r.flag("null_command",false)?nullptr:mock::handle<WGPUCommandEncoder>(4));
  result["invocations"]=invocations.size();return result;
 }
 throw std::invalid_argument("unknown operation");
}
const char* status(vurigami::webgpu::Status s){switch(s){case vurigami::webgpu::Status::unsupported_device:return "unsupported_device";case vurigami::webgpu::Status::unsupported_operation:return "unsupported_operation";case vurigami::webgpu::Status::invalid_argument:return "invalid_argument";case vurigami::webgpu::Status::webgpu_error:return "webgpu_error";}return "unknown";}
}
std::string exchange(const std::string& line){Json response=Json::Object{{"protocol",1},{"id",nullptr}};try{auto r=Json::parse(line);response["id"]=r.at("id");if(r.at("protocol").u64()!=1)throw std::invalid_argument("unsupported protocol");mock::reset(r.has("environment")?r.at("environment"):Json::Object{});try{response["result"]=execute(r);response["status"]="ok";}catch(const vurigami::webgpu::Error& e){response["status"]=status(e.status);}catch(const std::invalid_argument&){response["status"]="invalid_argument";}response["audit"]=mock::snapshot();}catch(const std::exception& e){response["status"]="adapter_error";response["message"]=e.what();}return response.dump();}
extern "C" const char* vurigami_request(const char* line){static std::string output;output=exchange(line);return output.c_str();}
int main(){std::string line;while(std::getline(std::cin,line))std::cout<<exchange(line)<<std::endl;return 0;}
