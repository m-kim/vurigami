#include "json.hpp"
#include <origami/core/layouts.hpp>
#include <algorithm>
#include <iostream>
#include <limits>
using test::Json;
namespace {
Json kernel(const origami_layouts::Kernel& k){return Json::Object{{"id",k.id},{"m",k.tm},{"n",k.tn},{"depth_u",k.depth_u},{"wave_m",k.wm},{"wave_n",k.wn},{"threads",k.threads},{"shared_bytes",k.shared}};}
Json plan(const origami_layouts::Plan& p){return Json::Object{{"id",p.id},{"kernel",kernel(p.kernel)},{"tiles",p.tiles},{"iterations",p.iterations},{"groups",p.groups},{"slots",p.slots},{"split_tiles",p.split_tiles},{"partial_segments",p.partial_segments},{"workspace_bytes",p.workspace}};}
template<class ModelProblem,class ModelProfile,class ModelKernel,class ModelPlan>
bool make(const origami_layouts::Problem& g,const Json& r,ModelProfile h,ModelKernel c,ModelPlan& p){
 if(r.has("profile")){auto& v=r.at("profile");h.sm=unsigned(v.integer("compute_units",h.sm));h.shared_wg=v.integer("shared_workgroup",h.shared_wg);}
 if(r.has("kernel")){auto& k=r.at("kernel");c.tm=unsigned(k.integer("n",c.tm));c.tn=unsigned(k.integer("m",c.tn));c.tk=unsigned(k.integer("depth_u",c.tk));c.wm=unsigned(k.integer("wave_n",c.wm));c.wn=unsigned(k.integer("wave_m",c.wn));}
 return make_plan(ModelProblem{g.n,g.m,g.k,g.ldb,g.lda,g.ldc},h,c,unsigned(r.integer("groups",1)),p);
}
Json execute(const Json& r){
 const auto op=r.at("op").string();
 if(op=="catalog"){Json::Array out;for(auto o:{origami_layouts::Orientation::TN,origami_layouts::Orientation::NT})for(auto& k:origami_layouts::kernels(o))out.push_back(kernel(k));return out;}
 const auto& p=r.at("problem");const bool tn=p.text("orientation","TN")=="TN";
 origami_layouts::Problem g{p.at("m").u32(),p.at("n").u32(),p.at("k").u32(),0,0,0,tn?origami_layouts::Orientation::TN:origami_layouts::Orientation::NT};
 g.lda=p.has("lda")?p.at("lda").u32():(tn?g.k:g.m);g.ldb=p.has("ldb")?p.at("ldb").u32():(tn?g.k:g.n);g.ldc=p.has("ldc")?p.at("ldc").u32():g.m;
 if(op=="enumerate"){
  Json::Array out;auto candidates=origami_layouts::enumerate(g);for(auto& p:candidates){auto j=plan(p);j["score"]=origami_layouts::score(g,p,r.flag("warm_cache",false));out.push_back(j);}return out;
 }
 if(op=="make_plan"){
  bool tn=g.orientation==origami_layouts::Orientation::TN;auto catalog=origami_layouts::kernels(g.orientation);auto found=std::find_if(catalog.begin(),catalog.end(),[&](auto& k){return k.id==r.at("kernel_id").string();});if(found==catalog.end())throw std::invalid_argument("unknown kernel");auto index=size_t(found-catalog.begin());Json result=Json::Object{{"legal",false}};
  if(tn){origami_sk::Plan p;bool ok=make<origami_sk::Problem>(g,r,origami_sk::profile(),origami_sk::kernels()[index],p);result["legal"]=ok;if(ok)result["plan"]=plan(origami_layouts::view_plan(p,g.orientation));}
  else {origami_nt::Plan p;bool ok=make<origami_nt::Problem>(g,r,origami_nt::profile(),origami_nt::kernels()[index],p);result["legal"]=ok;if(ok)result["plan"]=plan(origami_layouts::view_plan(p,g.orientation));}return result;
 }
 if(op=="rank"){
  auto run_rank=[&](auto p,auto h,auto first,auto prediction){using P=decltype(first);using R=decltype(prediction);std::array<P,128> plans;std::array<R,128> rankings;auto count=enumerate(p,h,plans.data(),plans.size());if(r.text("invalid_cost","")=="negative")h.cost[0]=-1;if(r.text("invalid_cost","")=="nan")h.cost[0]=std::numeric_limits<double>::quiet_NaN();if(r.flag("invalid_storage",false))rank(p,h,plans.data(),count,rankings.data(),0,false);else rank(p,h,plans.data(),count,rankings.data(),rankings.size(),r.flag("warm_cache",false));Json::Array out;for(size_t i=0;i<count;++i)out.push_back(Json::Object{{"plan",origami_layouts::view_plan(plans[rankings[i].plan],g.orientation).id},{"score",rankings[i].score}});return Json(out);};
  if(g.orientation==origami_layouts::Orientation::TN)return run_rank(origami_sk::Problem{g.n,g.m,g.k,g.ldb,g.lda,g.ldc},origami_sk::profile(),origami_sk::Plan{},origami_sk::Prediction{});
  return run_rank(origami_nt::Problem{g.n,g.m,g.k,g.ldb,g.lda,g.ldc},origami_nt::profile(),origami_nt::Plan{},origami_nt::Prediction{});
 }
 throw std::invalid_argument("unsupported core operation");
}
}
int main(){std::string line;while(std::getline(std::cin,line)){
 Json response=Json::Object{{"protocol",1},{"id",nullptr},{"audit",Json::Object{{"live",0},{"created",Json::Object{}},{"destroyed",Json::Object{}},{"calls",Json::Object{}},{"events",Json::Array{}}}}};
 try{auto request=Json::parse(line);response["id"]=request.at("id");if(request.at("protocol").u64()!=1)throw std::runtime_error("unsupported protocol");
 try{response["result"]=execute(request);response["status"]="ok";}catch(const std::invalid_argument&){response["status"]="invalid_argument";}}
 catch(const std::exception& error){response["status"]="adapter_error";response["message"]=error.what();}
 std::cout<<response.dump()<<std::endl;
}return 0;}
