#include <vurigami/core/tn/vurigami_sk.hpp>
#include <algorithm>
#include <cmath>
#include <stdexcept>
namespace vurigami_sk {
static std::uint64_t cd(std::uint64_t a,std::uint64_t b){return a/b+(a%b!=0);}
Profile profile(){Profile h{};h.cost={{
#include "profile.inc"
}};return h;}
std::vector<Kernel> kernels(){std::vector<Kernel> out;
 // Preserve the original eight configurations byte-for-byte in their IDs.
 for(auto t:std::array<std::array<unsigned,4>,4>{{{{16,32,1,1}},{{32,16,1,1}},{{32,64,1,2}},{{64,64,2,2}}}})
 for(unsigned k:{64,128})out.push_back({"sk_m"+std::to_string(t[0])+"n"+std::to_string(t[1])+"k"+std::to_string(k),t[0],t[1],k,t[2],t[3]});
 // Larger macrotiles: retain the same Stream-K shader and global profile.
 // Warp layout is explicit in new IDs because it affects register pressure.
 for(auto t:std::array<std::array<unsigned,4>,9>{{
  {{64,128,2,2}},{{128,64,2,2}},{{128,128,2,2}},{{128,128,2,4}},
  {{64,256,2,4}},{{256,64,4,2}},{{128,256,2,4}},{{256,128,4,2}},{{256,256,4,4}}
 }})for(unsigned k:{32,64}){
  Kernel c{"sk_m"+std::to_string(t[0])+"n"+std::to_string(t[1])+"k"+std::to_string(k)+"_w"+std::to_string(t[2])+"x"+std::to_string(t[3]),t[0],t[1],k,t[2],t[3]};
  if(c.shared()<=49152)out.push_back(std::move(c));
 }
 return out;
}
bool make_plan(const Problem& p,const Profile& h,const Kernel& c,unsigned g,Plan& out){
 if(!c.tm||!c.tn||!c.tk||!c.wm||!c.wn||c.tm>256||c.tn>256||c.tk>128||c.wm>8||c.wn>8||c.tm%(16*c.wm)||c.tn%(16*c.wn)||c.tk%16||c.threads()>1024||(c.tm*(c.tk/8))%c.threads()||(c.tn*(c.tk/8))%c.threads())return false;
 if(!p.m||!p.n||!p.k||p.m%c.tm||p.n%c.tn||p.k%c.tk||p.lda<p.k||p.ldb<p.k||p.ldc<p.n||p.lda%8||p.ldb%8||c.shared()>h.shared_wg||!h.sm)return false;
 const std::uint64_t T=std::uint64_t(p.m/c.tm)*(p.n/c.tn),L=p.k/c.tk,W=T*L;
 if(!g||g>W||g>65535||W>UINT32_MAX||std::uint64_t(p.m)*p.ldc>UINT32_MAX||std::uint64_t(p.m)*p.lda>UINT32_MAX||std::uint64_t(p.n)*p.ldb>UINT32_MAX)return false;
 unsigned splits=0,tiles=0,last=UINT32_MAX,slots=1;
 if(g!=T){
  if(W*g>UINT32_MAX)return false;
  for(unsigned i=1;i<g;++i){const auto pos=W*i/g;if(pos%L){++splits;const auto tile=pos/L;if(tile!=last){++tiles;last=unsigned(tile);}}}
  slots=unsigned(cd(L,W/g)+1);
 }
 const auto workspace=splits?T*slots*c.tm*c.tn*4:0;
 if(workspace>32ULL*1024*1024)return false;
 out={c,c.id+"_g"+std::to_string(g),unsigned(T),unsigned(L),g,slots,tiles,splits+tiles,workspace};return true;
}
std::size_t enumerate(const Problem& p,const Profile& h,Plan* out,std::size_t capacity){
 if(!out||capacity<max_plans)throw std::invalid_argument("caller plan storage");std::size_t size=0;
 for(auto& c:kernels()){
  if(p.m%c.tm||p.n%c.tn||p.k%c.tk)continue;
  auto t=std::uint64_t(p.m/c.tm)*(p.n/c.tn),w=t*(p.k/c.tk);
  if(t>65535)continue;
  std::array<unsigned,4> grids{{unsigned(t),unsigned(std::min(w,std::uint64_t(h.sm))),unsigned(std::min(w,std::uint64_t(2)*h.sm)),unsigned(std::min(w,std::uint64_t(4)*h.sm))}};
  for(unsigned j=0;j<4;++j){bool duplicate=false;for(unsigned k=0;k<j;++k)duplicate|=grids[k]==grids[j];if(duplicate)continue;Plan plan{};if(make_plan(p,h,c,grids[j],plan))out[size++]=std::move(plan);}
 }return size;
}
Features features(const Problem& p,const Profile& h,const Plan& pl,bool warm){
 const auto& c=pl.kernel;const double warps=c.wm*c.wn,threads=c.threads();
 const double residency=std::max(1.,std::min({16.,32./warps,std::floor(double(h.shared_sm)/c.shared())}));
 const double wavework=std::ceil(pl.groups/(h.sm*residency))*std::ceil(double(pl.tiles)*pl.iterations/pl.groups);
 const double matrix=wavework*(c.tm/16)*(c.tn/16)*(c.tk/16);
 const double unique=2.*(double(p.m)*p.k+double(p.n)*p.k)+4.*p.m*p.n;
 const double traffic=double(pl.tiles)*2.*(c.tm+c.tn)*p.k;
 const double staging=wavework*(c.tm+c.tn)*c.tk/threads;
 const double partial_bytes=8.*pl.partial_segments*c.tm*c.tn;
 const double regs=24.+double(c.tm)*c.tn/threads+(c.tm+c.tn)*c.tk/(2*threads);
 return {{1.,pl.split_tiles?1.:0.,unique/(warm&&unique<=h.l2?h.l2_bw:h.global_bw),std::max(0.,traffic-unique)/h.l2_bw,
 matrix,staging,wavework,wavework*(warps-1),matrix*regs/128.,partial_bytes/h.global_bw,
 pl.split_tiles?double(p.m)*p.n/256.:0.,double(pl.partial_segments)/h.sm}};
}
std::size_t rank(const Problem& p,const Profile& h,const Plan* plans,std::size_t count,Prediction* out,std::size_t cap,bool warm){
 if(!plans||!out||count>max_plans||cap<count)throw std::invalid_argument("caller ranking storage");
 for(double v:h.cost)if(!std::isfinite(v)||v<0)throw std::invalid_argument("invalid profile");
 for(unsigned i=0;i<count;++i){auto f=features(p,h,plans[i],warm);double score=0;for(unsigned j=0;j<feature_count;++j)score+=f[j]*h.cost[j];out[i]={i,score};}
 std::sort(out,out+count,[&](auto a,auto b){return a.score<b.score||(a.score==b.score&&plans[a.plan].id<plans[b.plan].id);});return count;
}
}
