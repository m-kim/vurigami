#pragma once
#include "tn/vurigami_sk.hpp"
#include "nt/vurigami_nt.hpp"
#include <variant>

// Public shapes and tile axes use Vurigami/BLAS column-major conventions.
// Existing row-major backends compute the transposed output with A/B reversed.
namespace vurigami_layouts {
enum class Orientation {TN,NT};
struct Problem {unsigned m,n,k,lda,ldb,ldc;Orientation orientation;};
struct Kernel {std::string id,backend_id;unsigned tm,tn,depth_u,wm,wn,threads,shared;};
struct Plan {
    Kernel kernel;
    std::string id,backend_id;
    unsigned tiles,iterations,groups,slots,split_tiles,partial_segments;
    std::uint64_t workspace;
    std::variant<vurigami_sk::Plan,vurigami_nt::Plan> backend;
};
inline const char* name(Orientation o){return o==Orientation::TN?"TN":"NT";}
inline Kernel view(const vurigami_sk::Kernel& k,Orientation o){
    return {std::string(name(o))+"_m"+std::to_string(k.tn)+"n"+std::to_string(k.tm)+"k"+std::to_string(k.tk)+"_w"+std::to_string(k.wn)+"x"+std::to_string(k.wm),k.id,k.tn,k.tm,k.tk,k.wn,k.wm,k.threads(),k.shared()};
}
inline Kernel view(const vurigami_nt::Kernel& k,Orientation o){
    return {std::string(name(o))+"_m"+std::to_string(k.tn)+"n"+std::to_string(k.tm)+"k"+std::to_string(k.tk)+"_w"+std::to_string(k.wn)+"x"+std::to_string(k.wm),k.id,k.tn,k.tm,k.tk,k.wn,k.wm,k.threads(),k.shared()};
}
template<class P> inline Plan view_plan(const P& p,Orientation o){
    auto k=view(p.kernel,o);
    return {k,k.id+"_g"+std::to_string(p.groups),p.id,p.tiles,p.iterations,p.groups,p.slots,p.split_tiles,p.partial_segments,p.workspace,p};
}
inline std::vector<Kernel> kernels(Orientation o){
    std::vector<Kernel> out;
    if(o==Orientation::TN)for(const auto& k:vurigami_sk::kernels())out.push_back(view(k,o));
    else for(const auto& k:vurigami_nt::kernels())out.push_back(view(k,o));
    return out;
}
inline std::vector<Plan> enumerate(const Problem& p){
    std::vector<Plan> out;
    if(p.orientation==Orientation::TN){
        vurigami_sk::Problem b{p.n,p.m,p.k,p.ldb,p.lda,p.ldc};
        std::array<vurigami_sk::Plan,vurigami_sk::max_plans> plans{};
        const auto count=vurigami_sk::enumerate(b,vurigami_sk::profile(),plans.data(),plans.size());
        for(unsigned i=0;i<count;++i)out.push_back(view_plan(plans[i],p.orientation));
    }else{
        vurigami_nt::Problem b{p.n,p.m,p.k,p.ldb,p.lda,p.ldc};
        std::array<vurigami_nt::Plan,vurigami_nt::max_plans> plans{};
        const auto count=vurigami_nt::enumerate(b,vurigami_nt::profile(),plans.data(),plans.size());
        for(unsigned i=0;i<count;++i)out.push_back(view_plan(plans[i],p.orientation));
    }
    return out;
}
inline double score(const Problem& p,const Plan& plan,bool warm){
    if(p.orientation==Orientation::TN){
        const auto& b=std::get<vurigami_sk::Plan>(plan.backend);auto h=vurigami_sk::profile();
        auto f=vurigami_sk::features({p.n,p.m,p.k,p.ldb,p.lda,p.ldc},h,b,warm);
        double result=0;for(unsigned i=0;i<f.size();++i)result+=f[i]*h.cost[i];return result;
    }
    const auto& b=std::get<vurigami_nt::Plan>(plan.backend);auto h=vurigami_nt::profile();
    auto f=vurigami_nt::features({p.n,p.m,p.k,p.ldb,p.lda,p.ldc},h,b,warm);
    double result=0;for(unsigned i=0;i<f.size();++i)result+=f[i]*h.cost[i];return result;
}
}
