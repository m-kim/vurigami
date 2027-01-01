#pragma once
#include "portable.hpp"

namespace vurigami_layouts {
inline std::vector<Kernel> kernels(Orientation o,InputType type=InputType::FP16){
    std::vector<Kernel> out;
    if(!cooperative(o,type)){
        if(!name(o) || (type!=InputType::FP16 && type!=InputType::BF16))return out;
        for(unsigned m:{16u,32u,64u})for(unsigned n:{16u,32u,64u}){
            auto k=view(vurigami_sk::Kernel{"portable",n,m,16,1,1},o);
            if(type==InputType::BF16)k.id="bf16_"+k.id;
            portable_geometry(k);
            out.push_back(std::move(k));
        }
        return out;
    }
    if(o==Orientation::TN)for(const auto& k:vurigami_sk::kernels())out.push_back(view(k,o));
    else for(const auto& k:vurigami_nt::kernels())out.push_back(view(k,o));
    return out;
}
inline std::vector<Plan> enumerate(const Problem& p){
    std::vector<Plan> out;
    if(!cooperative(p.orientation,p.input_type)){
        out=portable_plans(p);
        for(auto& plan:out)portable_geometry(plan.kernel);
        return out;
    }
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
    if(plan.kernel.backend_id=="portable")return portable_score(plan,warm);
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
