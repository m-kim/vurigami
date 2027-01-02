#pragma once
#include "gemm.hpp"
#include "tn/vurigami_sk.hpp"
#include "nt/vurigami_nt.hpp"
#include <variant>

// Public shapes and tile axes use Vurigami/BLAS column-major conventions.
// Existing row-major backends compute the transposed output with A/B reversed.
namespace vurigami_layouts {

struct Kernel {
    std::string id,backend_id;
    unsigned tm,tn,depth_u,wm,wn,threads,shared;
    bool guarded() const { return backend_id=="edge"; }
    bool portable() const { return guarded() || backend_id=="portable"; }
};
struct Plan {
    Kernel kernel;
    std::string id,backend_id;
    unsigned tiles,iterations,groups,slots,split_tiles,partial_segments;
    std::uint64_t workspace;
    // Guarded whole tiles do not have a Stream-K partition.
    std::variant<vurigami_sk::Plan,vurigami_nt::Plan,std::monostate> backend;
};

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
}
