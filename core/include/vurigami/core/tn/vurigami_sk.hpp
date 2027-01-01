#pragma once
#include <array>
#include <cstdint>
#include <string>
#include <vector>
namespace vurigami_sk {
struct Problem {unsigned m,n,k,lda,ldb,ldc;};
struct Kernel {std::string id;unsigned tm,tn,tk,wm,wn;unsigned threads()const{return wm*wn*32;}unsigned shared()const{return 2*(tm+tn)*(tk+8);}};
struct Plan {Kernel kernel;std::string id;unsigned tiles,iterations,groups,slots,split_tiles,partial_segments;std::uint64_t workspace;};
constexpr unsigned feature_count=12,max_plans=128;
using Features=std::array<double,feature_count>;
struct Profile {unsigned vendor=0x10de,device=0x1f15,sm=30;std::uint64_t shared_sm=65536,shared_wg=49152,l2=3145728;double global_bw=239.861263,l2_bw=616.084606;Features cost;};
struct Prediction {unsigned plan;double score;};
Profile profile();
std::vector<Kernel> kernels();
bool make_plan(const Problem&,const Profile&,const Kernel&,unsigned,Plan&);
std::size_t enumerate(const Problem&,const Profile&,Plan*,std::size_t);
Features features(const Problem&,const Profile&,const Plan&,bool);
std::size_t rank(const Problem&,const Profile&,const Plan*,std::size_t,Prediction*,std::size_t,bool);
}
