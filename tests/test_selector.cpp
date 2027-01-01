#include "portable_vurigami/selector.hpp"
#include <cassert>
#include <limits>
#include <stdexcept>
#include <vector>
using namespace portable_vurigami;
int main(){
 assert(ceil_div(std::numeric_limits<uint64_t>::max(),16)==1152921504606846976ULL);
 assert(ceil_div(17,16)==2);assert(ceil_div(0,16)==0);assert(matrix_count(64,64,32)==32);
 bool threw=false;try{ceil_div(1,0);}catch(const std::invalid_argument&){threw=true;}assert(threw);
 HardwareProfile h;Problem p{32,64,64,1,64,64,64};
 KernelCandidate good{"z",32,64,32,1,2,8,false,true},tie=good;tie.id="a";
 KernelCandidate bad=good;bad.tk=0;
 KernelCandidate too_big=good;too_big.tm=1ULL<<63;
 KernelCandidate list[]{good,bad,tie,too_big};Prediction out[4];
 assert(legal(p,h,good));assert(!legal(p,h,bad));assert(!legal(p,h,too_big));
 auto n=rank(p,h,list,4,out,4);assert(n==2);assert(out[0].id=="a"&&out[1].id=="z");
 auto before=p; p.k=65;assert(!legal(p,h,good));p=before;p.acc=ScalarType::f16;assert(!legal(p,h,good));p=before;p.lda=63;assert(!legal(p,h,good));p=before;p.m=UINT64_MAX;assert(!legal(p,h,good));
 p=before;auto ragged=good;ragged.edge=true;ragged.register_prefetch=false;p.m=17;p.n=19;p.k=23;p.lda=32;p.ldb=32;p.ldc=32;assert(legal(p,h,ragged));assert(!legal(p,h,good));
 h.global_bytes_ns=std::numeric_limits<double>::infinity();assert(!legal(p,h,ragged));h.global_bytes_ns=240;
 h.logical_matrix_ns=std::numeric_limits<double>::quiet_NaN();assert(!legal(p,h,ragged));
 // v2 must distinguish K-loop counts and use costs, independent of ID spelling.
 h=HardwareProfile{};h.model_version=2;h.cost[0]=1000;h.cost[6]=20;h.cost[7]=40;
 p=Problem{512,576,1536,1,1536,1536,576};
 KernelCandidate k32{"a",64,64,32,2,2,8,false,true},k64=k32;k64.tk=64;k64.id="z";
 auto a=features_v2(p,h,k32),b=features_v2(p,h,k64);
 assert(a[6]==2*b[6]);assert(a[7]==2*b[7]);
 assert(predict(p,h,k64).total_ns<predict(p,h,k32).total_ns);
 KernelCandidate choices[]{k32,k64};rank(p,h,choices,2,out,4);assert(out[0].id=="z");
 h.cost[6]=0;h.cost[7]=0;assert(!legal(p,h,k32));
 h.cost[6]=-1;assert(!legal(p,h,k32));h.cost[6]=20;
 h.cost[9]=std::numeric_limits<double>::quiet_NaN();assert(!legal(p,h,k32));
}
