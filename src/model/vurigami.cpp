/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (C) 2025 Advanced Micro Devices, Inc. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 *
 *******************************************************************************/

// Portable adaptation of safe_ceil_div, matrix-count, A/B byte accounting,
// compute_number_waves and max(compute,memory)+iteration-overhead structure.
// AMD issue, LDS, occupancy, MALL/XCD and fixed-cycle assumptions are replaced
// by the explicit profile below.
#include "portable_vurigami/selector.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
namespace portable_vurigami {
static std::uint64_t product(std::uint64_t a,std::uint64_t b) {
 if(b && a>std::numeric_limits<std::uint64_t>::max()/b)throw std::overflow_error("dimension product");
 return a*b;
}
std::uint64_t ceil_div(std::uint64_t n,std::uint64_t divisor) {
 if(!divisor)throw std::invalid_argument("zero divisor");
 return n/divisor+(n%divisor!=0);
}
std::uint64_t matrix_count(std::uint64_t m,std::uint64_t n,std::uint64_t k) {
 return product(product(ceil_div(m,16),ceil_div(n,16)),ceil_div(k,16));
}
std::uint64_t KernelCandidate::shared_bytes()const {
 if(tk>std::numeric_limits<std::uint64_t>::max()-pad || tm>std::numeric_limits<std::uint64_t>::max()-tn)throw std::overflow_error("shared size");
 auto base=product(product(2,tm+tn),tk+pad);
 auto output=edge?product(product(4,tm),tn):0;
 if(base>std::numeric_limits<std::uint64_t>::max()-output)throw std::overflow_error("shared size");
 return base+output;
}
bool legal(const Problem& p,const HardwareProfile& h,const KernelCandidate& c) {
 try {
  if(!p.m||!p.n||!p.k||p.batch!=1||!p.row_major||p.trans_a||!p.trans_b||p.alpha!=1||p.beta!=0)return false;
  if(p.a!=ScalarType::f16||p.b!=ScalarType::f16||p.acc!=ScalarType::f32||p.out!=ScalarType::f32)return false;
  if(!h.execution_units||!h.warp_size||!h.fp16_fp32_16x16x16||!(h.global_bytes_ns>0)||!(h.l2_bytes_ns>0)||!(h.shared_bytes_ns_per_unit>0))return false;
  if(!std::isfinite(h.global_bytes_ns)||!std::isfinite(h.l2_bytes_ns)||!std::isfinite(h.shared_bytes_ns_per_unit))return false;
  if(!std::isfinite(h.logical_matrix_ns)||h.logical_matrix_ns<=0||!std::isfinite(h.iteration_ns)||h.iteration_ns<0||!std::isfinite(h.dispatch_ns)||h.dispatch_ns<0||!std::isfinite(h.scalar_staging_factor)||h.scalar_staging_factor<1)return false;
  if(h.model_version!=1&&h.model_version!=2)return false;
  if(h.model_version==2){
   if(!std::isfinite(h.register_base)||h.register_base<0||!h.sm_shared_bytes||!h.sm_registers||!h.sm_threads||!h.max_resident_groups)return false;
   for(double x:h.cost)if(!std::isfinite(x)||x<0)return false;
   if(h.cost[6]+h.cost[7]<=0)return false;
  }
  if(!c.tm||!c.tn||!c.tk||!c.wm||!c.wn||c.tm%16||c.tn%16||c.tk%16||c.pad%8)return false;
  if(c.tm%product(c.wm,16)||c.tn%product(c.wn,16)||product(product(c.wm,c.wn),h.warp_size)>h.max_threads)return false;
  if(c.shared_bytes()>h.shared_bytes||p.lda<p.k||p.ldb<p.k||p.ldc<p.n)return false;
  if(product(p.m,p.lda)>UINT32_MAX||product(p.n,p.ldb)>UINT32_MAX||product(p.m,p.ldc)>UINT32_MAX)return false;
  if(!c.edge&&(p.m%c.tm||p.n%c.tn||p.k%c.tk))return false;
  if(c.register_prefetch&&(c.edge||p.lda%8||p.ldb%8||product(c.tm,c.tk/8)%product(c.wm*c.wn,h.warp_size)||product(c.tn,c.tk/8)%product(c.wm*c.wn,h.warp_size)))return false;
  return true;
 }catch(const std::overflow_error&){return false;}
}
std::array<double,10> features_v2(const Problem& p,const HardwareProfile& h,const KernelCandidate& c){
 if(!legal(p,h,c))throw std::invalid_argument("illegal v2 feature input");
 const auto tiles=product(ceil_div(p.m,c.tm),ceil_div(p.n,c.tn));
 const double work=std::max(1.,double(tiles)/h.execution_units);
 const double threads=double(c.wm*c.wn*h.warp_size),warps=double(c.wm*c.wn);
 const double kk=double(ceil_div(p.k,c.tk))*c.tk;
 const double regs=h.register_base+double(c.tm)*c.tn/threads+
                   (c.register_prefetch?double(c.tm+c.tn)*c.tk/(2.*threads):0.);
 // Optional occupancy bound was tested on calibration; the frozen v2 fit
 // disables it because unmeasured compiler allocation made ranking worse.
 std::uint64_t resident=1;
 if(h.residency_proxy){
  const auto register_allocation=std::uint64_t(std::ceil(regs/8.)*8.*threads);
  resident=std::max(std::uint64_t(1),std::min({h.max_resident_groups,h.sm_shared_bytes/c.shared_bytes(),h.sm_threads/std::uint64_t(threads),h.sm_registers/register_allocation}));
 }
 const double waves=double(ceil_div(tiles,product(h.execution_units,resident)));
 const double unique=2.*(double(p.m)*p.k+double(p.n)*p.k)+4.*double(p.m)*p.n;
 const double traffic=double(tiles)*(2.*(c.tm+c.tn)*kk+4.*c.tm*c.tn);
 const double memory=unique/(h.warm_cache&&unique<=h.l2_bytes?h.l2_bytes_ns:h.global_bytes_ns);
 const double repeated=std::max(0.,traffic-unique)/h.l2_bytes_ns;
 const double compute=work*matrix_count(c.tm,c.tn,std::uint64_t(kk));
 const double staging=work*double(c.tm+c.tn)*kk/threads;
 const double loops=waves*ceil_div(p.k,c.tk);
 return {{1.,memory,repeated,compute,c.register_prefetch?staging/8.:0.,
          c.register_prefetch?0.:staging,loops,loops*(warps-1.),
          work*2.*(c.wn*c.tm+c.wm*c.tn)*kk/threads,compute*regs/128.}};
}
Prediction predict(const Problem& p,const HardwareProfile& h,const KernelCandidate& c,Model model) {
 if(!legal(p,h,c))throw std::invalid_argument("illegal problem or candidate");
 if(h.model_version==2&&model==Model::portable){
  const auto f=features_v2(p,h,c);
  const double compute=f[3]*h.cost[3]+f[9]*h.cost[9];
  const double memory=f[1]*h.cost[1]+f[2]*h.cost[2];
  const double overhead=f[0]*h.cost[0]+f[4]*h.cost[4]+f[5]*h.cost[5]+
                        f[6]*h.cost[6]+f[7]*h.cost[7]+f[8]*h.cost[8];
  return {c.id,compute,memory,0.,overhead,compute+memory+overhead};
 }
 const double gm=double(ceil_div(p.m,c.tm)),gn=double(ceil_div(p.n,c.tn));
 const double tiles=gm*gn,waves=double(ceil_div(std::uint64_t(tiles),h.execution_units));
 const double tail=waves*h.execution_units/tiles;
 const double kk=double(ceil_div(p.k,c.tk))*c.tk;
 const double logical=double(matrix_count(c.tm,c.tn,std::uint64_t(kk)))*tiles;
 const double compute=logical*h.logical_matrix_ns/h.execution_units;
 const double traffic=tiles*(2.*(c.tm+c.tn)*kk+4.*c.tm*c.tn);
 const double unique=2.*(double(p.m)*p.k+double(p.n)*p.k)+4.*double(p.m)*p.n;
 const double first=std::min(unique,traffic);
 const double cache_bytes=std::max(0.,traffic-first);
 const bool cache_resident=h.warm_cache && unique<=h.l2_bytes;
 const double memory=first/(cache_resident?h.l2_bytes_ns:h.global_bytes_ns)+cache_bytes/h.l2_bytes_ns;
 const double shared_traffic=tiles*2.*(c.wn*c.tm+c.wm*c.tn)*kk;
 const double shared=shared_traffic/(h.execution_units*h.shared_bytes_ns_per_unit);
 const double staging=c.register_prefetch?1.:h.scalar_staging_factor;
 const double base=std::max({compute,memory,shared*staging});
 const double quantized=std::max(compute*tail,std::max(memory,shared*tail*staging));
 const double overhead=h.dispatch_ns+(model==Model::portable?waves*ceil_div(p.k,c.tk)*h.iteration_ns:0.);
 const double total=(model==Model::portable?quantized:std::max(compute*tail,memory))+overhead;
 return {c.id,compute,memory,std::max(0.,quantized-base),overhead,total};
}
std::size_t rank(const Problem& p,const HardwareProfile& h,const KernelCandidate* candidates,std::size_t count,Prediction* output,std::size_t capacity,Model model) {
 if(capacity<count)throw std::invalid_argument("prediction capacity");
 if(count&&(!candidates||!output))throw std::invalid_argument("null ranking storage");
 std::size_t written=0;
 for(std::size_t i=0;i<count;++i)if(legal(p,h,candidates[i]))output[written++]=predict(p,h,candidates[i],model);
 if(!written)return 0;
 std::sort(output,output+written,[](const auto& a,const auto& b){return a.total_ns<b.total_ns||(a.total_ns==b.total_ns&&a.id<b.id);});
 return written;
}
}
