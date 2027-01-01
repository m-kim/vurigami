#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>
namespace portable_vurigami {
enum class ScalarType { f16, f32 };
enum class Model { portable, roofline_tail };
struct Problem {
 std::uint64_t m,n,k,batch=1,lda=0,ldb=0,ldc=0;
 ScalarType a=ScalarType::f16,b=ScalarType::f16,acc=ScalarType::f32,out=ScalarType::f32;
 bool row_major=true,trans_a=false,trans_b=true;
 double alpha=1,beta=0;
};
struct HardwareProfile {
 std::string_view identity;
 std::uint64_t execution_units=30,shared_bytes=49152,l2_bytes=3*1024*1024,warp_size=32,max_threads=1024;
 double global_bytes_ns=240,l2_bytes_ns=1200,shared_bytes_ns_per_unit=128;
 double logical_matrix_ns=4,iteration_ns=20,dispatch_ns=1500,scalar_staging_factor=3;
 bool fp16_fp32_16x16x16=true,warm_cache=false;
 // v1 remains reproducible. v2 uses globally fitted analytical cost features.
 unsigned model_version=1;
 double register_base=24;
 bool residency_proxy=false;
 std::uint64_t sm_shared_bytes=65536,sm_registers=65536,sm_threads=1024,max_resident_groups=16;
 std::array<double,10> cost{};
};
struct KernelCandidate {
 std::string_view id;
 std::uint64_t tm,tn,tk,wm,wn,pad;
 bool edge=false,register_prefetch=false;
 std::uint64_t shared_bytes()const;
};
struct Prediction {
 std::string_view id;
 double compute_ns,memory_ns,tail_ns,overhead_ns,total_ns;
};
std::uint64_t ceil_div(std::uint64_t n,std::uint64_t divisor);
std::uint64_t matrix_count(std::uint64_t m,std::uint64_t n,std::uint64_t k);
bool legal(const Problem&,const HardwareProfile&,const KernelCandidate&);
Prediction predict(const Problem&,const HardwareProfile&,const KernelCandidate&,Model=Model::portable);
inline constexpr std::array<std::string_view,10> v2_feature_names{{
 "dispatch","unique_memory","repeated_memory","matrix","vector_staging",
 "scalar_staging","loop_waves","loop_warps","shared_load","register_pressure"}};
// Resource counts are surrogates, never compiler-reported register occupancy.
std::array<double,10> features_v2(const Problem&,const HardwareProfile&,const KernelCandidate&);
// Caller-owned output storage avoids allocations in the ranking path.
std::size_t rank(const Problem&,const HardwareProfile&,const KernelCandidate*,std::size_t,
                 Prediction*,std::size_t,Model=Model::portable);
}
