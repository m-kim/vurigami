#include <Tensile/analytical/AnalyticalGemm.hpp>
#include <cassert>
using namespace TensileLite::analytical;
int main(){
 Hardware hw(Hardware::Architecture::gfx942,8,65536,1,100,50,25,4*1024*1024,1.5,4,0.008);
 assert(compute_number_matrix_instructions(hw,64,64,32,16,16,16,false)==32);
 assert(compute_number_waves(hw,256,128,1,64,64,1,false)==1);
 assert(compute_number_waves(hw,257,128,1,64,64,1,false)==2);
 assert(compute_A_loads(32,64,false)==2048);
 assert(compute_B_loads(64,32,false)==2048);
 assert(hw.get_MI_latency(16,16,16,DataType::Half)==4);
}
