#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "ggml-vulkan.h"
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

static void expect(bool x,const char* message){if(!x)throw std::runtime_error(message);}
static void run(ggml_backend_t backend,int m,int n,int k,ggml_type bt){
    ggml_init_params parameters{16*1024*1024,nullptr,true};
    auto* context=ggml_init(parameters);expect(context,"ggml_init failed");
    auto* a=ggml_new_tensor_2d(context,GGML_TYPE_F16,k,m);
    auto* b=ggml_new_tensor_2d(context,bt,k,n);
    auto* result=ggml_mul_mat(context,a,b);
    // Exercise a consumer after Vurigami in the same graph/command stream.
    auto* output=ggml_scale(context,result,0.75f);
    auto* graph=ggml_new_graph(context);ggml_build_forward_expand(graph,output);
    auto buffer=ggml_backend_alloc_ctx_tensors(context,backend);expect(buffer,"ggml allocation failed");
    std::vector<ggml_fp16_t> ah(m*k),bh(n*k);std::vector<float> bf(n*k);
    for(int i=0;i<m*k;++i)ah[i]=ggml_fp32_to_fp16(float((i%29)-14)/19);
    for(int i=0;i<n*k;++i){bf[i]=float((i%23)-11)/17;bh[i]=ggml_fp32_to_fp16(bf[i]);}
    ggml_backend_tensor_set(a,ah.data(),0,ggml_nbytes(a));
    ggml_backend_tensor_set(b,bt==GGML_TYPE_F16?static_cast<void*>(bh.data()):static_cast<void*>(bf.data()),0,ggml_nbytes(b));
    std::vector<float> values(m*n),poison(m*n,NAN);
    // Repeated graphs verify retained plan/pipeline reuse and descriptor cleanup.
    for(int repetition=0;repetition<3;++repetition){
        ggml_backend_tensor_set(result,poison.data(),0,ggml_nbytes(result));
        ggml_backend_tensor_set(output,poison.data(),0,ggml_nbytes(output));
        expect(ggml_backend_graph_compute(backend,graph)==GGML_STATUS_SUCCESS,"graph compute failed");
        ggml_backend_tensor_get(output,values.data(),0,ggml_nbytes(output));
        for(int col=0;col<n;++col)for(int row=0;row<m;++row){
            double reference=0;for(int q=0;q<k;++q)reference+=double(ggml_fp16_to_fp32(ah[row*k+q]))*ggml_fp16_to_fp32(bh[col*k+q]);
            reference*=0.75;const auto value=values[col*m+row];
            expect(std::isfinite(value)&&std::abs(value-reference)<=0.004+0.003*std::abs(reference),"CPU reference mismatch");
        }
    }
    ggml_backend_buffer_free(buffer);ggml_free(context);
    std::cout<<"PASS ggml graph "<<m<<"x"<<n<<"x"<<k<<" B="<<ggml_type_name(bt)<<" repeats=3 matmul+scale\n";
}
int main(){try{
    auto backend=ggml_backend_vk_init(0);expect(backend,"Vulkan backend unavailable");
    run(backend,96,32,640,GGML_TYPE_F16);
    run(backend,32,32,8192,GGML_TYPE_F16);
    run(backend,96,32,640,GGML_TYPE_F32);
    run(backend,32,32,8192,GGML_TYPE_F32);
    // Unsupported tile dimensions and decode must still execute correctly.
    run(backend,17,11,64,GGML_TYPE_F32);
    run(backend,64,1,128,GGML_TYPE_F32);
    ggml_backend_free(backend);
    std::cout<<"PASS: real ggml Vulkan integration, dense/Stream-K/conversion/fallback/decode\n";
}catch(const std::exception& e){std::cerr<<"FAIL: "<<e.what()<<"\n";return 1;}}
