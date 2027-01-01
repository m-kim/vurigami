#pragma once
#include <cstdint>
#include <stdexcept>
#include <string>

namespace vurigami::webgpu::detail {
// Emit fixed vector staging, prefetch and matrix operations for each catalogue
// entry. WGSL has no portable loop-unroll directive; named accumulators avoid
// dynamically indexing an array of cooperative-matrix values.
inline std::string specialize_gemm(std::string source,uint32_t tm,uint32_t tn,
                                       uint32_t depth,uint32_t wm,uint32_t wn,bool transpose,uint32_t fragment){
    if((fragment!=8 && fragment!=16) || tm%(wm*fragment) || tn%(wn*fragment) || depth%fragment)
        throw std::logic_error("Invalid subgroup matrix geometry");
    const uint32_t rm=tm/(wm*fragment),rn=tn/(wn*fragment);
    const std::string dims=fragment==8?"8,8":"16,16";
    auto number=[](uint32_t n){return std::to_string(n)+"u";};
    auto acc=[](uint32_t i,uint32_t j){return "acc_"+std::to_string(i)+"_"+std::to_string(j);};
    auto replace=[&](const std::string& token,const std::string& value){
        const auto at=source.find(token);
        if(at==std::string::npos)throw std::logic_error("missing WGSL fragment token: "+token);
        source.replace(at,token.size(),value);
    };
    std::string init,compute,output,scratch,first,stage,next;
    const uint32_t threads=wm*wn*32;
    for(unsigned operand=0;operand<2;operand++){
        const auto dim=operand?tn:tm;
        const std::string matrix=operand?"b":"a",base=operand?"bn":"bm",ld=operand?"p.ldb":"p.lda";
        for(uint32_t i=0;i<dim*(depth/8)/threads;i++){
            const auto x="(local+"+number(i*threads)+")";
            const auto contiguous=transpose?dim/8:depth/8;
            const auto outer="("+x+"/"+number(contiguous)+")",inner="("+x+"%"+number(contiguous)+")";
            auto load=[&](const std::string& bk){
                return matrix+"[("+(transpose?"("+bk+"+"+outer+")*"+ld+"+"+base+"+"+inner+"*8u":"("+base+"+"+outer+")*"+ld+"+"+bk+"+"+inner+"*8u")+")/8u]";
            };
            const auto name="t"+matrix+"_"+std::to_string(i);
            first+="var "+name+"="+load("kb*TK")+";\n";
            next+=name+"="+load("bk+TK")+";\n";
            stage+="s"+matrix+"["+outer+"*"+number((transpose?dim:depth)/8+1)+"+"+inner+"]="+name+";\n";
        }
    }
    for(uint32_t i=0;i<rm;i++)for(uint32_t j=0;j<rn;j++){
        init+="var "+acc(i,j)+"=subgroup_matrix_result<f32,"+dims+">(0.0);\n";
        const auto row="(wr*"+number(rm*fragment)+"+"+number(i*fragment)+")";
        const auto col="(wc*"+number(rn*fragment)+"+"+number(j*fragment)+")";
        output+="subgroupMatrixStore<row_major>(&c,(bm+"+row+")*p.ldc+bn+"+col+","+acc(i,j)+",p.ldc);\n";
        scratch+="subgroupMatrixStore<row_major>(&scratch,(tile*p.slots+slot)*TM*TN+"+row+"*TN+"+col+","+acc(i,j)+",TN);\n";
    }
    for(uint32_t kk=0;kk<depth;kk+=fragment){
        compute+="{\n";
        for(uint32_t i=0;i<rm;i++){
            const auto row="(wr*"+number(rm*fragment)+"+"+number(i*fragment)+")";
            const auto offset=transpose?number(kk)+"*(TM+8u)+"+row:row+"*(TK+8u)+"+number(kk);
            compute+="let aa_"+std::to_string(i)+"=subgroupMatrixLoad<subgroup_matrix_left<f16,"+dims+">,"+(transpose?"col_major":"row_major")+">(&sa,("+offset+")/8u,"+(transpose?"(TM+8u)/8u":"(TK+8u)/8u")+");\n";
        }
        for(uint32_t j=0;j<rn;j++){
            const auto col="(wc*"+number(rn*fragment)+"+"+number(j*fragment)+")";
            const auto offset=transpose?number(kk)+"*(TN+8u)+"+col:col+"*(TK+8u)+"+number(kk);
            compute+="let bb_"+std::to_string(j)+"=subgroupMatrixLoad<subgroup_matrix_right<f16,"+dims+">,"+(transpose?"row_major":"col_major")+">(&sb,("+offset+")/8u,"+(transpose?"(TN+8u)/8u":"(TK+8u)/8u")+");\n";
            for(uint32_t i=0;i<rm;i++)compute+=acc(i,j)+"=subgroupMatrixMultiplyAccumulate(aa_"+std::to_string(i)+",bb_"+std::to_string(j)+","+acc(i,j)+");\n";
        }
        compute+="}\n";
    }
    replace("// VURIGAMI_ACCUMULATORS",init);
    replace("// VURIGAMI_FRAGMENTS",compute);
    replace("// VURIGAMI_OUTPUT",output);
    replace("// VURIGAMI_SCRATCH",scratch);
    replace("// VURIGAMI_PREFETCH_INITIAL",first);
    replace("// VURIGAMI_STAGE",stage);
    replace("// VURIGAMI_PREFETCH_NEXT",next);
    return source;
}
}
