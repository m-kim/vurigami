#include "mock_vulkan.hpp"
#include <vurigami/vulkan.hpp>
#include <iostream>
#include <stdexcept>

using namespace vurigami;

static void expect(bool value,const char* message) {
    if(!value) throw std::runtime_error(message);
}

static void expect_failure(const Capabilities& caps,const Gemm& problem,Status expected) {
    try { select_kernel(caps,problem); }
    catch(const Error& error) {
        if(error.status==expected) return;
        throw;
    }
    throw std::runtime_error("invalid selection accepted");
}

static void check_dispatch(const KernelDispatch& dispatch,uint32_t groups,uint32_t constants) {
    expect(dispatch.spirv && dispatch.spirv_bytes>=20 && dispatch.spirv_bytes%4==0 &&
           dispatch.spirv[0]==0x07230203u,"invalid SPIR-V");
    expect(dispatch.grid.x==groups && dispatch.grid.y==1 && dispatch.grid.z==1,"incorrect grid");
    const auto spec=dispatch.specialization_info();
    expect(spec.mapEntryCount==constants && spec.dataSize==4*constants,"bad specialization size");
    if(constants) expect(spec.pData==dispatch.specialization.data(),"stale specialization pointer");
    for(uint32_t i=0;i<constants;++i) {
        const auto& entry=spec.pMapEntries[i];
        expect(entry.constantID==i && entry.offset==4*i && entry.size==4,"bad specialization map");
    }
}

static void check_selection(uint32_t size) {
    using test::Json;
    mock::reset(Json::Object{{"caps",Json::Object{
        {"matrix_m",size},{"matrix_n",size},{"matrix_k",size},
        {"subgroup_size",64},{"subgroup_size_control",true}}}});
    const auto caps=query(mock::handle<VkInstance>(1),mock::handle<VkPhysicalDevice>(2));
    expect(caps.matrix_size==size && caps.limits.minStorageBufferOffsetAlignment==256,"bad snapshot");
    mock::reset(); // From here on, even a physical-device query must fail the test.

    const auto tn=select_kernel(caps,{32,32,8192});
    const auto nt=select_kernel(caps,Gemm::packed(32,32,8192,Orientation::NT));
    expect(tn.gemm.spirv!=nt.gemm.spirv,"TN and NT require different cooperative modules");
    for(const auto& plan:{tn,nt}) { // Copies must retain valid shader and specialization views.
        check_dispatch(plan.gemm,plan.info.groups,9);
        expect(plan.gemm.specialization[8]==size && plan.info.matrix_size==size,"wrong fragment");
        expect(plan.gemm.required_subgroup_size==32 && plan.required_features.subgroup_size_control &&
               plan.gemm.stage_flags==VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT,
               "missing subgroup requirements");
        expect(plan.info.workspace_bytes && plan.reduction,"missing Stream-K reduction");
        check_dispatch(*plan.reduction,4,0);
        expect(!plan.reduction->stage_flags && !plan.reduction->required_subgroup_size,
               "unexpected reduction requirements");
    }

    const auto direct=select_kernel(caps,{32,32,8192},{0});
    expect(!direct.reduction && !direct.info.workspace_bytes,"zero workspace must give direct stores");
    expect_failure({}, {32,32,8192},Status::unsupported_device);
    expect_failure(caps,{32,32,8192,0,8192,32},Status::invalid_argument);
    const auto tail=select_kernel(caps,{31,33,65},{0});
    expect(tail.info.matrix_size==4 && !tail.reduction && !tail.info.workspace_bytes &&
           tail.info.a_bytes==4032 && tail.info.b_bytes==4292 && tail.info.c_bytes==4092,
           "wrong guarded plan or final packed word");
    expect(tail.gemm.spirv!=tn.gemm.spirv && !tail.required_features.cooperative_matrix,
           "edge kernel must work without matrix features");
    auto limited=caps;
    limited.limits.maxComputeWorkGroupCount[0]=2;
    const auto large=select_kernel(limited,{8193,8193,7});
    expect(large.gemm.grid.x==2 && large.info.groups==2 && large.push_constants[11]==2,
           "guarded grid must fit the device dispatch limit");
    auto small=caps;
    small.limits.maxComputeWorkGroupInvocations=128;
    expect(!select_kernel(small,{32,32,8192}).reduction,"reduction exceeds device limits");
    small.limits.maxStorageBufferRange=128;
    expect_failure(small,{32,32,8192},Status::unsupported_operation);
    const auto portable_caps=caps.with_enabled({});
    const auto portable=select_kernel(portable_caps,{192,32,576});
    expect(tail.gemm.spirv!=portable.gemm.spirv,"tail and full tiles shared a shader");
    const auto transposed=select_kernel(portable_caps,Gemm::packed(192,32,576,Orientation::NT));
    expect(portable.info.matrix_size==4 && !portable.gemm.stage_flags &&
           !portable.required_features.cooperative_matrix,"disabled features were used");
    expect(portable.gemm.spirv==transposed.gemm.spirv && !portable.gemm.specialization[7] &&
           transposed.gemm.specialization[7]==1,"wrong portable orientation");
    expect(transposed.push_constants[0]==32 && transposed.push_constants[1]==192 &&
           transposed.push_constants[3]==32 && transposed.push_constants[4]==192 &&
           transposed.push_constants[5]==192,"wrong packed NT axes");
    expect(select_kernel(caps,{192,32,16}).gemm.spirv==portable.gemm.spirv,"shape fallback missing");
    // Check packed strides and the portable shader's layout/type specialization
    // even when the physical device can run cooperative FP16 TN and NT.
    struct Format { Orientation layout; uint32_t lda,ldb,code; };
    for(auto f : {Format{Orientation::TN,576,576,0},Format{Orientation::NT,192,32,1},
                  Format{Orientation::NN,192,576,2},Format{Orientation::TT,576,32,3}}) {
        for(auto type : {InputType::FP16,InputType::BF16}) {
            const auto g=Gemm::packed(192,32,576,f.layout,type);
            expect(g.lda==f.lda && g.ldb==f.ldb && g.ldc==192,"wrong packed strides");
            const bool bf16=type==InputType::BF16;
            const auto plan=select_kernel((bf16 || f.code>=2)?caps:portable_caps,g);
            expect(plan.gemm.spirv==portable.gemm.spirv && plan.info.matrix_size==4 &&
                   plan.gemm.specialization[7]==f.code+(bf16?4u:0u),"wrong portable input format");
            const auto odd=select_kernel(caps,Gemm::packed(19,7,33,f.layout,type));
            expect(odd.gemm.spirv==tail.gemm.spirv && odd.gemm.specialization[7]==f.code+(bf16?4u:0u),
                   "wrong edge input format");
        }
    }
    const auto& info=portable.info;
    const auto buffers=portable.descriptors({{mock::handle<VkBuffer>(1),0,info.a_bytes},
                                            {mock::handle<VkBuffer>(2),0,info.b_bytes},
                                            {mock::handle<VkBuffer>(3),0,info.c_bytes},
                                            {mock::handle<VkBuffer>(4),0,info.workspace_bytes}});
    expect(mock::id(buffers[0].buffer)==2 && buffers[0].range==info.b_bytes &&
           mock::id(buffers[1].buffer)==1 && buffers[1].range==info.a_bytes &&
           buffers[2].range==info.c_bytes && buffers[3].range==info.workspace_bytes,
           "wrong descriptor ranges");
    expect(mock::snapshot().at("calls").object().empty(),"kernel selection called Vulkan");
}

int main() {
    check_selection(8);
    check_selection(16);
    std::cout<<"PASS kernel selection and descriptor mapping without a logical device\n";
}
