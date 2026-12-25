#include "support/vulkan_app.hpp"

static void rejects(const std::function<void()>& f,origami::Status status){try{f();}catch(const origami::Error& e){expect(e.status==status,"wrong error status");return;}throw std::runtime_error("invalid call accepted");}
static void test(App& app,origami::Context& context,origami::Orientation orientation,uint32_t m,uint32_t n,uint32_t k,bool padded,bool no_workspace,unsigned& split_count){
    const bool tn=orientation==origami::Orientation::TN;
    origami::Gemm gemm{m,n,k,(tn?k:m)+(padded?8u:0u),(tn?k:n)+(padded?16u:0u),m+(padded?7u:0u),orientation};
    auto plan=context.prepare(gemm,{no_workspace?0ULL:32ULL*1024*1024,false});const auto info=plan.info();
    if(info.split_tiles)++split_count;
    Buffer a(app,info.a_bytes),b(app,info.b_bytes),c(app,info.c_bytes),other(app,info.c_bytes),workspace(app,info.workspace_bytes);
    auto* ap=reinterpret_cast<uint16_t*>(a.data+a.offset);auto* bp=reinterpret_cast<uint16_t*>(b.data+b.offset);
    for(size_t i=0;i<info.a_bytes/2;++i)ap[i]=half(float(int(i%29)-14)/19);
    for(size_t i=0;i<info.b_bytes/2;++i)bp[i]=half(float(int(i%23)-11)/17);
    auto poison=[&](Buffer& output){auto* p=reinterpret_cast<uint32_t*>(output.data+output.offset);for(uint32_t col=0;col<n;++col)for(uint32_t row=0;row<m;++row)p[col*gemm.ldc+row]=0x7fc00000;};
    poison(c);poison(other);
    origami::Bindings bindings{a.view(),b.view(),c.view(),workspace.view()};
    auto invalid=bindings;invalid.a.bytes=0;rejects([&]{plan.bind(invalid);},origami::Status::invalid_argument);
    invalid=bindings;invalid.c=a.view();rejects([&]{plan.bind(invalid);},origami::Status::invalid_argument);
    invalid=bindings;invalid.a.offset++;rejects([&]{plan.bind(invalid);},origami::Status::invalid_argument);
    if(info.workspace_bytes){invalid=bindings;invalid.workspace.bytes=0;rejects([&]{plan.bind(invalid);},origami::Status::invalid_argument);}
    auto first=plan.bind(bindings);bindings.c=other.view();auto second=plan.bind(bindings);
    // Both bindings exist before either records. Sharing mutable descriptor sets
    // would leave the first output poisoned and fail this check.
    app.run([&](auto command){first.record(command);
        VkMemoryBarrier reuse{VK_STRUCTURE_TYPE_MEMORY_BARRIER};reuse.srcAccessMask=VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT;reuse.dstAccessMask=reuse.srcAccessMask;
        vkCmdPipelineBarrier(command,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,0,1,&reuse,0,nullptr,0,nullptr);
        second.record(command);
    });
    for(Buffer* out:{&c,&other}){
        auto* cp=reinterpret_cast<float*>(out->data+out->offset);
        for(uint32_t col=0;col<n;++col)for(uint32_t row=0;row<m;++row){
            double reference=0;for(uint32_t q=0;q<k;++q)reference+=double(unhalf(ap[tn?row*gemm.lda+q:q*gemm.lda+row]))*unhalf(bp[tn?col*gemm.ldb+q:q*gemm.ldb+col]);
            float value=cp[col*gemm.ldc+row];
            if(!std::isfinite(value)||std::abs(value-reference)>0.003+0.002*std::abs(reference))throw std::runtime_error("CPU reference mismatch");
        }
        auto* bits=reinterpret_cast<uint32_t*>(out->data+out->offset);
        for(uint32_t col=0;col<n;++col)for(uint32_t row=m;row<gemm.ldc;++row)expect(bits[col*gemm.ldc+row]==0xa5a5a5a5,"output stride padding overwritten");
        out->guards();
    }
    a.guards();b.guards();workspace.guards();
    std::cout<<"PASS "<<(tn?"TN":"NT")<<" "<<m<<"x"<<n<<"x"<<k<<" "<<info.kernel<<" groups="<<info.groups<<" split_tiles="<<info.split_tiles<<" workspace="<<info.workspace_bytes<<" padded="<<padded<<"\n";
}
int main(){try{
    App app;
    auto missing=app.attach();missing.enabled.cooperative_matrix=false;
    rejects([&]{origami::Context unused(missing);},origami::Status::invalid_argument);
    missing=app.attach();missing.enabled.compute_full_subgroups=false;
    rejects([&]{origami::Context unused(missing);},origami::Status::invalid_argument);
    origami::Context context(app.attach());
    rejects([&]{context.prepare({0,32,64,64,64,32});},origami::Status::invalid_argument);
    rejects([&]{context.prepare({1,1,1,1,1,1});},origami::Status::unsupported_operation);
    rejects([&]{context.prepare({64,32,128,1,128,64});},origami::Status::invalid_argument);
    rejects([&]{context.prepare({UINT32_MAX,UINT32_MAX,UINT32_MAX,UINT32_MAX,UINT32_MAX,UINT32_MAX});},origami::Status::unsupported_operation);
    rejects([&]{origami::Plan{}.info();},origami::Status::invalid_argument);
    rejects([&]{origami::Invocation{}.record(app.command);},origami::Status::invalid_argument);
    unsigned split_count=0,cases=0;
    for(auto o:{origami::Orientation::TN,origami::Orientation::NT}){
        for(bool padded:{false,true})for(bool direct:{false,true}){
            test(app,context,o,96,32,640,padded,direct,split_count);++cases;
        }
        test(app,context,o,32,32,8192,true,false,split_count);++cases;
        test(app,context,o,256,128,512,false,false,split_count);++cases;
    }
    expect(split_count>0,"suite did not exercise split Stream-K reduction");
    std::cout<<"PASS: "<<cases<<" operations, "<<2*cases<<" immutable bindings, "<<split_count<<" split Stream-K operations; CPU references, NaN poisoning, offsets, guards, padding, errors\n";
}catch(const std::exception& e){std::cerr<<"FAIL: "<<e.what()<<"\n";return 1;}}
