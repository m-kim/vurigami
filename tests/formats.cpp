// One public-API test compiled against each backend. The unequal dimensions,
// nontrivial strides and repeated shapes exercise independent transposes and
// cache keys. All operands and sums are exactly representable.
#include <cmath>
#include <cstring>
#include <iostream>
#include <vector>
#ifdef TEST_WEBGPU
#include "app.hpp"
namespace api = vurigami::webgpu;
using demo::App;
using demo::Buffer;
using demo::expect;
static uint8_t* data(Buffer& b) { return b.host.data()+b.offset; }
#else
#include "vulkan_app.hpp"
namespace api = vurigami;
static uint8_t* data(Buffer& b) { return b.data+b.offset; }
#endif

static uint16_t encode(float x, bool bf) {
    uint32_t bits;
    std::memcpy(&bits,&x,sizeof bits);
    if (bf) return uint16_t(bits>>16);
    // The generator uses only signed normal powers of two.
    return uint16_t(((bits>>16)&0x8000) | ((((bits>>23)&255)-112)<<10));
}
static float value(unsigned row, unsigned q, bool left, bool bf) {
    const unsigned seed = left ? (13*row+q*5+q/7)%11 : (7*row+q*3+q/5)%13;
    const int shift = bf ? (left ? 40 : -40) : 0;
    const float mantissa = bf ? 1.0f+0.25f*float((seed/3)%4) : 1.0f;
    return std::ldexp(seed%2 ? -mantissa : mantissa, shift+int(seed%4)-2);
}

static void run(App& app, api::Context& ctx, api::Orientation layout, api::InputType type,
                bool split, bool direct, unsigned m=192,unsigned n=32,unsigned k=576,unsigned pad=8) {
    using O = api::Orientation;
    const bool ta=layout==O::TN || layout==O::TT, tb=layout==O::NT || layout==O::TT;
    const bool bf=type==api::InputType::BF16;
    const unsigned lda=(ta?k:m)+pad, ldb=(tb?n:k)+2*pad, ldc=m+7;
    api::Gemm g{m,n,k,lda,ldb,ldc,layout,type};
    api::PrepareOptions options;
    if(!split) options.workspace_limit=0;
#ifdef TEST_WEBGPU
    options.portable_direct=direct;
#else
    (void)direct;
#endif
    auto plan=ctx.prepare(g,options);
    const auto& info=plan.info();
    expect(info.a_bytes==4*((lda*(ta?m:k)+1)/2) && info.b_bytes==4*((ldb*(tb?k:n)+1)/2),"wrong input extent");
    expect(info.c_bytes==4*ldc*n,"wrong output extent");
    expect(bool(info.split_tiles)==split,"unexpected split");
    if(m%16 || n%16 || k%16 || lda%8 || ldb%8) {
        expect(info.kernel.find("edge_")!=std::string::npos && !info.workspace_bytes,"expected guarded tiles");
    }
    Buffer a(app,info.a_bytes),b(app,info.b_bytes),c(app,info.c_bytes),scratch(app,info.workspace_bytes);
    for(unsigned q=0;q<k;q++) {
        for(unsigned r=0;r<m;r++) {
            auto bits=encode(value(r,q,true,bf),bf);
            std::memcpy(data(a)+2*(ta?r*lda+q:q*lda+r),&bits,2);
        }
        for(unsigned j=0;j<n;j++) {
            auto bits=encode(value(j,q,false,bf),bf);
            std::memcpy(data(b)+2*(tb?q*ldb+j:j*ldb+q),&bits,2);
        }
    }
#ifdef TEST_WEBGPU
    auto op=plan.bind({a.view(),b.view(),c.view(),scratch.view()});
    a.upload(); b.upload(); c.upload(); scratch.upload();
    auto encoder=wgpuDeviceCreateCommandEncoder(app.device,nullptr);
    op.record(encoder); app.submit(encoder);
    auto result=c.read(),ar=a.read(),br=b.read();
    expect(a.guards(ar)&&b.guards(br)&&c.guards(result)&&scratch.guards(scratch.read()),"guard");
    expect(ar==a.host && br==b.host,"input overwritten");
    auto* out=result.data()+c.offset;
    app.check_errors();
#else
    const std::vector<uint8_t> original_a(data(a),data(a)+a.bytes), original_b(data(b),data(b)+b.bytes);
    if(app.device_addresses){
        const auto args=plan.pack({a.address(),b.address(),c.address(),info.workspace_bytes?scratch.address():0});
        Buffer block(app,sizeof(args));
        std::memcpy(data(block),&args,sizeof(args));
        const api::BdaPushConstants push{block.address(),0};
        app.run([&](auto cmd){plan.record(cmd,push);});
        block.guards();
        expect(!std::memcmp(data(block),&args,sizeof(args)),"argument block overwritten");
    }else{
        auto op=plan.bind({a.view(),b.view(),c.view(),scratch.view()});
        app.run([&](auto cmd){op.record(cmd);});
    }
    a.guards(); b.guards(); c.guards(); scratch.guards();
    expect(std::equal(original_a.begin(),original_a.end(),data(a)) &&
           std::equal(original_b.begin(),original_b.end(),data(b)),"input overwritten");
    auto* out=data(c);
#endif
    for(unsigned j=0;j<n;j++)for(unsigned r=0;r<ldc;r++) {
        auto* at=out+4*(j*ldc+r);
        if(r>=m) {
            uint32_t pad; std::memcpy(&pad,at,4); expect(pad==0xa5a5a5a5,"padding");
            continue;
        }
        float actual; std::memcpy(&actual,at,4);
        float reference=0;
        for(unsigned q=0;q<k;q++)reference+=value(r,q,true,bf)*value(j,q,false,bf);
        expect(actual==reference,"matrix element mismatch");
    }
    std::cout<<"PASS "<<info.kernel<<" split="<<info.split_tiles<<std::endl;
}

#ifdef TEST_WEBGPU
int main() try {
    App app;
    api::Context ctx({app.adapter,app.device,true,false,true});
    std::cout<<"WebGPU "<<std::hex<<ctx.capabilities().device_id<<std::dec<<std::endl;
#else
int main(int argc,char** argv) try {
    const bool bda=argc==2 && std::string(argv[1])=="--bda";
    App app(bda);
    if(bda && !app.device_addresses){std::cout<<"SKIP bufferDeviceAddress unavailable\n";return 77;}
    auto attach=app.attach(); attach.enabled={};
    attach.enabled.buffer_device_address=bda;
    api::Context ctx(attach);
    std::cout<<"Vulkan "<<std::hex<<app.properties.deviceID<<std::dec<<std::endl;
#endif
    using O=api::Orientation;
    const auto tiny=ctx.prepare({1,3,5});
    expect(tiny.info().a_bytes==12 && tiny.info().b_bytes==32 && tiny.info().c_bytes==12,
           "incorrect packed TN shape");
    for(auto o:{O::TN,O::NT,O::NN,O::TT}) {
        for(auto t:{api::InputType::FP16,api::InputType::BF16}) {
            const auto packed=api::Gemm::packed(19,7,33,o,t);
            expect(packed.lda==(o==O::TN||o==O::TT?33u:19u) &&
                   packed.ldb==(o==O::NT||o==O::TT?7u:33u) && packed.ldc==19 &&
                   packed.orientation==o && packed.input_type==t,"incorrect packed strides");
            run(app,ctx,o,t,true,false);
            run(app,ctx,o,t,false,false);
            run(app,ctx,o,t,false,false,19,7,33,0);
            run(app,ctx,o,t,false,false,32,32,64,1);
            run(app,ctx,o,t,false,false,65,35,17);
#ifdef TEST_WEBGPU
            run(app,ctx,o,t,false,true);
            run(app,ctx,o,t,false,true,19,7,33,0);
#endif
        }
    }
    run(app,ctx,O::TN,api::InputType::FP16,false,false,1,1,1,0);
    run(app,ctx,O::NT,api::InputType::BF16,false,false,1,137,63,0);
    run(app,ctx,O::TT,api::InputType::FP16,false,false,139,1,13,0);
    // More tiles than a 65535-group dispatch, even for the widest tile.
    run(app,ctx,O::NN,api::InputType::FP16,false,false,65536*64+1,1,1,0);
    // Exercise automatic selection on devices offering matrix paths too.
#ifdef TEST_WEBGPU
    auto automatic=app.create_context();
#else
    auto automatic=std::make_unique<api::Context>(app.attach());
    if(app.device_addresses)for(auto o:{O::TN,O::NT}) {
        run(app,*automatic,o,api::InputType::FP16,false,false);
        run(app,*automatic,o,api::InputType::FP16,true,false,32,32,8192);
    }
#endif
    for(auto o:{O::TN,O::NT,O::NN,O::TT})run(app,*automatic,o,api::InputType::BF16,false,false);
    for(auto o:{O::NN,O::TT})run(app,*automatic,o,api::InputType::FP16,false,false);
    return 0;
} catch(const std::exception& e) {std::cerr<<e.what()<<std::endl;return 1;}
