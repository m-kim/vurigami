// Included inside ggml-vulkan.cpp, after ggml_vk_cpy_to_contiguous.
// Opt-in integration for the pinned ec7f3ac9 llama.cpp checkout.
static bool ggml_vk_vurigami_mul_mat(ggml_backend_vk_context* ctx,vk_context& subctx,
        const ggml_tensor* a,const ggml_tensor* b,ggml_tensor* c,bool dryrun) {
    if(!ctx->device->vurigami_context || ctx->device->uma ||
       a->type!=GGML_TYPE_F16 || (b->type!=GGML_TYPE_F16&&b->type!=GGML_TYPE_F32) || c->type!=GGML_TYPE_F32 ||
       !ggml_is_contiguous(a)||!ggml_is_contiguous(b)||!ggml_is_contiguous(c)||
       a->ne[2]!=1||a->ne[3]!=1||b->ne[2]!=1||b->ne[3]!=1||c->ne[2]!=1||c->ne[3]!=1 ||
       a->ne[0]!=b->ne[0] || c->ne[0]!=a->ne[1] || c->ne[1]!=b->ne[1] ||
       a->ne[0]<=0||a->ne[1]<=0||b->ne[1]<=0||a->ne[0]>UINT32_MAX||a->ne[1]>UINT32_MAX||b->ne[1]>UINT32_MAX ||
       !a->buffer||!b->buffer||!c->buffer ||
       ggml_backend_buffer_is_host(a->buffer)||ggml_backend_buffer_is_host(b->buffer)||ggml_backend_buffer_is_host(c->buffer))return false;
    auto* ac=static_cast<ggml_backend_vk_buffer_context*>(a->buffer->context);
    auto* bc=static_cast<ggml_backend_vk_buffer_context*>(b->buffer->context);
    auto* cc=static_cast<ggml_backend_vk_buffer_context*>(c->buffer->context);
    const uint64_t ao=vk_tensor_offset(a)+a->view_offs,bo=vk_tensor_offset(b)+b->view_offs,co=vk_tensor_offset(c)+c->view_offs;
    const auto alignment=ctx->device->properties.limits.minStorageBufferOffsetAlignment;
    if(!ac->dev_buffer||!bc->dev_buffer||!cc->dev_buffer||ao%alignment||bo%alignment||co%alignment)return false;
    if(ao>ac->dev_buffer->size||ggml_nbytes(a)>ac->dev_buffer->size-ao||
       bo>bc->dev_buffer->size||ggml_nbytes(b)>bc->dev_buffer->size-bo||
       co>cc->dev_buffer->size||ggml_nbytes(c)>cc->dev_buffer->size-co)return false;
    const uint32_t m=uint32_t(a->ne[1]),n=uint32_t(b->ne[1]),k=uint32_t(a->ne[0]);
    const std::array<uint32_t,3> key{m,n,k};
    auto found=ctx->vurigami_plans.find(key);
    if(found==ctx->vurigami_plans.end()){
        try{found=ctx->vurigami_plans.emplace(key,ctx->device->vurigami_context->prepare({m,n,k,k,k,m,vurigami::Orientation::TN})).first;}
        catch(const vurigami::Error& e){
            if(e.status==vurigami::Status::unsupported_operation||e.status==vurigami::Status::invalid_argument)return false;
            throw;
        }
    }
    auto& plan=found->second;const auto& info=plan.info();
    const bool convert=b->type==GGML_TYPE_F32;
    // An odd count of packed halves needs one more half at the buffer end.
    // Converted activations have their own scratch sized from the plan.
    if(info.a_bytes>ac->dev_buffer->size-ao ||
       (!convert && info.b_bytes>bc->dev_buffer->size-bo))return false;
    vk_pipeline conversion;
    if(convert)conversion=ggml_vk_get_cpy_pipeline(ctx,b,nullptr,GGML_TYPE_F16);
    if(dryrun){
        ctx->prealloc_size_split_k=std::max(ctx->prealloc_size_split_k,size_t(info.workspace_bytes));
        if(convert){ctx->prealloc_size_y=std::max(ctx->prealloc_size_y,size_t(info.b_bytes));ggml_pipeline_request_descriptor_sets(ctx->device,conversion,1);}
        return true;
    }
    auto view=[](const vk_buffer& buffer,uint64_t offset,uint64_t bytes){return vurigami::BufferView{VkBuffer(buffer->buffer),offset,bytes};};
    auto input_b=convert?view(ctx->prealloc_y,0,info.b_bytes):view(bc->dev_buffer,bo,info.b_bytes);
    vurigami::BufferView scratch{};
    if(info.workspace_bytes)scratch=view(ctx->prealloc_split_k,0,info.workspace_bytes);
    ctx->vurigami_invocations.push_back(plan.bind({view(ac->dev_buffer,ao,info.a_bytes),input_b,view(cc->dev_buffer,co,info.c_bytes),scratch}));
    if(convert)ggml_vk_cpy_to_contiguous(ctx,subctx,conversion,b,
        {bc->dev_buffer,bo,ggml_nbytes(b)},{ctx->prealloc_y,0,info.b_bytes});
    ggml_vk_sync_buffers(subctx);
    ctx->vurigami_invocations.back().record(VkCommandBuffer(subctx->s->buffer));
    if(std::getenv("GGML_VK_VURIGAMI_TRACE"))
        std::cerr<<"vurigami-vulkan: dispatch "<<m<<"x"<<n<<"x"<<k<<" "<<info.kernel<<" groups="<<info.groups<<" split_tiles="<<info.split_tiles<<" converted_f32="<<convert<<"\n";
    return true;
}
