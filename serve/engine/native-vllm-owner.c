/* SPDX-License-Identifier: MIT */
/* Included by the native owner. Only original production kernels are emitted;
 * all metadata, frame staging, KV pages and final Commit stay owner-held. */
static bool source_vllm_plan_reuse(struct source_instance *model,const struct mos_vllm8b_step_v1 *p) {
    const struct source_compute_cache *c=&model->compiled;
    const struct source_vllm_plan_key *key=&model->vllm_plan;
    if(model->pending || !c->valid || !model->frame_constants_ready ||
       !model->storage_owner || key->storage_owner!=model->storage_owner ||
       key->generation!=model->vllm_generation || key->kernel_times!=model->kernel_times ||
       c->profiled!=model->profile_step || c->count!=model->count ||
       c->prefix_words!=model->words || c->prefix_ops!=model->ops || c->prefix_release!=model->release ||
       c->words>ARRAY_SIZE(c->push) || model->words>source_stream_commands(model)/4 ||
       c->words>source_stream_commands(model)/4-model->words ||
       memcmp(&key->step,p,sizeof(*p)) || memcmp(key->layers,p->layers,sizeof(key->layers)) ||
       memcmp(key->bank,model->vllm_bank,sizeof(key->bank)))return false;
    memcpy(source_commands(model)+model->words,c->push,c->words*sizeof(u32));
    model->words+=c->words;model->frames_used=c->frames;model->ops=c->ops;model->release=c->release;
    model->chain_frame=c->chain_frame;model->chainable=c->chainable;
    model->chain_system=c->chain_system;model->local_bound=c->local_bound;
    if(model->profile_step) {
        model->times[MOS_PROFILE_KERNELS]+=c->frames;
        model->times[MOS_PROFILE_DMA_BYTES]+=c->copy_bytes;model->times[MOS_PROFILE_ACQUIRES]+=c->acquires;
    }
    return true;
}
static void source_vllm_plan_save(struct source_instance *model,const struct mos_vllm8b_step_v1 *p,
    unsigned words,unsigned ops,unsigned release,u64 bytes,u64 acquires) {
    struct source_compute_cache *c=&model->compiled;c->valid=false;
    if(model->pending || !model->storage_owner || !model->frames_used || words>model->words ||
       model->words>source_stream_commands(model)/4 || model->words-words>ARRAY_SIZE(c->push))return;
    if(model->profile_step && (model->times[MOS_PROFILE_DMA_BYTES]<bytes ||
       model->times[MOS_PROFILE_ACQUIRES]<acquires))return;
    struct source_vllm_plan_key *key=&model->vllm_plan;
    key->step=*p;memcpy(key->layers,p->layers,sizeof(key->layers));
    memcpy(key->bank,model->vllm_bank,sizeof(key->bank));
    key->storage_owner=model->storage_owner;key->generation=model->vllm_generation;key->kernel_times=model->kernel_times;
    c->profiled=model->profile_step;c->count=model->count;
    c->copy_bytes=c->profiled?model->times[MOS_PROFILE_DMA_BYTES]-bytes:0;
    c->acquires=c->profiled?model->times[MOS_PROFILE_ACQUIRES]-acquires:0;
    c->prefix_words=words;c->prefix_ops=ops;c->prefix_release=release;
    c->words=model->words-words;memcpy(c->push,source_commands(model)+words,c->words*sizeof(u32));
    c->frames=model->frames_used;c->ops=model->ops;c->release=model->release;
    c->chain_frame=model->chain_frame;c->chainable=model->chainable;
    c->chain_system=model->chain_system;c->local_bound=model->local_bound;c->valid=true;
}
static int source_vllm_bind(struct source_instance *model,u64 *cursor) {
    struct mos_vllm8b_step_v1 *p=&model->vllm;
    struct mos_native_forward *f=&model->forward;
    if(model->input->layer_count!=36 || model->input->hidden_size!=4096 ||
       model->input->intermediate_size!=12288 || model->input->query_heads!=32 ||
       model->input->kv_heads!=8 || model->input->head_dim!=128 || model->input->vocab_size!=151936 ||
       !f->device_cores || sizeof(model->vllm_arena)<mos_native_vllm8b_arena_bytes_v1() ||
       (u64)model->vllm_arena%mos_native_vllm8b_arena_align_v1())return -EINVAL;
    *p=(struct mos_vllm8b_step_v1){.version=1,.structure_bytes=sizeof(*p),.device_sms=f->device_cores,
        .cache_blocks=(source_kv_slots(model)-1)/16,.embedding=f->embedding,.rope=f->rope,
        .residual_a=f->residual,.residual_b=f->hidden,.qkv=f->qkv,.attention=f->attention,
        .gate_up=f->gate_up,.activated=f->activation,.final_norm=f->final_norm,.head=f->head,
        .logits=f->logits,.logits_f32=f->logits_f32,.tokens=f->tokens,.reduce_workspace=f->partial,
        .counters=f->counters,.counter_zero=f->counter_zero,.k_scale=f->counter_zero+512,.v_scale=f->counter_zero+516,
        .dimensions={model->input->hidden_size,model->input->query_heads*model->input->head_dim,
            model->input->kv_heads*model->input->head_dim,model->input->intermediate_size,model->input->vocab_size},
        .layers=model->vllm_layers,.layer_count=36,.arena=model->vllm_arena,.arena_bytes=sizeof(model->vllm_arena)};
#define VLLM_BUFFER(field,bytes) do{p->field=source_scratch(model,cursor,bytes);if(!p->field)return -ENOSPC;}while(0)
    VLLM_BUFFER(normalized,(u64)source_layout_for(model)->rows*8192);
    VLLM_BUFFER(query,(u64)source_layout_for(model)->rows*8192);VLLM_BUFFER(key,(u64)source_layout_for(model)->rows*2048);
    VLLM_BUFFER(projected,(u64)source_layout_for(model)->rows*8192);VLLM_BUFFER(mlp_normalized,(u64)source_layout_for(model)->rows*8192);
    VLLM_BUFFER(down,(u64)source_layout_for(model)->rows*8192);
    VLLM_BUFFER(group_query,16*8192);VLLM_BUFFER(group_output,16*8192);
    VLLM_BUFFER(lse,(u64)source_layout_for(model)->rows*32*4);
    VLLM_BUFFER(partial_output,16*32*32*128*4);VLLM_BUFFER(partial_lse,16*32*32*4);
#undef VLLM_BUFFER
    for(unsigned i=0;i<36;i++) {
        const struct mos_native_layer *l=&f->layers[i];
        model->vllm_layers[i]=(struct mos_vllm8b_layer_v1){
            .input_norm=l->input_norm,.qkv_weight=l->qkv_weight,.q_norm=l->q_norm,.k_norm=l->k_norm,
            .output_weight=l->output_weight,.post_norm=l->post_norm,.gate_up_weight=l->gate_up_weight,
            .down_weight=l->down_weight,.cache=l->k};
    }
    model->vllm_generation=1;
    pr_info("ROLE_VLLM8B_BOUND bank=20 layers=36 cache_blocks=%u scratch_used=%llu metadata_bytes=%u\n",
        p->cache_blocks,*cursor,source_layout_for(model)->vllm_metadata);
    return 0;
}

static int source_vllm_emit(void *context,const struct mos_vllm8b_call_v2 *call) {
    struct source_instance *model=context;
    struct mos_vllm8b_binding_v2 bound;
    const struct mos_vllm8b_loaded_v2 *bank=model->vllm_bank;size_t count=20;
    if(model->vllm_bank_checked) {
        /* The owner keeps this table and its Programs immutable throughout
         * synchronous composition. The first callback checked every entry,
         * generation and duplicate. Later calls still use the original Rust
         * checker for the exact selected entry, ABI, resources and geometry. */
        if(!call || !call->origin || !call->entry || !call->origin_bytes ||
           call->origin_bytes>512 || !call->entry_bytes || call->entry_bytes>4096)return -EINVAL;
        bank=NULL;
        for(unsigned i=0;i<20;i++) {
            const struct mos_vllm8b_loaded_v2 *row=&model->vllm_bank[i];
            if(row->origin_bytes==call->origin_bytes && row->entry_bytes==call->entry_bytes &&
               !memcmp(row->origin,call->origin,call->origin_bytes) &&
               !memcmp(row->entry,call->entry,call->entry_bytes)){bank=row;break;}
        }
        if(!bank)return -EINVAL;
        count=1;
    }
    int rc=mos_native_vllm8b_resolve_call_v2(call,bank,count,model->vllm_generation,&bound);
    if(rc)return rc;
    model->vllm_bank_checked=true;
    if(bound.handle>=20 || bound.prepared!=&model->program[bound.handle].entry ||
       call->parameter_bytes>sizeof(model->vllm_op.parameters))return -EINVAL;
    struct mos_native_model_op *op=&model->vllm_op;
    memset(op,0,sizeof(*op));op->role=bound.handle;op->parameter_bytes=call->parameter_bytes;
    memcpy(op->parameters,call->parameters,call->parameter_bytes);
    memcpy(op->grid,call->grid,sizeof(op->grid));memcpy(op->block,call->block,sizeof(op->block));
    op->shared=call->dynamic_shared;
    return source_emit(model,op);
}

static int source_vllm_group(struct source_instance *model,u32 first,u32 count,u32 group) {
    if(!count || count>16 || first>model->count || count>model->count-first || group>=SOURCE_VLLM_GROUPS)return -EINVAL;
    struct mos_vllm8b_step_v1 p=model->vllm;
    const struct mos_work *work=&model->work[first];
    bool decode=work->position>=work->count;
    bool packed=!decode&&count==16;
    u32 per=model->ends[first]-work->position;
    if(packed && (group || !per || per>128))return -EOPNOTSUPP;
    p.phase=decode?0:1;p.rows=decode?count:packed?per*16:per;
    if((!decode && ((count!=1&&!packed) || (!p.rows || p.rows>2048))) ||
       (decode && count!=1 && count!=16))return -EOPNOTSUPP;
    p.version=packed?2:!decode&&work->position?3:1;p.reserved[0]=packed?16:0;p.reserved[1]=0;
    if((decode && count==16)||packed) {p.group_query=model->vllm.group_query;p.group_output=packed?0:model->vllm.group_output;}
    else p.group_query=p.group_output=0;
    if(!decode)p.partial_output=p.partial_lse=0;
    p.tokens=model->forward.tokens+(u64)first*8;
    for(u32 i=0;i<count;i++) {
        const struct mos_work *w=&model->work[first+i];u32 owner=w->handle.slot,length=model->ends[first+i];
        if(owner>=SOURCE_OWNERS || model->owners[owner]!=w->request ||
           length>8192 || length>model->credits[owner] || !model->slot[owner] ||
           (decode && w->position<w->count))return -EINVAL;
        if(packed) {
            if(w->position || w->count!=per || length!=per || !model->prompt[owner])return -EOPNOTSUPP;
            memcpy(model->vllm_prefill_tokens+(u64)i*per,model->prompt[owner],per*sizeof(u32));
        }
        u32 pages=(length+15)/16;
        for(u32 j=0;j<pages;j++) {
            u32 slot=model->slot[owner][j*16];
            if(!slot || (slot-1)%16 || (slot-1)/16>=p.cache_blocks ||
               !model->kv_blocks[1+(slot-1)/16].refs)return -EINVAL;
            model->vllm_pages[i][j]=(slot-1)/16;
        }
        for(u32 j=0;j<length;j++)
            if(model->slot[owner][j]!=model->vllm_pages[i][j/16]*16+1+j%16)return -EINVAL;
        model->vllm_sequences[i]=(struct mos_vllm8b_sequence_v1){.token_id=w->token,.length=length,
            .pages=model->vllm_pages[i],.page_count=pages};
    }
    u64 staging=model->vllm_metadata+(u64)group*65536;
    u32 metadata_capacity=packed?131072:65536;
    struct mos_vllm8b_metadata_v1 metadata={.version=p.version,.structure_bytes=sizeof(metadata),.reserved=packed?16:0,
        .phase=p.phase,.rows=p.rows,.cache_blocks=p.cache_blocks,
        .sequences=model->vllm_sequences,.sequence_count=count,
        .prefill_tokens=decode?NULL:packed?model->vllm_prefill_tokens:model->prompt[work->handle.slot]+work->position,.prefill_count=decode?0:p.rows,
        .staging=source_meta_cpu(model,staging),.staging_bytes=metadata_capacity,
        .gpu_base=model->attention_metadata,.gpu_bytes=metadata_capacity,.generation=group+1};
    struct mos_vllm8b_metadata_views_v1 views;
    int rc=mos_native_vllm8b_prepare_metadata_v1(&metadata,&views);if(rc)return rc;
    rc=mos_native_vllm8b_bind_metadata_v1(&p,&views,group+1);if(rc)return rc;
    struct mos_native_model_op *copy=&model->vllm_op;
    memset(copy,0,sizeof(*copy));copy->kind=1;copy->source=staging;
    copy->destination=model->attention_metadata;copy->copy_bytes=views.metadata_bytes;
    rc=source_emit(model,copy);if(rc)return rc;
    /* Only one complete decode group may retain CPU launch input. Fresh
     * metadata above is never skipped, nor is the final QMD upload/fence. */
    bool reusable=decode && !first && !group && count==model->count;
    unsigned prefix_words=model->words,prefix_ops=model->ops,prefix_release=model->release;
    u64 prefix_bytes=model->times[MOS_PROFILE_DMA_BYTES],prefix_acquires=model->times[MOS_PROFILE_ACQUIRES];
    if(reusable && source_vllm_plan_reuse(model,&p)) {
        if(model->profile_step)model->vllm_plan_hits++;
        return 0;
    }
    if(reusable && model->profile_step)model->vllm_plan_misses++;
    model->compiled.valid=false;
    u64 destination=0;
    rc=mos_native_vllm8b_compose_step_v2(&p,&destination,model,source_vllm_emit);
    if(rc)return rc;
    if(destination!=p.tokens)return -EIO;
    if(reusable)source_vllm_plan_save(model,&p,prefix_words,prefix_ops,prefix_release,prefix_bytes,prefix_acquires);
    return 0;
}

static int source_vllm_post(struct source_instance *model,u64 begin) {
    if(!model->vllm_generation || model->pending || !model->count || model->count>16 ||
       !model->metadata.mapped || !model->scratch.mapped || !model->kv.mapped)return -EINVAL;
    int rc=source_reset_stream(model);if(rc)return rc;
    model->vllm_bank_checked=false;
    u32 *scales=source_meta_cpu(model,model->forward.counter_zero+512);
    scales[0]=scales[1]=0x3f800000U; /* original BF16 cache's owned FP32 scale inputs */
    model->round_cpu_write=true;
    bool packed=!model->forward.phase && model->count==16 && model->ends[0] && model->ends[0]<=128;
    for(u32 i=0;packed&&i<16;i++)if(model->work[i].position || model->work[i].count!=model->ends[0] ||
        model->ends[i]!=model->ends[0])packed=false;
    if((model->forward.phase && model->count==16)||packed)rc=source_vllm_group(model,0,16,0);
    else for(u32 i=0;i<model->count;i++){rc=source_vllm_group(model,i,1,i);if(rc)break;}
    if(rc){model->compiled.valid=false;model->ops=0;return rc;}
    model->profile_timestamp=false;
    if(begin) {
        struct mos_native_model_op *stamp=&model->vllm_op;
        memset(stamp,0,sizeof(*stamp));stamp->kind=1;stamp->source=model->forward.tokens;
        stamp->destination=source_signal_va(model)+32;stamp->copy_bytes=8;
        rc=source_emit(model,stamp);if(rc){model->compiled.valid=false;model->ops=0;return rc;}
        u32 *push=source_commands(model);
        if(model->words<17 || push[model->words-2]!=0x200180c0 || ((push[model->words-1]>>3)&3)!=1) {
            model->compiled.valid=false;model->ops=0;return -EINVAL;
        }
        push[model->words-1]=(push[model->words-1]&~(3U<<3))|(2U<<3);model->profile_timestamp=true;
    }
    rc=source_upload_frames(model);if(rc){model->compiled.valid=false;model->ops=0;return rc;}
    if(begin)model->times[MOS_PROFILE_COMPOSE_NS]+=role_now_ns()-begin;
    rc=source_post(model);if(rc)model->compiled.valid=false;return rc;
}
