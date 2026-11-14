/* SPDX-License-Identifier: MIT */
/* Included by the one native provider. Every stage is polled by that owner;
 * neither the copy semaphore nor the MMU fence is replaced by a CPU delay. */
static struct source_object *source_moving_object(struct source_instance *model,unsigned index) {
    return index==0?&model->kv:source_weight_part(model,index-1);
}
static const char *source_moving_name(unsigned index) {return index?"weights":"kv";}
/* Bind compiler-authored parameters to this round's leased model objects. */
static int source_training_launch_post(struct source_instance *model,const struct mos_training_launch *program,struct source_object *output,struct source_object *workspace) {
    struct mos_native_model_op op=*program->op;
    if(op.parameter_bytes>sizeof(op.parameters))return -EINVAL;
    unsigned role=0;
    while(role<SOURCE_PROGRAM_ROLES && (!source_program_role(model,role) || strcmp(source_program_role(model,role),program->role)))role++;
    if(role==SOURCE_PROGRAM_ROLES)return -EINVAL;
    op.role=role;
    for(unsigned i=0;i<program->binding_count;i++) {
        const struct mos_training_program_binding *binding=&program->bindings[i];
        struct source_object *object;
        u64 offset=binding->offset,address=0;
        switch(binding->source) {
        case MOS_TRAINING_WEIGHT:
            object=&model->weights;
            address=source_weight_address(model,offset,binding->bytes);
            if(!address)return -EINVAL;
            offset=address-object->va;break;
        case MOS_TRAINING_PARAMETER:
        case MOS_TRAINING_FIRST_MOMENT:
        case MOS_TRAINING_SECOND_MOMENT: {
            unsigned component=binding->source-MOS_TRAINING_PARAMETER;
            unsigned j=0;
            for(;j<model->input->training_parameter_count;j++) {
                const struct mos_training_initial_parameter *parameter=&model->input->training_parameters[j];
                if(offset>=parameter->offset && offset-parameter->offset<parameter->bytes) {
                    offset-=parameter->offset;break;
                }
            }
            if(j==model->input->training_parameter_count || j>=ARRAY_SIZE(model->training_objects))return -EINVAL;
            object=&model->training_objects[j][component];break;
        }
        case MOS_TRAINING_TAPE:object=&model->training_tape;break;
        case MOS_TRAINING_NORM_INPUTS:object=&model->training_norm_inputs;break;
        case MOS_TRAINING_NORM_GRADIENT:object=&model->training_norm_gradient;break;
        case MOS_TRAINING_GATE_UP_GRADIENT:object=&model->training_gate_up_gradient;break;
        case MOS_TRAINING_OUTPUT:object=output;break;
        case MOS_TRAINING_WORKSPACE:object=workspace;break;
        case MOS_TRAINING_FORWARD_QKV:
        case MOS_TRAINING_FORWARD_ATTENTION: {
            object=&model->scratch;
            u64 base=binding->source==MOS_TRAINING_FORWARD_QKV?model->forward.qkv:model->forward.attention;
            if(base<object->va || base-object->va>object->bytes || offset>object->bytes-(base-object->va))return -EINVAL;
            offset+=base-object->va;break;
        }
        case MOS_TRAINING_PROGRAM_GRADIENT: {
            unsigned j=0;
            while(j<model->input->training_derivative_count && strcmp(model->input->training_derivatives[j].role,binding->role))j++;
            if(j==model->input->training_derivative_count)return -EINVAL;
            object=&model->training_derivatives[j];break;
        }
        default:return -EINVAL;
        }
        if(!object->mapped || offset>object->bytes || binding->bytes>object->bytes-offset ||
           binding->parameter>op.parameter_bytes || sizeof(u64)>op.parameter_bytes-binding->parameter)return -EINVAL;
        address=object->va+offset;
        memcpy(op.parameters+binding->parameter,&address,sizeof(address));
    }
    return source_emit(model,&op);
}
static int source_training_program_post(struct source_instance *model,const struct mos_training_program *program,unsigned index) {
    for(unsigned i=0;i<program->launch_count;i++) {
        int rc=source_training_launch_post(model,&program->launches[i],&model->training_derivatives[index],&model->training_workspaces[index]);
        if(rc)return rc;
    }
    return 0;
}
static int source_compute_post(struct source_instance *model) {
    model->profile_step=model->profiling;
    u64 begin=model->profile_step?role_now_ns():0;
    if(model->input->program_family==1)return source_vllm_post(model,begin);
    int rc=source_reset_stream(model);if(rc)return rc;
    struct mos_native_forward forward;
    rc=source_attention_forward(model,&forward);if(rc){model->ops=0;return rc;}
    unsigned prefix_words=model->words,prefix_ops=model->ops,prefix_release=model->release;
    u64 prefix_copy_bytes=model->times[MOS_PROFILE_DMA_BYTES],prefix_acquires=model->times[MOS_PROFILE_ACQUIRES];
    bool reused=source_compute_cache_reuse(model,&forward);
    if(!reused) {
        if(model->training_forward) {
            if(!model->training_job.bound || forward.rows!=64 || forward.outputs!=1)return -EINVAL;
            u32 selected[64];for(unsigned i=0;i<64;i++)selected[i]=i;
            forward.selected=forward.hidden;
            rc=mos_native_model_lora_tape_forward_image(&forward,&model->lora,&model->tape,selected,64,model,source_emit);
            if(!rc && model->training_loss_programs) {
                if(!model->training_labels.mapped || !model->training_gradient.mapped ||
                   !model->training_loss_workspace.mapped)return -EINVAL;
                const struct mos_native_loss_gradient loss={forward.logits,model->training_labels.va,
                    model->training_gradient.va,model->training_loss_workspace.va};
                rc=mos_native_training_loss_gradient(&loss,model,source_emit);
                if(!rc && model->training_head_program) {
                    const struct mos_native_head_gradient head={model->training_gradient.va,
                        forward.head,model->training_hidden_gradient.va};
                    rc=mos_native_training_head_gradient(&head,model,source_emit);
                    if(!rc && model->training_norm_program) {
                        const struct mos_native_norm_gradient norm={model->training_hidden_gradient.va,
                            model->training_norm_inputs.va,forward.final_norm,model->training_norm_gradient.va};
                        rc=mos_native_training_norm_gradient(&norm,model,source_emit);
                        if(!rc && model->training_down_program) {
                            const struct mos_native_down_gradient down={model->training_norm_gradient.va,
                                forward.layers[forward.layer_count-1].down_weight,model->training_down_gradient.va};
                            rc=mos_native_training_down_gradient(&down,model,source_emit);
                            if(!rc && model->training_silu_program) {
                                const struct mos_native_silu_gradient silu={model->training_down_gradient.va,
                                    forward.gate_up,model->training_silu_gradient.va};
                                rc=mos_native_training_silu_gradient(&silu,model,source_emit);
                                if(!rc && model->training_gate_up_program) {
                                    const struct mos_native_gate_up_gradient gate_up={model->training_silu_gradient.va,
                                        forward.layers[forward.layer_count-1].gate_up_weight,model->training_gate_up_gradient.va};
                                    rc=mos_native_training_gate_up_gradient(&gate_up,model,source_emit);
                                    for(unsigned i=0;!rc && i<model->input->training_derivative_count;i++)
                                        rc=source_training_program_post(model,&model->input->training_derivatives[i],i);
                                }
                            }
                        }
                    }
                }
            }
        } else rc=mos_native_model_forward_image(&forward,model->last,model->count,model,source_emit);
        if(rc){model->ops=0;return rc;}
        source_compute_cache_save(model,&forward,prefix_words,prefix_ops,prefix_release,
                                  prefix_copy_bytes,prefix_acquires);
    }
    model->profile_timestamp=false;
    if(begin) {
        /* Forward ends in argmax, whose normal one-word release is unchanged.
         * Diagnostics append one dependent 8-byte copy and timestamp release.
         * These extra bytes/acquire are counted and never enter timed runs. */
        struct mos_native_model_op stamp={.kind=1,.source=model->forward.tokens,
            .destination=source_signal_va(model)+32,.copy_bytes=8};
        rc=source_emit(model,&stamp);if(rc){model->ops=0;return rc;}
        u32 *push=source_commands(model);
        if(model->words<17 || push[model->words-2]!=0x200180c0 ||
           ((push[model->words-1]>>3)&3)!=1)return -EINVAL;
        push[model->words-1]=(push[model->words-1]&~(3U<<3))|(2U<<3);
        model->profile_timestamp=true;
    }
    rc=source_upload_frames(model);if(rc){model->ops=0;return rc;}
    if(begin)model->times[MOS_PROFILE_COMPOSE_NS]+=role_now_ns()-begin;
    rc=source_post(model);
    return rc;
}
static int source_move_next(struct source_instance *model) {
    /* A failed map submission may own both backings before move_stage is
     * set. Do not overwrite its Move item or return its CE lease on retry. */
    if(model->move_stage || model->pending || model->move_op.active || model->ce_move.lease)return -EBUSY;
    source_placement_phase(model,SOURCE_PLACEMENT_SUBMIT);
    /* Only persistent weights move for parking. Private sequence storage
     * is retired/recreated separately; immutable Programs stay resident. */
    unsigned count=1+source_weight_count(model);
    for(unsigned i=0;i<count;i++) {
        if(model->placement_queued && !i)continue;
        struct source_object *o=source_moving_object(model,i);
        /* Every decode Step reads the immutable weights, even at B1. Their
         * GPU capacity is already reserved at activation; demoting them for a
         * sparse batch replaces cached device reads with PCIe reads per token.
         * KV alone retains the initial work-dependent residency policy. */
        u32 tier=model->placement_queued?model->placement_target:(i?1U:model->wanted_tier);
        if(!o->allocated || o->tier==tier)continue;
        if(!o->mapped || !model->move_va || !o->bytes || o->bytes>source_copy_alias_span(model))return -EINVAL;
        /* Mapping granule, not object size, selects the alias. Even a large
         * object can retain4KiB producer directories; mixing that alias with
         * previous2MiB leaves makes the next Move fail before publication. */
        int granule=mos_role_gpu_mapping_granule(o->map);
        if(granule<0)return granule;
        if(granule!=4096 && granule!=(2<<20))return -EINVAL;
        u64 alias=model->move_va+(granule==4096?source_copy_alias_span(model):0),ticket;
        model->move_item=(struct mos_move_item){.group=&o->group,.key=0,.target=o->resident};
        struct mos_residency *target=&model->move_item.target;
        target->flags=tier?MOS_MEMORY_GPU:MOS_MEMORY_RAM;
        target->gpu_va=tier?o->va:0;target->ram_gpu_va=tier?0:o->va;target->cpu=0;
        /* Best-effort independent CE; contention keeps the compute path.
         * Acquire before the destination mapping can become live. */
        int rc=mos_ce_transfer_acquire(&model->ce_move);
        if(rc && (model->ce_move.lease || (rc!=-ENODEV && rc!=-EBUSY)))return rc;
        rc=mos_move_begin(&model->move_op,&model->move_item,1);
        if(rc) {
            int drop=mos_ce_transfer_release(&model->ce_move);
            return drop?drop:rc;
        }
        source_placement_phase(model,SOURCE_PLACEMENT_MAP);
        rc=mos_role_gpu_move_post(o->map,tier,alias,&ticket);
        /* A failed mapping operation can retain an uncertain destination.
         * Keep the group locked together with ObjectMemory's backings. */
        if(rc)return rc;
        o->map=ticket;
        model->move_alias=alias;model->move_ticket=ticket;model->move_stage=1;
        model->move_index=i;model->move_tier=tier;
        model->move_bytes=o->bytes;model->move_started=role_now_ns();
        return 1;
    }
    return 0;
}
static int source_move_emit(struct source_instance *model,u64 source,u64 destination,u32 bytes) {
    struct mos_native_model_op op={.kind=1,.source=source,.destination=destination,.copy_bytes=bytes};
    return source_emit(model,&op);
}
static int source_move_poll(struct source_instance *model) {
    struct source_object *o=source_moving_object(model,model->move_index);
    int rc;
    switch(model->move_stage) {
    case 1: {
        rc=mos_role_gpu_poll(model->move_ticket);if(rc!=1)return rc;
        source_placement_phase(model,SOURCE_PLACEMENT_SUBMIT);
        u64 source,destination,bytes;
        rc=mos_role_gpu_move_copy(model->move_ticket,&source,&destination,&bytes);if(rc)return rc;
        if(source!=o->va || destination!=model->move_alias || bytes!=o->bytes)return -EINVAL;
        if(model->ce_move.lease) {
            /* The signal page is mapped for this Instance's lifetime. Its
             * bytes64..131 are private CE commands; byte256 is a private
             * chunk release, disjoint from compute signals/timestamps. */
            u64 signal=source_signal_va(model);
            rc=mos_ce_transfer_start(&model->ce_move,source,destination,bytes,
                signal+64,source_signal(model)+16,signal+256,source_signal(model)+64,1);
            if(rc)return rc;
            pr_info("MODEL_MOVE_COPY_POST engine=ce token=%x bytes=%llu chunk_bytes=%u map_ticket=%llu\n",
                model->ce_move.channel.aliases.token,bytes,model->ce_move.move.chunk_bytes,model->move_ticket);
            source_placement_phase(model,SOURCE_PLACEMENT_COPY);
            model->move_stage=2;return 0;
        }
        rc=source_reset_stream(model);if(rc)return rc;
        /* The existing data semaphore and MMU publication fence own the
         * complete range; no sampled comparison or second GPU round trip. */
        for(u64 offset=0;offset<bytes;) {
            u32 count=min_t(u64,bytes-offset,~0U);
            rc=source_move_emit(model,source+offset,destination+offset,count);if(rc)return rc;
            offset+=count;
        }
        rc=source_post(model);if(rc)return rc;
        pr_info("MODEL_MOVE_COPY_POST engine=compute bytes=%llu map_ticket=%llu\n",bytes,model->move_ticket);
        source_placement_phase(model,SOURCE_PLACEMENT_COPY);
        model->move_stage=2;return 0;
    }
    case 2:
        rc=model->ce_move.lease?mos_ce_transfer_poll(&model->ce_move):source_poll_stream(model);
        if(rc!=1)return rc;
        pr_info("MODEL_MOVE_COPY_FENCE engine=%s bytes=%llu map_ticket=%llu\n",
            model->ce_move.lease?"ce":"compute",model->move_bytes,model->move_ticket);
        /* This is the actual data semaphore. Only now may the runtime replace
         * the stable VA, remove the alias and start its MMU invalidation. */
        source_placement_phase(model,SOURCE_PLACEMENT_MAP);
        rc=mos_role_gpu_move_commit(model->move_ticket);if(rc)return rc;
        model->move_stage=3;return 0;
    case 3: {
        rc=mos_role_gpu_poll(model->move_ticket);if(rc!=1)return rc;
        rc=mos_ce_transfer_release(&model->ce_move);if(rc)return rc;
        source_placement_phase(model,SOURCE_PLACEMENT_FENCE);
        rc=mos_role_object_location(o->id,&o->physical,&o->bytes,&o->tier);if(rc)return rc;
        if(o->tier!=model->move_tier || o->bytes!=model->move_bytes)return -EINVAL;
        model->move_item.target.cpu=o->tier?0:(u64)(unsigned long)role_va(o->physical);
        pr_info("MODEL_MOVE object=%s tier=%u bytes=%llu ticket=%llu copy_fenced=1 mmu_fenced=1 stable_va=%llx elapsed_ns=%llu\n",
            source_moving_name(model->move_index),o->tier,o->bytes,o->map,o->va,role_now_ns()-model->move_started);
        if(model->profiling) {
            model->times[MOS_PROFILE_MOVE_NS]+=role_now_ns()-model->move_started;
            model->times[MOS_PROFILE_MOVE_BYTES]+=model->move_bytes;
        }
        if(model->placement_queued)model->times[model->placement_target?MOS_PROFILE_WAKE_BYTES:MOS_PROFILE_PARK_BYTES]+=model->move_bytes;
        source_placement_phase(model,SOURCE_PLACEMENT_READY);
        rc=mos_move_finish(&model->move_op,0);if(rc)return rc;
        model->move_stage=0;return 1;
    }
    default:return -EINVAL;
    }
}
