/* SPDX-License-Identifier: MIT */
/* Included by the one native provider. Every stage is polled by that owner;
 * neither the copy semaphore nor the MMU fence is replaced by a CPU delay. */
static struct source_object *source_moving_object(unsigned index) {
    return index?&source_model.weights:&source_model.kv;
}
static int source_compute_post(void) {
    source_model.profile_step=source_model.profiling && source_model.forward.phase==1;
    u64 begin=source_model.profile_step?role_now_ns():0;
    int rc=source_reset_stream();if(rc)return rc;
    rc=mos_native_model_forward(&source_model.forward,source_model.last,source_model.count,NULL,source_emit);
    if(rc){source_model.ops=0;return rc;}
    source_model.profile_timestamp=false;
    if(begin) {
        /* Forward ends in argmax, whose normal one-word release is unchanged.
         * Diagnostics append one dependent 8-byte copy and timestamp release.
         * These extra bytes/acquire are counted and never enter timed runs. */
        struct mos_native_model_op stamp={.kind=1,.source=source_model.forward.tokens,
            .destination=source_signal_va()+32,.copy_bytes=8};
        rc=source_emit(NULL,&stamp);if(rc){source_model.ops=0;return rc;}
        u32 *push=source_commands();
        if(source_model.words<17 || push[source_model.words-2]!=0x200180c0 ||
           ((push[source_model.words-1]>>3)&3)!=1)return -EINVAL;
        push[source_model.words-1]=(push[source_model.words-1]&~(3U<<3))|(2U<<3);
        source_model.profile_timestamp=true;
        source_model.times[4]+=role_now_ns()-begin;
    }
    rc=source_post();
    if(!rc)pr_info("M6_NATIVE_STEP_POST phase=%u rows=%u requests=%u kernels=%u ops=%u words=%u release=%u\n",
        source_model.forward.phase,source_model.forward.rows,source_model.count,
        source_model.frames_used,source_model.ops,source_model.words,source_model.release);
    return rc;
}
static int source_move_next(void) {
    if(source_model.move_stage || source_model.pending)return -EBUSY;
    for(unsigned i=0;i<2;i++) {
        struct source_object *o=source_moving_object(i);
        if(!o->allocated || o->tier==source_model.wanted_tier)continue;
        if(!o->allocated || !o->mapped || !source_model.move_guard.mapped ||
           !source_model.move_va || !o->bytes || o->bytes>2ULL<<30)return -EINVAL;
        u64 ticket;
        int rc=mos_role_gpu_move_post(o->map,source_model.wanted_tier,source_model.move_va,&ticket);
        if(rc)return rc;
        o->map=ticket;
        source_model.move_ticket=ticket;source_model.move_stage=1;
        source_model.move_index=i;source_model.move_tier=source_model.wanted_tier;
        source_model.move_bytes=o->bytes;source_model.move_started=role_now_ns();
        memset(role_va(source_model.move_guard.physical),0xa5,source_model.move_guard.bytes);
        return 1;
    }
    return 0;
}
static int source_move_emit(u64 source,u64 destination,u32 bytes) {
    struct mos_native_model_op op={.kind=1,.source=source,.destination=destination,.copy_bytes=bytes};
    return source_emit(NULL,&op);
}
static int source_move_poll(void) {
    struct source_object *o=source_moving_object(source_model.move_index);
    struct source_object *guard=&source_model.move_guard;
    int rc;
    switch(source_model.move_stage) {
    case 1: {
        rc=mos_role_gpu_poll(source_model.move_ticket);if(rc!=1)return rc;
        u64 source,destination,bytes;
        rc=mos_role_gpu_move_copy(source_model.move_ticket,&source,&destination,&bytes);if(rc)return rc;
        if(source!=o->va || destination!=source_model.move_va || bytes!=o->bytes || bytes<4096 || bytes>~0U)return -EINVAL;
        rc=source_reset_stream();if(rc)return rc;
        /* Copy independent boundary samples from the still-live old mapping,
         * then all bytes into the reserved destination on the same CAB5. */
        rc=source_move_emit(source,guard->va,4096);if(rc)return rc;
        rc=source_move_emit(source+bytes-4096,guard->va+4096,4096);if(rc)return rc;
        rc=source_move_emit(source,destination,bytes);if(rc)return rc;
        rc=source_post();if(rc)return rc;
        source_model.move_stage=2;return 0;
    }
    case 2:
        rc=source_poll_stream();if(rc!=1)return rc;
        /* This is the actual data semaphore. Only now may the runtime replace
         * the stable VA, remove the alias and start its MMU invalidation. */
        rc=mos_role_gpu_move_commit(source_model.move_ticket);if(rc)return rc;
        source_model.move_stage=3;return 0;
    case 3:
        rc=mos_role_gpu_poll(source_model.move_ticket);if(rc!=1)return rc;
        rc=mos_role_object_location(o->id,&o->physical,&o->bytes,&o->tier);if(rc)return rc;
        if(o->tier!=source_model.move_tier || o->bytes!=source_model.move_bytes)return -EINVAL;
        rc=source_reset_stream();if(rc)return rc;
        rc=source_move_emit(o->va,guard->va+8192,4096);if(rc)return rc;
        rc=source_move_emit(o->va+o->bytes-4096,guard->va+12288,4096);if(rc)return rc;
        rc=source_post();if(rc)return rc;
        source_model.move_stage=4;return 0;
    case 4: {
        rc=source_poll_stream();if(rc!=1)return rc;
        const u8 *data=role_va(guard->physical);
        if(memcmp(data,data+8192,8192))return -EIO;
        for(unsigned i=16384;i<guard->bytes;i++)if(data[i]!=0xa5)return -EIO;
        pr_info("M2_NATIVE_RELOCATE_PASS object=%s tier=%u bytes=%llu ticket=%llu "
                "sampled_bytes=8192 guard_bytes=%llu copy_fenced=1 mmu_fenced=1 stable_va=%llx elapsed_ns=%llu\n",
            source_model.move_index?"weights":"kv",o->tier,o->bytes,o->map,
            guard->bytes-16384,o->va,role_now_ns()-source_model.move_started);
        if(source_model.profiling) {
            source_model.times[8]+=role_now_ns()-source_model.move_started;
            source_model.times[9]+=source_model.move_bytes;
        }
        source_model.move_stage=0;return 1;
    }
    default:return -EINVAL;
    }
}
