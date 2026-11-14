/* SPDX-License-Identifier: MIT */
/* Offline native-channel handoff only; no change to the captured provider. */
#include "ctrl/ctrl2080/ctrl2080fifo.h"
#include "ctrl/ctrl2080/ctrl2080mc.h"
#include "channel.h"
#include "../../os/dev/gpu/fault.h"
/* Bind a fault's INST to the actual channel allocation, never its PDB/root.
 * RM uses aperture1 for VID, whereas C369 uses0; keep that conversion explicit.
 * Copy channels record identity only: KV first touch uses compute channels. */
static int capture_fault_describe(struct modelos_nv *c,u32 channel,int replay,
 struct mos_gpu_fault_binding *binding)
{
    NV2080_CTRL_CMD_FIFO_GET_CHANNEL_MEM_INFO_PARAMS memory={.hChannel=channel};
    int ret=rm_status("channel-instance",modelos_rm_control(c->stack,c->client,c->subdevice,
        NV2080_CTRL_CMD_FIFO_GET_CHANNEL_MEM_INFO,&memory,sizeof(memory)));
    if(ret)return ret;
    const NV2080_CTRL_FIFO_MEM_INFO *instance=&memory.chMemInfo.inst;
    u32 aperture,tier,roots=0;
    switch(instance->aperture){
    case NV2080_CTRL_CMD_FIFO_GET_CHANNEL_MEM_APERTURE_VIDMEM:aperture=0;tier=1;break;
    case NV2080_CTRL_CMD_FIFO_GET_CHANNEL_MEM_APERTURE_SYSMEM_COH:aperture=2;tier=0;break;
    case NV2080_CTRL_CMD_FIFO_GET_CHANNEL_MEM_APERTURE_SYSMEM_NCOH:aperture=3;tier=0;break;
    default:return -EOPNOTSUPP;
    }
    if(!instance->base||(instance->base&4095)||instance->size<0x208||
       instance->base>~0ULL-instance->size||instance->base+instance->size>(1ULL<<52))return -EINVAL;
    if(replay){
        ret=modelos_capture_channel_replay(instance->base,instance->size,tier,&roots);
        if(ret)return ret;if(!roots||roots>65)return -EIO;
    }
    *binding=(struct mos_gpu_fault_binding){.version=1,.channel=channel,
        .instance=instance->base,.bytes=instance->size,.aperture=aperture,.roots=roots};
    return 0;
}
static int capture_channel_replay(struct modelos_nv *c)
{
    struct mos_gpu_fault_binding binding;
    int ret=capture_fault_describe(c,c->channel,1,&binding);if(ret)return ret;
    NV2080_CTRL_MC_CHANGE_REPLAYABLE_FAULT_OWNERSHIP_PARAMS faults={.bOwnedByRm=NV_FALSE};
    ret=rm_status("owner-replayable-faults",modelos_rm_control(c->stack,c->client,c->subdevice,
        NV2080_CTRL_CMD_MC_CHANGE_REPLAYABLE_FAULT_OWNERSHIP,&faults,sizeof(faults)));
    if(ret)return ret;
    binding.owned=1;l2_record(43,0,&binding,sizeof(binding));
    return 0;
}
/* Called only after the first channel transferred the GPU-wide ownership. */
static int capture_fault_record(struct modelos_nv *c,u32 channel,int replay)
{
    struct mos_gpu_fault_binding binding;
    int ret=capture_fault_describe(c,channel,replay,&binding);if(ret)return ret;
    binding.owned=1;l2_record(43,0,&binding,sizeof(binding));return 0;
}

/* A second idle compute channel in its own TSG on the first one's VAS: its
 * own channel group and GR context, async subcontext, 64 KiB arena (GPFIFO,
 * USERD), error page, compute and copy objects and work-submit token, with the
 * same doorbell. The runlist time-slices the two TSGs as it does two CUDA
 * processes, so one Instance's Steps run while the other's channel waits on a
 * flag; a channel spinning on a host acquire cannot hold the other's methods.
 * Recorded as a second native context. */
#define SECOND_ARENA_VA (ARENA_VA+2*ARENA_SIZE)
static struct {
    NvHandle group,ctxshare,channel,compute,copy;NvU32 token;
    struct modelos_mem arena,error;
} second;
/* As capture_physical, which the producer adapter defines after this header. */
static u64 second_physical(void *cpu)
{
    return is_vmalloc_addr(cpu)?((u64)vmalloc_to_pfn(cpu)<<PAGE_SHIFT)|offset_in_page(cpu):virt_to_phys(cpu);
}
static int capture_copy_objects(struct modelos_nv *c);
static int capture_copy_token(struct modelos_nv *c);
static int capture_second_objects(struct modelos_nv *c)
{
    NV_CHANNEL_GROUP_ALLOCATION_PARAMETERS group={0};
    NV_CTXSHARE_ALLOCATION_PARAMETERS share={0};
    NV_CHANNELGPFIFO_ALLOCATION_PARAMETERS fifo={0};
    int ret;
    group.hVASpace=c->vaspace;group.engineType=NV2080_ENGINE_TYPE_GRAPHICS;
    RM_TRY("second-channel-group",alloc(c,c->device,&second.group,KEPLER_CHANNEL_GROUP_A,&group,sizeof(group)));
    share.hVASpace=c->vaspace;share.flags=NV_CTXSHARE_ALLOCATION_FLAGS_SUBCONTEXT_ASYNC;
    RM_TRY("second-context-share",alloc(c,second.group,&second.ctxshare,FERMI_CONTEXT_SHARE_A,&share,sizeof(share)));
    ret=memory_create(c,&second.arena,SECOND_ARENA_VA,ARENA_SIZE);if(ret)goto fail;
    ret=memory_create(c,&second.error,SECOND_ARENA_VA+ARENA_SIZE,4096);if(ret)goto fail;
    fifo.hObjectError=second.error.handle;fifo.hObjectBuffer=second.arena.handle;
    fifo.gpFifoOffset=second.arena.va;fifo.gpFifoEntries=FIFO_ENTRIES;fifo.hContextShare=second.ctxshare;
    fifo.hUserdMemory[c->subindex]=second.arena.handle;fifo.userdOffset[c->subindex]=USERD_OFF;
    fifo.engineType=NV2080_ENGINE_TYPE_GRAPHICS;
    RM_TRY("second-gpfifo",alloc(c,second.group,&second.channel,MODELOS_BLACKWELL_GPFIFO,&fifo,sizeof(fifo)));
    RM_TRY("second-compute",alloc(c,second.channel,&second.compute,c->compute_class,NULL,0));
    RM_TRY("second-copy",alloc(c,second.channel,&second.copy,c->copy_class,NULL,0));
    ret=capture_copy_objects(c);if(ret)goto fail;
    return 0;
fail:
    return ret;
}
/* The latency TSG interleaves ahead of bulk work. Both compute contexts are
 * CTA-preemptible; hardware semaphores also yield the current TSG explicitly.
 * These are original RM controls applied before the idle context handoff. */
static int capture_compute_schedule(struct modelos_nv *c)
{
    NV2080_CTRL_FIFO_RUNLIST_SET_SCHED_POLICY_PARAMS policy={
        .schedPolicy=NV2080_CTRL_FIFO_RUNLIST_SCHED_POLICY_CHANNEL_INTERLEAVED};
    NvHandle groups[]={c->group,second.group},channels[]={c->channel,second.channel};
    int ret;
    RM_TRY("compute-runlist-policy",modelos_rm_control(c->stack,c->client,c->subdevice,
        NV2080_CTRL_CMD_FIFO_RUNLIST_SET_SCHED_POLICY,&policy,sizeof(policy)));
    for(unsigned i=0;i<ARRAY_SIZE(groups);i++) {
        NVA06C_CTRL_INTERLEAVE_LEVEL_PARAMS priority={.tsgInterleaveLevel=
            i?NVA06C_CTRL_INTERLEAVE_LEVEL_HIGH:NVA06C_CTRL_INTERLEAVE_LEVEL_LOW};
        NV2080_CTRL_GR_SET_CTXSW_PREEMPTION_MODE_PARAMS preempt={
            .flags=NV2080_CTRL_GR_SET_CTXSW_PREEMPTION_MODE_FLAGS_CILP_SET,
            .hChannel=channels[i],.cilpPreemptMode=NV2080_CTRL_SET_CTXSW_PREEMPTION_MODE_COMPUTE_CTA};
        RM_TRY("compute-interleave",modelos_rm_control(c->stack,c->client,groups[i],
            NVA06C_CTRL_CMD_SET_INTERLEAVE_LEVEL,&priority,sizeof(priority)));
        RM_TRY("compute-preempt-mode",modelos_rm_control(c->stack,c->client,c->subdevice,
            NV2080_CTRL_CMD_GR_SET_CTXSW_PREEMPTION_MODE,&preempt,sizeof(preempt)));
        pr_info("MODELOS_COMPUTE_SCHEDULE channel=%x interleave=%u compute_preempt=%u\n",
            channels[i],priority.tsgInterleaveLevel,preempt.cilpPreemptMode);
    }
    return 0;
fail:
    return ret;
}
static int capture_second_token(struct modelos_nv *c)
{
    NVA06C_CTRL_GPFIFO_SCHEDULE_PARAMS schedule={.bEnable=NV_TRUE};
    NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN_PARAMS token={.workSubmitToken=U32_MAX};
    int ret;
    RM_TRY("second-schedule",modelos_rm_control(c->stack,c->client,second.group,
        NVA06C_CTRL_CMD_GPFIFO_SCHEDULE,&schedule,sizeof(schedule)));
    RM_TRY("second-work-token",modelos_rm_control(c->stack,c->client,second.channel,
        NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN,&token,sizeof(token)));
    second.token=token.workSubmitToken;
    ret=capture_compute_schedule(c);if(ret)goto fail;
    ret=capture_copy_token(c);if(ret)goto fail;
    return 0;
fail:
    return ret;
}

/* Dedicated input and output copy engines, each on its own TSG/runlist.
 * COPY4 maps to enhanced SYS reads and COPY5 to enhanced SYS writes in the
 * GB202 RM topology. Actual allocation and returned tokens are authoritative;
 * failure aborts the producer rather than silently sharing a compute runlist. */
#define COPY_ENGINES 2U
#define COPY_ARENA_VA (ARENA_VA+4*ARENA_SIZE)
static struct capture_copy_channel {
    NvHandle group,channel,copy;NvU32 token;
    struct modelos_mem arena,error;
} copych[COPY_ENGINES];
static int capture_copy_objects(struct modelos_nv *c)
{
    int ret;
    for(unsigned i=0;i<COPY_ENGINES;i++) {
        struct capture_copy_channel *q=copych+i;
        NV_CHANNEL_GROUP_ALLOCATION_PARAMETERS group={0};
        NV_CHANNELGPFIFO_ALLOCATION_PARAMETERS fifo={0};
        unsigned engine=4+i;
        u64 va=COPY_ARENA_VA+(u64)i*2*ARENA_SIZE;
        group.hVASpace=c->vaspace;group.engineType=NV2080_ENGINE_TYPE_COPY(engine);
        RM_TRY("copy-channel-group",alloc(c,c->device,&q->group,KEPLER_CHANNEL_GROUP_A,&group,sizeof(group)));
        ret=memory_create(c,&q->arena,va,ARENA_SIZE);if(ret)goto fail;
        ret=memory_create(c,&q->error,va+ARENA_SIZE,4096);if(ret)goto fail;
        fifo.hObjectError=q->error.handle;fifo.hObjectBuffer=q->arena.handle;
        fifo.gpFifoOffset=q->arena.va;fifo.gpFifoEntries=FIFO_ENTRIES;
        fifo.hUserdMemory[c->subindex]=q->arena.handle;fifo.userdOffset[c->subindex]=USERD_OFF;
        fifo.engineType=NV2080_ENGINE_TYPE_COPY(engine);
        RM_TRY("copy-gpfifo",alloc(c,q->group,&q->channel,MODELOS_BLACKWELL_GPFIFO,&fifo,sizeof(fifo)));
        RM_TRY("copy-object",alloc(c,q->channel,&q->copy,c->copy_class,NULL,0));
    }
    return 0;
fail:
    return ret;
}
static int capture_copy_token(struct modelos_nv *c)
{
    int ret;
    for(unsigned i=0;i<COPY_ENGINES;i++) {
        struct capture_copy_channel *q=copych+i;
        NVA06C_CTRL_GPFIFO_SCHEDULE_PARAMS schedule={.bEnable=NV_TRUE};
        NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN_PARAMS token={.workSubmitToken=U32_MAX};
        RM_TRY("copy-schedule",modelos_rm_control(c->stack,c->client,q->group,
            NVA06C_CTRL_CMD_GPFIFO_SCHEDULE,&schedule,sizeof(schedule)));
        RM_TRY("copy-work-token",modelos_rm_control(c->stack,c->client,q->channel,
            NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN,&token,sizeof(token)));
        q->token=token.workSubmitToken;
        if(!q->token||q->token==U32_MAX)return -ENODEV;
        if(((q->token>>16)&0x7f)==((second.token>>16)&0x7f))return -EINVAL;
        for(unsigned j=0;j<i;j++)
            if(((q->token>>16)&0x7f)==((copych[j].token>>16)&0x7f))return -EINVAL;
        pr_info("MODELOS_COPY_CHANNEL engine=%u channel=%x token=%x\n",4+i,q->channel,q->token);
    }
    return 0;
fail:
    return ret;
}
static int capture_copy_record(struct modelos_nv *c,const struct m3_native_context *first);
static int capture_second_record(struct modelos_nv *c,const struct m3_native_context *first)
{
    struct m3_native_context context=*first;
    if(!second.channel||!second.token||second.token==U32_MAX)return -ENODEV;
    if(READ_ONCE(*(u32 *)(second.arena.cpu+USERD_OFF+offsetof(AmpereAControlGPFifo,GPPut))))return -EBUSY;
    context.channel=second.channel;context.token=second.token;
    context.arena_va=second.arena.va;context.arena_bytes=second.arena.size;
    for(unsigned i=0;i<ARRAY_SIZE(context.arena_pages);i++)
        context.arena_pages[i]=second_physical((u8 *)second.arena.cpu+i*PAGE_SIZE);
    context.error_va=second.error.va;context.error_bytes=second.error.size;
    context.error_physical=second_physical(second.error.cpu);
    context.copy_handle=second.copy;
    int rc=capture_fault_record(c,context.channel,1);if(rc)return rc;
    l2_record(42,0,&context,sizeof(context));
    pr_info("MODELOS_NATIVE_SECOND_CONTEXT channel=%x token=%x\n",second.channel,second.token);
    return capture_copy_record(c,first);
}

/* Both copy contexts are recorded after the two compute contexts. */
static int capture_copy_record(struct modelos_nv *c,const struct m3_native_context *first)
{
    for(unsigned n=0;n<COPY_ENGINES;n++) {
        const struct capture_copy_channel *q=copych+n;
        struct m3_native_context context=*first;
        if(!q->channel||!q->token||q->token==U32_MAX)return -ENODEV;
        if(READ_ONCE(*(u32 *)(q->arena.cpu+USERD_OFF+offsetof(AmpereAControlGPFifo,GPPut))))return -EBUSY;
        context.channel=q->channel;context.token=q->token;context.compute_class=0;
        context.arena_va=q->arena.va;context.arena_bytes=q->arena.size;
        for(unsigned i=0;i<ARRAY_SIZE(context.arena_pages);i++)
            context.arena_pages[i]=second_physical((u8 *)q->arena.cpu+i*PAGE_SIZE);
        context.error_va=q->error.va;context.error_bytes=q->error.size;
        context.error_physical=second_physical(q->error.cpu);
        context.copy_handle=q->copy;
        int rc=capture_fault_record(c,context.channel,0);if(rc)return rc;
        l2_record(42,0,&context,sizeof(context));
        pr_info("MODELOS_NATIVE_COPY_CONTEXT engine=%u channel=%x token=%x\n",4+n,q->channel,q->token);
    }
    return 0;
}
