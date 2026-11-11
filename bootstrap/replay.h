/* SPDX-License-Identifier: MIT */
/* Offline native-channel handoff only; no change to the captured provider. */
#include "ctrl/ctrl2080/ctrl2080fifo.h"
#include "ctrl/ctrl2080/ctrl2080mc.h"
#include "channel.h"
static int capture_channel_replay(struct modelos_nv *c)
{
    NV2080_CTRL_CMD_FIFO_GET_CHANNEL_MEM_INFO_PARAMS memory={.hChannel=c->channel};
    int ret=rm_status("channel-instance",modelos_rm_control(c->stack,c->client,c->subdevice,
        NV2080_CTRL_CMD_FIFO_GET_CHANNEL_MEM_INFO,&memory,sizeof(memory)));
    if(ret)return ret;
    const NV2080_CTRL_FIFO_MEM_INFO *instance=&memory.chMemInfo.inst;
    u32 tier,roots=0;
    switch(instance->aperture){
    case NV2080_CTRL_CMD_FIFO_GET_CHANNEL_MEM_APERTURE_VIDMEM:tier=1;break;
    case NV2080_CTRL_CMD_FIFO_GET_CHANNEL_MEM_APERTURE_SYSMEM_COH:
    case NV2080_CTRL_CMD_FIFO_GET_CHANNEL_MEM_APERTURE_SYSMEM_NCOH:tier=0;break;
    default:return -EOPNOTSUPP;
    }
    ret=modelos_capture_channel_replay(instance->base,instance->size,tier,&roots);
    pr_info("MODELOS_CHANNEL_REPLAY channel=%x physical=%llx bytes=%llu tier=%u roots=%u status=%d\n",
        c->channel,instance->base,instance->size,tier,roots,ret);
    if(ret)return ret;
    NV2080_CTRL_MC_CHANGE_REPLAYABLE_FAULT_OWNERSHIP_PARAMS faults={.bOwnedByRm=NV_FALSE};
    return rm_status("owner-replayable-faults",modelos_rm_control(c->stack,c->client,c->subdevice,
        NV2080_CTRL_CMD_MC_CHANGE_REPLAYABLE_FAULT_OWNERSHIP,&faults,sizeof(faults)));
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
    ret=capture_copy_token(c);if(ret)goto fail;
    return 0;
fail:
    return ret;
}

/* A copy-engine channel in its own TSG on the same VAS (engine type COPY(COPY_ENGINE)): the runlist of that copy engine is not
 * the compute runlist, so its copies run while the compute channels run kernels. Idle here; recorded as a third native context
 * when COPY_RECORD is set. */
#define COPY_ENGINE 2
#define COPY_ENGINE_CLASS 0xc9b5   /* BLACKWELL_DMA_COPY_A: the async copy engines reject CAB5 (RM: bad class 0xcab5 on COPY(2)) */
#define COPY_ARENA_VA (ARENA_VA+4*ARENA_SIZE)
static struct {
    NvHandle group,channel,copy;NvU32 token;
    struct modelos_mem arena,error;
} copych;
static int capture_copy_objects(struct modelos_nv *c)
{
    /* Probe: for copy engine types 1..7 allocate a TSG and channel, try the Blackwell/Hopper copy classes; keep the first that RM
     * accepts. Every attempt is logged (MODELOS_COPY_PROBE). */
    static const NvU32 classes[]={0xcab5,0xc9b5,0xc8b5,0xc7b5,0xc6b5,0xc5b5};
    NV_CHANNEL_GROUP_ALLOCATION_PARAMETERS group;
    NV_CHANNELGPFIFO_ALLOCATION_PARAMETERS fifo;
    int ret;
    ret=memory_create(c,&copych.arena,COPY_ARENA_VA,ARENA_SIZE);if(ret)goto fail;
    ret=memory_create(c,&copych.error,COPY_ARENA_VA+ARENA_SIZE,4096);if(ret)goto fail;
    for(unsigned e=COPY_ENGINE;e<8;e++){
        memset(&group,0,sizeof(group));memset(&fifo,0,sizeof(fifo));
        group.hVASpace=c->vaspace;group.engineType=NV2080_ENGINE_TYPE_COPY(e);
        NV_STATUS st=alloc(c,c->device,&copych.group,KEPLER_CHANNEL_GROUP_A,&group,sizeof(group));
        pr_info("MODELOS_COPY_PROBE engine=%u stage=group status=0x%x\n",e,st);
        if(st)continue;
        fifo.hObjectError=copych.error.handle;fifo.hObjectBuffer=copych.arena.handle;
        fifo.gpFifoOffset=copych.arena.va;fifo.gpFifoEntries=FIFO_ENTRIES;
        fifo.hUserdMemory[c->subindex]=copych.arena.handle;fifo.userdOffset[c->subindex]=USERD_OFF;
        fifo.engineType=NV2080_ENGINE_TYPE_COPY(e);
        st=alloc(c,copych.group,&copych.channel,MODELOS_BLACKWELL_GPFIFO,&fifo,sizeof(fifo));
        pr_info("MODELOS_COPY_PROBE engine=%u stage=gpfifo status=0x%x\n",e,st);
        if(st){modelos_rm_free(c->stack,c->client,copych.group);continue;}
        for(unsigned k=0;k<ARRAY_SIZE(classes);k++){
            st=alloc(c,copych.channel,&copych.copy,classes[k],NULL,0);
            pr_info("MODELOS_COPY_PROBE engine=%u stage=object class=%x status=0x%x\n",e,classes[k],st);
            if(!st){pr_info("MODELOS_COPY_PROBE accepted engine=%u class=%x\n",e,classes[k]);return 0;}
        }
        modelos_rm_free(c->stack,c->client,copych.channel);
        modelos_rm_free(c->stack,c->client,copych.group);
    }
    ret=-ENODEV;
fail:
    return ret;
}
static int capture_copy_token(struct modelos_nv *c)
{
    NVA06C_CTRL_GPFIFO_SCHEDULE_PARAMS schedule={.bEnable=NV_TRUE};
    NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN_PARAMS token={.workSubmitToken=U32_MAX};
    int ret;
    RM_TRY("copy-schedule",modelos_rm_control(c->stack,c->client,copych.group,
        NVA06C_CTRL_CMD_GPFIFO_SCHEDULE,&schedule,sizeof(schedule)));
    RM_TRY("copy-work-token",modelos_rm_control(c->stack,c->client,copych.channel,
        NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN,&token,sizeof(token)));
    copych.token=token.workSubmitToken;
    pr_info("MODELOS_COPY_CHANNEL engine=%u channel=%x token=%x\n",COPY_ENGINE,copych.channel,copych.token);
    return 0;
fail:
    return ret;
}
static int capture_second_record(const struct m3_native_context *first)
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
    l2_record(42,0,&context,sizeof(context));
    pr_info("MODELOS_NATIVE_SECOND_CONTEXT channel=%x token=%x\n",second.channel,second.token);
    return 0;
}
