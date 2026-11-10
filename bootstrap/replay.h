/* SPDX-License-Identifier: MIT */
/* Offline native-channel handoff only; no change to the captured provider. */
#include "ctrl/ctrl2080/ctrl2080fifo.h"
#include "ctrl/ctrl2080/ctrl2080mc.h"
#include "ctrl/ctrl0080/ctrl0080fifo.h"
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
/* Instruction-level compute preemption (CILP), set up as CUDA sets up a
 * compute context on Linux and as RM's vGPU path binds preemption buffers:
 * for each bind buffer MAIN..RTV, RM's context-buffer size for the matching
 * engine id (GRAPHICS_PREEMPT + i), vidmem in this client mapped into the
 * channel's VAS, then NV2080_CTRL_CMD_GR_CTXSW_PREEMPTION_BIND with compute
 * CILP. Flash's window waits are spin kernels (Strata's wait_flag_ge on mapped
 * host memory); a TSG switch can take such a resident CTA off the GPU only
 * with CILP. Done for each channel before its first work. */
static int capture_compute_preemption(struct modelos_nv *c,NvHandle channel)
{
    NV2080_CTRL_GR_CTXSW_PREEMPTION_BIND_PARAMS bind={0};
    int ret;
    for(unsigned i=0;i<NV2080_CTRL_CMD_GR_CTXSW_PREEMPTION_BIND_BUFFERS_CONTEXT_POOL;i++) {
        NV2080_CTRL_GR_GET_ENGINE_CONTEXT_PROPERTIES_PARAMS info={0};
        NV_MEMORY_ALLOCATION_PARAMS physical={0},virtual={0};
        NVOS46_PARAMETERS map={0};
        NvHandle memory=0,dma=0;
        info.engineId=NV0080_CTRL_FIFO_GET_ENGINE_CONTEXT_PROPERTIES_ENGINE_ID_GRAPHICS_PREEMPT+i;
        RM_TRY("preempt-size",modelos_rm_control(c->stack,c->client,c->subdevice,
            NV2080_CTRL_CMD_GR_GET_ENGINE_CONTEXT_PROPERTIES,&info,sizeof(info)));
        pr_info("MODELOS_PREEMPT_BUFFER channel=%x buffer=%u size=%u alignment=%u\n",
            channel,i,info.size,info.alignment);
        if(!info.size)continue;
        physical.owner=c->client;physical.type=NVOS32_TYPE_IMAGE;
        physical.size=info.size;physical.alignment=info.alignment?info.alignment:4096;
        physical.flags=NVOS32_ALLOC_FLAGS_ALIGNMENT_FORCE;
        physical.attr=DRF_DEF(OS32,_ATTR,_LOCATION,_VIDMEM);physical.numaNode=-1;
        /* 0x40 is NV01_MEMORY_LOCAL_USER, as the owner arena allocates it. */
        RM_TRY("preempt-memory",alloc(c,c->device,&memory,0x40,&physical,sizeof(physical)));
        virtual.owner=c->client;virtual.type=NVOS32_TYPE_IMAGE;
        virtual.size=info.size;virtual.alignment=physical.alignment;
        virtual.flags=NVOS32_ALLOC_FLAGS_VIRTUAL|NVOS32_ALLOC_FLAGS_ALIGNMENT_FORCE;
        virtual.attr=DRF_DEF(OS32,_ATTR,_LOCATION,_ANY);virtual.hVASpace=c->vaspace;virtual.numaNode=-1;
        RM_TRY("preempt-virtual",alloc(c,c->device,&dma,NV50_MEMORY_VIRTUAL,&virtual,sizeof(virtual)));
        map.hClient=c->client;map.hDevice=c->device;map.hDma=dma;map.hMemory=memory;map.length=info.size;
        RM_TRY("preempt-map",modelos_rm_map_dma(c->stack,&map));
        bind.vMemPtrs[i]=map.dmaOffset;
        pr_info("MODELOS_PREEMPT_BUFFER channel=%x buffer=%u va=%llx\n",channel,i,map.dmaOffset);
    }
    bind.flags=NV2080_CTRL_GR_SET_CTXSW_PREEMPTION_MODE_FLAGS_CILP_SET;
    bind.hClient=c->client;bind.hChannel=channel;
    bind.cilpPreemptMode=NV2080_CTRL_SET_CTXSW_PREEMPTION_MODE_COMPUTE_CILP;
    RM_TRY("preempt-bind",modelos_rm_control(c->stack,c->client,c->subdevice,
        NV2080_CTRL_CMD_GR_CTXSW_PREEMPTION_BIND,&bind,sizeof(bind)));
    pr_info("MODELOS_COMPUTE_PREEMPTION channel=%x mode=cilp bound=1\n",channel);
    return 0;
fail:
    return ret;
}
static struct {
    NvHandle group,ctxshare,channel,compute,copy;NvU32 token;
    struct modelos_mem arena,error;
} second;
/* As capture_physical, which the producer adapter defines after this header. */
static u64 second_physical(void *cpu)
{
    return is_vmalloc_addr(cpu)?((u64)vmalloc_to_pfn(cpu)<<PAGE_SHIFT)|offset_in_page(cpu):virt_to_phys(cpu);
}
static int capture_second_objects(struct modelos_nv *c)
{
    NV_CHANNEL_GROUP_ALLOCATION_PARAMETERS group={0};
    NV_CTXSHARE_ALLOCATION_PARAMETERS share={0};
    NV_CHANNELGPFIFO_ALLOCATION_PARAMETERS fifo={0};
    int ret;
    ret=capture_compute_preemption(c,c->channel);if(ret)goto fail;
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
    ret=capture_compute_preemption(c,second.channel);if(ret)goto fail;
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
