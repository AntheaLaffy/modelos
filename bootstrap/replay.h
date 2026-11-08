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
