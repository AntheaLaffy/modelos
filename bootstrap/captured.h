/* SPDX-License-Identifier: MIT */
/* Offline RM resource provider. No model program or serving path runs here. */
#define L1_VA 0
struct l1_context {
    nvidia_stack_t *stack;
    NvHandle client, device, sub, virt;
    struct { NvHandle value; } resources[1];
    void *doorbell;
    NvU32 token;
};
static NV_STATUS l1_alloc(struct l1_context *c, NvHandle parent, NvHandle *handle,
                          NvU32 cls, void *params, NvU32 bytes)
{
    return modelos_rm_alloc(c->stack,c->client,parent,handle,cls,params,bytes);
}
#include "../serve/kernels/image-restore.h"
#include "../serve/hw/m3/generic_capture.h"
static struct l1_context captured_context;
static int capture_model_resources(struct modelos_nv *c)
{
    struct l1_context *input=&captured_context;
    input->stack=c->stack; input->client=c->client; input->device=c->device;
    input->sub=c->subdevice; input->virt=c->virtual_memory;
    input->resources[L1_VA].value=c->vaspace;
    NV_STATUS status=state_restore_allocations(input);
    if(status==NV_OK)status=state_restore_channels(input);
    if(status!=NV_OK)return rm_status("captured-resources",status);
    /* Include queue cursors and all actual RM inputs in the same recording.
     * The serving consumer restores opaque model contents after this handoff. */
    modelos_m3_snapshot_inputs();
    status=m3_generic_capture(input);
    if(status!=NV_OK)return rm_status("captured-owner",status);
    pr_info("M3_GENERIC_CAPTURE_PASS rm_linked=1 model_launches=0\n");
    return 0;
}
