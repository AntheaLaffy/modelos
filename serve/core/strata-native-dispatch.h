/* SPDX-License-Identifier: MIT
 * First production-coordinator integration gate: a captured routed CPU window.
 * The GPU plan is disabled; GPU-resident rows are zero CPU contributions.
 */
#include <linux/crc32.h>
#include "strata-dispatch-native.h"
#include "strata-dispatch-data.h"
static NV_STATUS strata_native_dispatch(void)
{
 struct mos_strata_tier_instance instance={};
 struct mos_strata_residency *residency=NULL;
 struct mos_strata_dispatch_kernel *owner=NULL;
 const void *activation=NULL,*ids=NULL;
 void *output=NULL;
 u32 crc=0;int ret=-ENOMEM;
 residency=kvzalloc(sizeof(strata_image_initial),GFP_KERNEL);
 output=kvzalloc(MOS_DISPATCH_OUTPUT_BYTES,GFP_KERNEL);
 if(!residency || !output)goto out;
 ret=mos_strata_tier_bind(&instance,&strata_tier_image,residency,sizeof(strata_image_initial),NULL,strata_native_ram);
 if(ret)goto out;
 ret=strata_native_ram(NULL,MOS_DISPATCH_INPUT_ALLOCATION,MOS_DISPATCH_INPUT_OFFSET,MOS_DISPATCH_TOKENS*2560*4,&activation);
 if(ret)goto out;
 ret=strata_native_ram(NULL,MOS_DISPATCH_IDS_ALLOCATION,MOS_DISPATCH_IDS_OFFSET,MOS_DISPATCH_TOKENS*10*4,&ids);
 if(ret)goto out;
 ret=mos_strata_dispatch_kernel_start(&instance,&owner);if(ret)goto out;
 ret=mos_strata_dispatch_kernel_run(owner,MOS_DISPATCH_LAYER,activation,ids,MOS_DISPATCH_TOKENS,10,output);
 if(ret)goto out;
 crc=crc32_le(~0U,output,MOS_DISPATCH_OUTPUT_BYTES)^~0U;
 if(crc!=MOS_DISPATCH_OUTPUT_CRC)ret=-EILSEQ;
out:
 mos_strata_dispatch_kernel_stop(owner);mos_strata_tier_unbind(&instance);
 kvfree(output);kvfree(residency);
 pr_info("STRATA_NATIVE_DISPATCH result=%d layer=%u activation_rows=%u top=10 crc=%08x expected=%08x cpl=0 mm=none context_alive=1 gpu_plan=off no_gpu_submission=1 no_tcp=1 no_token_gate=1\n",ret,MOS_DISPATCH_LAYER,MOS_DISPATCH_TOKENS,crc,MOS_DISPATCH_OUTPUT_CRC);
 return ret?NV_ERR_INVALID_DATA:NV_OK;
}
