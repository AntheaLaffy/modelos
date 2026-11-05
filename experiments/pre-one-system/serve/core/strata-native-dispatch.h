/* SPDX-License-Identifier: MIT
 * First production-coordinator integration gate: a captured routed CPU window.
 * Optional plan publication uses captured mapped buffers and A/B flags. No
 * GPU is launched by this component; GPU-resident rows stay CPU-contribution zero.
 */
#include <linux/crc32.h>
#include "strata-dispatch-native.h"
#include "strata-dispatch-data.h"
#if MOS_DISPATCH_HAS_PLAN
struct strata_dispatch_flags {volatile u32 *a,*b;u32 want;};
static void strata_dispatch_plan_publish(void *opaque)
{
 struct strata_dispatch_flags *flags=opaque;wmb();WRITE_ONCE(*flags->a,flags->want);
}
static void strata_dispatch_plan_fetch_complete(void *opaque)
{
 struct strata_dispatch_flags *flags=opaque;wmb();WRITE_ONCE(*flags->b,flags->want);
}
#endif
static NV_STATUS strata_native_dispatch(void)
{
 struct mos_strata_tier_instance instance={};
 struct mos_strata_residency *residency=NULL;
 struct mos_strata_dispatch_kernel *owner=NULL;
 const void *activation=NULL,*ids=NULL;
 void *output=NULL;
#if MOS_DISPATCH_HAS_PLAN
 struct mos_strata_dispatch_plan plan={};struct strata_dispatch_flags flags={};
 const void *plan_bytes=NULL,*flag_a=NULL,*flag_b=NULL;bool plan_match=false;
#endif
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
#if MOS_DISPATCH_HAS_PLAN
 ret=strata_native_ram(NULL,MOS_DISPATCH_PLAN_ALLOCATION,MOS_DISPATCH_PLAN_OFFSET,MOS_DISPATCH_PLAN_BYTES,&plan_bytes);if(ret)goto out;
 ret=strata_native_ram(NULL,MOS_DISPATCH_FLAG_A_ALLOCATION,MOS_DISPATCH_FLAG_A_OFFSET,4,&flag_a);if(ret)goto out;
 ret=strata_native_ram(NULL,MOS_DISPATCH_FLAG_B_ALLOCATION,MOS_DISPATCH_FLAG_B_OFFSET,4,&flag_b);if(ret)goto out;
 memset((void *)plan_bytes,0,MOS_DISPATCH_PLAN_BYTES);
 flags.a=(volatile u32 *)flag_a;flags.b=(volatile u32 *)flag_b;flags.want=48;
 WRITE_ONCE(*flags.a,0);WRITE_ONCE(*flags.b,0);
 mos_dispatch_plan_bind(&plan,(void *)plan_bytes);plan.owner=&flags;
 plan.publish=strata_dispatch_plan_publish;plan.fetch_complete=strata_dispatch_plan_fetch_complete;
 ret=mos_strata_dispatch_kernel_plan(owner,MOS_DISPATCH_LAYER,activation,ids,MOS_DISPATCH_TOKENS,10,output,&plan);
 plan_match=mos_dispatch_plan_matches(plan_bytes) && READ_ONCE(*flags.a)==48 && READ_ONCE(*flags.b)==48;
 if(!ret && !plan_match)ret=-EILSEQ;
#else
 ret=mos_strata_dispatch_kernel_run(owner,MOS_DISPATCH_LAYER,activation,ids,MOS_DISPATCH_TOKENS,10,output);
#endif
 if(ret)goto out;
 crc=crc32_le(~0U,output,MOS_DISPATCH_OUTPUT_BYTES)^~0U;
 if(crc!=MOS_DISPATCH_OUTPUT_CRC)ret=-EILSEQ;
out:
 mos_strata_dispatch_kernel_stop(owner);mos_strata_tier_unbind(&instance);
 kvfree(output);kvfree(residency);
 pr_info("STRATA_NATIVE_DISPATCH result=%d layer=%u activation_rows=%u top=10 crc=%08x expected=%08x cpl=0 mm=none context_alive=1 gpu_plan=%u no_gpu_submission=1 no_tcp=1 no_token_gate=1\n",ret,MOS_DISPATCH_LAYER,MOS_DISPATCH_TOKENS,crc,MOS_DISPATCH_OUTPUT_CRC,MOS_DISPATCH_HAS_PLAN);
 return ret?NV_ERR_INVALID_DATA:NV_OK;
}
