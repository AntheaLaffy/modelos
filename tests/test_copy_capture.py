"""CPU contract for the actual native copy-channel producer; no GPU execution."""
from pathlib import Path
import subprocess
import tempfile
import unittest


class CopyChannels(unittest.TestCase):
    def test_two_copy_tsgs_require_distinct_runlists_and_owned_queues(self):
        source = (Path(__file__).resolve().parents[1]/'kernels/capture/replay.h').read_text()
        body = source[source.index('#define COPY_ENGINES'):source.index('static int capture_copy_record(')]
        body += source[source.index('static int capture_copy_record(', source.index('/* Both copy contexts')):]
        body += source[source.index('static int capture_compute_schedule('):source.index('static int capture_second_token(')]
        prefix = r'''
#include <assert.h>
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <errno.h>
typedef uint64_t u64; typedef uint32_t u32; typedef unsigned char u8;
typedef u32 NvHandle; typedef u32 NvU32;
#define ARRAY_SIZE(x) (sizeof(x)/sizeof((x)[0]))
#define U32_MAX UINT32_MAX
#define READ_ONCE(x) (x)
#define pr_info(...) ((void)0)
#define RM_TRY(n,x) do {ret=(x);if(ret)goto fail;} while(0)
#define ARENA_VA 0x40000000ULL
#define ARENA_SIZE 65536
#define PAGE_SIZE 4096
#define FIFO_ENTRIES 1024
#define USERD_OFF 8192
#define NV2080_ENGINE_TYPE_COPY(x) (0x100+(x))
#define KEPLER_CHANNEL_GROUP_A 1
#define MODELOS_BLACKWELL_GPFIFO 2
#define NVA06C_CTRL_CMD_GPFIFO_SCHEDULE 3
#define NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN 4
#define NV_TRUE 1
struct modelos_mem {NvHandle handle;u64 va,size;void *cpu;};
struct modelos_nv {u32 vaspace,device,subindex,copy_class,client,subdevice,group,channel;void *stack;};
typedef struct {u32 hVASpace,engineType;} NV_CHANNEL_GROUP_ALLOCATION_PARAMETERS;
typedef struct {u32 hObjectError,hObjectBuffer;u64 gpFifoOffset;u32 gpFifoEntries,hUserdMemory[1];u64 userdOffset[1];u32 engineType;} NV_CHANNELGPFIFO_ALLOCATION_PARAMETERS;
typedef struct {u32 bEnable;} NVA06C_CTRL_GPFIFO_SCHEDULE_PARAMS;
typedef struct {u32 workSubmitToken;} NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN_PARAMS;
typedef struct {u32 GPPut;} AmpereAControlGPFifo;
#include "serve/hw/m3/native-context.h"
typedef struct {u32 flags,schedPolicy;} NV2080_CTRL_FIFO_RUNLIST_SET_SCHED_POLICY_PARAMS;
typedef struct {u32 tsgInterleaveLevel;} NVA06C_CTRL_INTERLEAVE_LEVEL_PARAMS;
typedef struct {u32 flags,hChannel,gfxpPreemptMode,cilpPreemptMode;} NV2080_CTRL_GR_SET_CTXSW_PREEMPTION_MODE_PARAMS;
#define NV2080_CTRL_FIFO_RUNLIST_SCHED_POLICY_CHANNEL_INTERLEAVED 1
#define NV2080_CTRL_CMD_FIFO_RUNLIST_SET_SCHED_POLICY 5
#define NVA06C_CTRL_INTERLEAVE_LEVEL_HIGH 2
#define NVA06C_CTRL_INTERLEAVE_LEVEL_LOW 0
#define NV2080_CTRL_GR_SET_CTXSW_PREEMPTION_MODE_FLAGS_CILP_SET 1
#define NV2080_CTRL_SET_CTXSW_PREEMPTION_MODE_COMPUTE_CTA 1
#define NVA06C_CTRL_CMD_SET_INTERLEAVE_LEVEL 6
#define NV2080_CTRL_CMD_GR_SET_CTXSW_PREEMPTION_MODE 7
#define NVA06C_CTRL_CMD_GET_INTERLEAVE_LEVEL 8
static struct {u32 token,group,channel;} second={0x40000003,11,21};
static u32 priority[2],preemptions,deny_preempt;
static u8 pages[4][65536];
static unsigned allocations,memories,tokens,records,fail_alloc,duplicate;
static u32 engines[4];static struct m3_native_context saved[2];
static int alloc(struct modelos_nv*c,u32 parent,u32*h,u32 cls,void*a,unsigned n){
 (void)c;(void)parent;(void)n;allocations++;if(allocations==fail_alloc)return -EIO;
 *h=allocations;if(cls==1)engines[(allocations-1)/3]=((NV_CHANNEL_GROUP_ALLOCATION_PARAMETERS*)a)->engineType;
 if(cls==2)assert(((NV_CHANNELGPFIFO_ALLOCATION_PARAMETERS*)a)->engineType==engines[(allocations-1)/3]);
 return 0;}
static int memory_create(struct modelos_nv*c,struct modelos_mem*m,u64 va,u64 size){
 (void)c;assert(memories<4);*m=(struct modelos_mem){100+memories,va,size,pages[memories]};memories++;return 0;}
static int modelos_rm_control(void*s,u32 c,u32 h,u32 op,void*a,unsigned n){
 (void)s;(void)c;(void)n;
 if(op==5)assert(((NV2080_CTRL_FIFO_RUNLIST_SET_SCHED_POLICY_PARAMS*)a)->schedPolicy==1);
 if(op==6){assert(h>=10&&h<=11);priority[h-10]=((NVA06C_CTRL_INTERLEAVE_LEVEL_PARAMS*)a)->tsgInterleaveLevel;}
 if(op==7){NV2080_CTRL_GR_SET_CTXSW_PREEMPTION_MODE_PARAMS*p=a;assert(p->flags==1&&p->hChannel>=20&&p->hChannel<=21&&p->cilpPreemptMode==1);preemptions++;if(deny_preempt)return -EIO;}
 if(op==8){assert(h>=10&&h<=11);((NVA06C_CTRL_INTERLEAVE_LEVEL_PARAMS*)a)->tsgInterleaveLevel=priority[h-10];}
 if(op==4){((NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN_PARAMS*)a)->workSubmitToken=0x400d0003+(duplicate?0:tokens*0x10001);tokens++;}return 0;}
static int capture_fault_record(struct modelos_nv*c,u32 channel,int replay){assert(c&&channel&&!replay);return 0;}
static u64 second_physical(void*p){return (uintptr_t)p;}
static void l2_record(unsigned k,u64 a,const void*p,unsigned n){assert(k==42&&!a&&n==sizeof(saved[0])&&records<2);saved[records++]=*(const struct m3_native_context*)p;}
'''
        runtime = Path(__file__).resolve().parents[1]/'os/platform/restore.c'
        runtime = runtime.read_text()
        body += '\n#define NATIVE_COMPUTE_CHANNELS 2U\nstatic int native_context_ready=1;\nstatic u32 native_context_count=4;\nstatic int native_channel_held[4];\n'
        body += runtime[runtime.index('u32 m3_native_copy_channel('):runtime.index('static void state_prepare_counters(')]
        main = r''' 
int main(void){struct modelos_nv c={.copy_class=9,.group=10,.channel=20};struct m3_native_context first={.version=2};
 assert(!capture_compute_schedule(&c));assert(preemptions==2&&priority[0]==0&&priority[1]==2);
 deny_preempt=1;assert(capture_compute_schedule(&c)==-EIO);deny_preempt=0;
 assert(m3_native_copy_channel()==2);native_channel_held[2]=1;
 assert(m3_native_copy_channel()==3);native_channel_held[3]=1;
 assert(m3_native_copy_channel()==~0U);native_channel_held[2]=0;
 assert(m3_native_copy_channel()==2);
 assert(!capture_copy_objects(&c));assert(allocations==6&&memories==4);
 assert(engines[0]==0x104&&engines[1]==0x105);
 assert(!capture_copy_token(&c));assert(!capture_copy_record(&c,&first));assert(records==2);
 assert(!saved[0].compute_class&&!saved[1].compute_class&&saved[0].token!=saved[1].token);
 assert(saved[0].arena_va+2*ARENA_SIZE==saved[1].arena_va);
 assert(saved[0].arena_pages[0]!=saved[1].arena_pages[0]);
 tokens=0;duplicate=1;assert(capture_copy_token(&c)==-EINVAL);
 allocations=memories=0;fail_alloc=4;assert(capture_copy_objects(&c)==-EIO);
 return 0;}
'''
        with tempfile.TemporaryDirectory() as folder:
            folder=Path(folder);(folder/'linux').mkdir();(folder/'linux/types.h').write_text('')
            (folder/'test.c').write_text(prefix+body+main)
            repo=Path(__file__).resolve().parents[1]
            subprocess.run(['cc','-std=gnu11','-Wall','-Werror','-I',str(folder),'-I',str(repo),str(folder/'test.c'),'-o',str(folder/'test')],check=True)
            subprocess.run([str(folder/'test')],check=True)


if __name__ == '__main__':
    unittest.main()
