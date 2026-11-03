#!/usr/bin/env python3
"""One-field QMD ablation over serve's cached VRAM plan, unchanged cubins.

Installs into an owned generated kernel tree only. Root invalidation remains
intact; dependent nodes may omit exactly one selected invalidate. No setting
is promoted until its full token gate passes. Zero is the unchanged control.
"""
import sys
from pathlib import Path
root=Path(sys.argv[1]);src=root/'linux/init/modelos_l1'
p=src/'production-submit.h';s=p.read_text()
assert 'core_skip_invalidate'not in s
s='''static unsigned core_skip_invalidate;
static int __init core_invalidate_arg(char *s){unsigned bit;if(kstrtouint(s,10,&bit))return 0;
 if(bit&&bit!=472&&bit!=473&&bit!=474&&bit!=475&&bit!=477)return 0;
 core_skip_invalidate=bit;return 1;}
__setup("modelos_core_skip_invalidate=",core_invalidate_arg);
'''+s
needle='  store(c,qmd_address(c,node)-command_gpu(c),q,sizeof(c->nodes[node].qmd));'
assert needle in s
s=s.replace(needle,'  if(root==0&&node>root&&core_skip_invalidate)field(q,core_skip_invalidate,core_skip_invalidate,0);\n'+needle)
p.write_text(s)
# Read PMUMON samples across the decode window using retained RM ownership.
# They are sampled programmed DRAM frequencies, not an effective-clock counter.
p=src/'replay.c';s=p.read_text();s=s.replace('#include "nvos.h"', '#include "nvos.h"\n#include "ctrl/ctrl2080/ctrl2080clk.h"')
marker='NV_STATUS modelos_l1_resources(nvidia_stack_t *stack,NvHandle client,NvHandle device,NvHandle sub)'
assert marker in s
probe='''static nvidia_stack_t *core_clock_stack;
static NvHandle core_clock_client,core_clock_sub;
static NV2080_CTRL_CLK_PMUMON_CLK_DOMAINS_GET_SAMPLES_PARAMS core_clock_samples;
void modelos_core_clock(unsigned begin);
void modelos_core_clock(unsigned begin){
 NV_STATUS status;if(!core_clock_stack)return;
 if(begin)memset(&core_clock_samples,0,sizeof(core_clock_samples));
 core_clock_samples.super.retrievalMode=NV2080_CTRL_PMUMON_RETRIEVAL_MODE_ALL_SAMPLES;
 status=modelos_rm_control(core_clock_stack,core_clock_client,core_clock_sub,
   NV2080_CTRL_CMD_CLK_PMUMON_CLK_DOMAINS_GET_SAMPLES,&core_clock_samples,sizeof(core_clock_samples));
 pr_info("CORE_CLOCK_WINDOW begin=%u status=0x%x count=%u\\n",begin,status,core_clock_samples.super.numSamples);
 if(!begin&&status==NV_OK)for(unsigned i=0;i<min_t(unsigned,core_clock_samples.super.numSamples,NV2080_CTRL_CLK_PMUMON_CLK_DOMAINS_SAMPLE_COUNT);i++){
  NV2080_CTRL_CLK_PMUMON_CLK_DOMAINS_SAMPLE *sample=&core_clock_samples.samples[i];
  pr_info("CORE_CLOCK_SAMPLE ptimer_ns=%llu dram_khz=%u gpc_khz=%u active_gpc_khz=%u\\n",sample->super.timestamp,sample->dramClkFreqKHz,sample->gpcClkFreqKHz,sample->activeGpcClkFreqKHz);
 }
}
'''
s=s.replace(marker,probe+marker).replace(' struct l1_context c={.stack=stack,.client=client,.device=device,.sub=sub};', ' core_clock_stack=stack;core_clock_client=client;core_clock_sub=sub;\n struct l1_context c={.stack=stack,.client=client,.device=device,.sub=sub};')
p.write_text(s)
p=src/'production-engine.h';s=p.read_text();s='extern void modelos_core_clock(unsigned begin);\nstatic bool core_clock_active,core_clock_collected;\n'+s
s=s.replace(' struct executor *c=production_service;u64 start=ktime_get_ns();', ' if(!prefill&&!core_clock_active&&!core_clock_collected){modelos_core_clock(1);core_clock_active=true;}\n struct executor *c=production_service;u64 start=ktime_get_ns();')
s=s.replace(' production_owner=0;return 0;', ' if(core_clock_active){modelos_core_clock(0);core_clock_active=false;core_clock_collected=true;}\n production_owner=0;return 0;')
p.write_text(s)
print('CORE_LAUNCH_CONTROL_INSTALLED',root)
