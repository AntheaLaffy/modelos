#!/usr/bin/env python3
"""Retain the RM lifetime for the private Strata TCP build; no base-tree edits."""
import argparse
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__);p.add_argument('kernel',type=Path);p.add_argument('--tcp',action='store_true');a=p.parse_args()
root=a.kernel.resolve();assert root.is_relative_to('/workspaces/build/core-strata')
def write(p,s):
 t=p.with_suffix(p.suffix+'.strata-new');t.write_text(s);t.replace(p)
p=root/'init/Kconfig';s=p.read_text()
if 'config MODELOS_STRATA_TCP' not in s:write(p,s+'\nconfig MODELOS_STRATA_TCP\n\tbool "Native Strata token transport"\n\tdepends on MODELOS_STRATA_PLE && INET && VIRTIO_NET\n')
base=Path('/workspaces/kernels/linux');p=root/'init/modelos_l1/probe.c';s=(base/'init/modelos_l1/probe.c').read_text()
if a.tcp:
 anchor='static int __init modelos_l1_probe(void)';assert s.count(anchor)==1
 hook='''extern bool modelos_strata_tcp_active(void);
static struct {nvidia_stack_t *stack;NvHandle client;NvU32 gpuid;bool held;} strata_hold;
int modelos_strata_release_held(void)
{
 if(!strata_hold.held)return -ENODEV;
 NV_STATUS status=modelos_rm_free(strata_hold.stack,strata_hold.client,strata_hold.client);
 pr_info("STRATA_RM_FREE status=0x%08x tcp_drain=1\\n",status);
 if(status!=NV_OK)return -EIO;
 nvidia_dev_put(strata_hold.gpuid,strata_hold.stack,NV_FALSE);
 nv_kmem_cache_free_stack(strata_hold.stack);strata_hold.held=false;return 0;
}
'''
 s=s.replace(anchor,hook+anchor)
 anchor='    CALL("replay-resources",modelos_l1_resources(stack,client,device,subdevice));';assert s.count(anchor)==1
 s=s.replace(anchor,anchor+'''
    if(modelos_strata_tcp_active()) {
        strata_hold.stack=stack;strata_hold.client=client;strata_hold.gpuid=ids[0];strata_hold.held=true;
        pr_info("STRATA_RM_TCP_HANDOFF retained=1 no_userspace=1\\n");return 0;
    }''')
write(p,s)
p=root/'init/modelos.c';s=(base/'init/modelos.c').read_text()
if a.tcp:
 anchor='\twhile (!kthread_should_stop()) {';assert s.count(anchor)==1
 # First is the idle synthetic worker. Production expert workers have their
 # own pinned kernel threads; do not start artificial CPU load beside them.
 s=s.replace(anchor,'\twhile (!kthread_should_stop())schedule_timeout_interruptible(HZ);\n\treturn 0;\n'+anchor,1)
write(p,s)
