#!/usr/bin/env python3
"""Private source-only timing instrumentation of the current L1 TCP service.

Never edits another lane's source/build. The existing persistent cubin already
writes GPU globaltimer start/end at queue[12:16]; no GPU code changes are needed.
"""
import difflib
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

base=Path('/tmp/modelos-perf');src=base/'native-linux';nv=base/'native-nvidia';out=base/'native-build'
repo=Path('/workspaces/repository')
origin=Path('/workspaces/src/linux-serve');nv_origin=Path('/workspaces/src/nvidia-modelos')
pin=subprocess.check_output(['git','-C',str(origin),'rev-parse','c165dd7b0'],text=True).strip()
nvpin=subprocess.check_output(['git','-C',str(nv_origin),'rev-parse','HEAD'],text=True).strip()
for tree,source,revision in [(src,origin,pin),(nv,nv_origin,nvpin)]:
    tree.mkdir(parents=True,exist_ok=False)
    producer=subprocess.Popen(['git','-C',str(source),'archive',revision],stdout=subprocess.PIPE)
    subprocess.run(['tar','-x','-C',str(tree)],stdin=producer.stdout,check=True)
    producer.stdout.close();assert producer.wait()==0
(src/'drivers/modelos-nvidia').symlink_to(nv/'kernel-open',target_is_directory=True)
patch=[]
def edit(relative,changes):
    p=src/relative;before=p.read_text();after=before
    for old,new in changes:
        assert after.count(old)==1,(relative,old,after.count(old))
        after=after.replace(old,new,1)
    p.write_text(after)
    patch.extend(difflib.unified_diff(before.splitlines(True),after.splitlines(True),fromfile='a/'+relative,tofile='b/'+relative))

edit('init/modelos_l1/replay.c',[
 (' if(IS_ENABLED(CONFIG_MODELOS_L1_LAUNCH))c->resources[L1_HOST_BYTES].value=0x100000;', '#ifdef CONFIG_MODELOS_L1_LAUNCH\n c->resources[L1_HOST_BYTES].value=0x100000;\n#endif'),
 ('static struct {\n struct l1_memory state;', '''struct perf_step {u64 cpu_begin,cpu_submit,cpu_done,gpu_begin,gpu_end;u32 request,position,worker;};
static struct perf_step perf_steps[4][4096];
static unsigned perf_counts[4];
static struct {
 struct l1_memory state;'''),
 (' NvU32 *q,serial;u64 deadline;',' NvU32 *q,serial;u64 deadline,perf_begin=ktime_get_ns(),perf_submit;'),
 (' while(READ_ONCE(q[1])!=serial&&ktime_get_ns()<deadline)usleep_range(50,100);',' perf_submit=ktime_get_ns();\n while(READ_ONCE(q[1])!=serial&&ktime_get_ns()<deadline)usleep_range(50,100);'),
 (' *result=READ_ONCE(q[4]);\n if(serial==1)', ''' *result=READ_ONCE(q[4]);
 if(perf_counts[worker]<4096) {
  struct perf_step *p=&perf_steps[worker][perf_counts[worker]++];
  p->cpu_done=ktime_get_ns();p->cpu_begin=perf_begin;p->cpu_submit=perf_submit;
  p->gpu_begin=READ_ONCE(*(NvU64 *)(q+12));p->gpu_end=READ_ONCE(*(NvU64 *)(q+14));
  p->request=request;p->position=position;p->worker=worker;
 }
 if(serial==1)'''),
 (' return modelos_l1_release_held();\n}', ''' for(i=0;i<4;i++) {
  unsigned j;
  for(j=0;j<perf_counts[i];j++) {
   struct perf_step *p=&perf_steps[i][j];
   pr_info("PERF_NATIVE_STEP id=%u pos=%u worker=%u cpu_begin=%llu cpu_submit=%llu cpu_done=%llu gpu_begin=%llu gpu_end=%llu\\n",p->request,p->position,p->worker,p->cpu_begin,p->cpu_submit,p->cpu_done,p->gpu_begin,p->gpu_end);
  }
 }
 return modelos_l1_release_held();
}''')])
edit('init/modelos_serve/serve_core.c',[
 ('\tu64 bytes;','\tu64 bytes;\n\tu64 perf_ready,perf_wait,perf_send,perf_alloc;'),
 ('\t\t\td->state = BUSY;','\t\t\td->perf_wait += ktime_get_ns()-d->perf_ready;\n\t\t\td->state = BUSY;'),
 ('\tframe(sock, OUT_DONE, d->id, reason);', '\tpr_info("PERF_NATIVE_DOMAIN id=%u ready_wait_ns=%llu token_send_ns=%llu alloc_ns=%llu steps=%u generated=%u\\n",d->id,d->perf_wait,d->perf_send,d->perf_alloc,d->pos,d->generated);\n\tframe(sock, OUT_DONE, d->id, reason);'),
 ('\t\tbool emit;','\t\tbool emit;\n\t\tu64 perf_send;'),
 ('\t\t\tif (frame(d->sock, OUT_TOKEN, d->id, next)) {','\t\t\tperf_send=ktime_get_ns();\n\t\t\tif (frame(d->sock, OUT_TOKEN, d->id, next)) {'),
 ('\t\td->pos++;','\t\tif(emit)d->perf_send+=ktime_get_ns()-perf_send;\n\t\td->pos++;'),
 ('\t\td->state = READY;','\t\td->perf_ready=ktime_get_ns();\n\t\td->state = READY;'),
 ('\td = kzalloc(sizeof(*d), GFP_KERNEL);','\t{u64 perf_alloc=ktime_get_ns();\n\td = kzalloc(sizeof(*d), GFP_KERNEL);\n\tif(d)d->perf_alloc=ktime_get_ns()-perf_alloc;}'),
 ('\td->state = READY;\n\tactive++;','\td->perf_ready=ktime_get_ns();\n\td->state = READY;\n\tactive++;')])
out.mkdir(exist_ok=False)
accepted=Path('/workspaces/build/gpu-serve/l1-tcp-reproduce')
shutil.copyfile(accepted/'.config',out/'.config')
(out/'init/modelos_l1').mkdir(parents=True)
for name in ('l1-golden.h','l1-image.h','l1-plan.h'):
    shutil.copyfile(accepted/'init/modelos_l1'/name,out/'init/modelos_l1'/name)
patchfile=base/'native-timing.patch';patchfile.write_text(''.join(patch))
receipt={'linux_commit':pin,'nvidia_commit':nvpin,'timing_patch_sha256':hashlib.sha256(patchfile.read_bytes()).hexdigest(),
         'copied_payload_headers':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (out/'init/modelos_l1').iterdir()},
         'source':'Committed fork archive plus timing patch and a compile-only guard for the disabled graph branch with retained TCP headers; no arithmetic, scheduler policy, admission limits, protocol or GPU cubin change',
         'configuration_origin':str(accepted/'.config')}
(base/'native-source.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt),flush=True)
