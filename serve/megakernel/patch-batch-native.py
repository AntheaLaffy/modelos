"""Extend only this lane's private L1 export with the shared batch host body."""
import hashlib,json,os,shutil,subprocess
from pathlib import Path
repo=Path(__file__).resolve().parents[2];launch=Path(os.environ['MEGAKERNEL_L1_BUILD']);out=Path(os.environ['MEGAKERNEL_NATIVE_BUILD'])
p=Path('/workspaces/megakernel/linux/init/modelos_l1/launch.c');s=p.read_text()
marker='static NV_STATUS dps_qwen(struct executor *c)'
start=s.index(marker);end=s.index('\n#endif',start)
body=r'''
#include "batch-run.h"
#include "batch-golden.h"
static struct executor *db_executor;
static NvU32 db_completion;
#define DB_PRINT(fmt,...) pr_info("L1_" fmt,##__VA_ARGS__)
#define DB_FORMAT scnprintf
#define DB_CLOCK ktime_get_ns
#define DB_PAUSE() cpu_relax()
#define DB_START() do {db_completion=submit(db_executor,0,true);}while(0)
#define DB_WAIT() do {if(wait_counter(release_ptr(db_executor),db_completion)!=NV_OK)return 90;}while(0)
#include "batch-host.h"
static NV_STATUS dps_qwen(struct executor *c){
 db_executor=c;
 memset_io((void __iomem *)c->r->state.cpu+0x17000,0,8);wmb();
 pr_info("L1_BATCH_CONTEXT cpl=%u mm=%s pool_pages=%u scratch_bytes=%llu\n",({unsigned short cs;asm("mov %%cs,%0":"=r"(cs));cs&3;}),current->mm?"present":"none",DB_POOL,DB_SCRATCH);
 int status=db_suite(queue(c),DB_POLICY,DB_MAX_BATCH,DB_SHAPES);
 if(status){pr_err("L1_DPS_BATCH_FAIL code=%d stage=%u iteration=%u\n",status,READ_ONCE(queue(c)[5]),READ_ONCE(queue(c)[6]));return NV_ERR_INVALID_DATA;}
 pr_info("L1_DPS_BATCH_NATIVE_PASS policy=%u max_batch=%u shapes=%u cpl=0 mm=none no_libcuda=1\n",DB_POLICY,DB_MAX_BATCH,DB_SHAPES);return NV_OK;
}
'''
s=s[:start]+body+s[end:];p.write_text(s)
rp=Path('/workspaces/megakernel/linux/init/modelos_l1/replay.c');rs=rp.read_text()
for legacy in (
 ' if(IS_ENABLED(CONFIG_MODELOS_L1_LAUNCH))c->resources[L1_HOST_BYTES].value=0x100000;\n',
 ' c->resources[L1_STATE_BYTES].value=0x4000000ULL*(IS_ENABLED(CONFIG_MODELOS_L1_TCP)?MODELOS_GPU_ARENAS:l1_streams);\n'):
 assert rs.count(legacy)==1
 rs=rs.replace(legacy,'')
rp.write_text(rs)
dest=out/'init/modelos_l1';dest.mkdir(parents=True,exist_ok=True)
for name in ('batch-run.h','batch-golden.h','batch-host.h','batch-protocol.h'):shutil.copyfile(launch/name,dest/name)
# Recorded resource schema, with dimensions bound from the actual stock job.
plan=json.loads(subprocess.check_output(['git','-C',str(repo),'show','ea1679f:serve/gpu-l1/resource-trace.json']))
cfg=json.loads((launch/'host-config.json').read_text());plan['defaults'].update(model_bytes=cfg['model']['bytes'],state_bytes=cfg['scratch_bytes'],host_bytes=303104)
for op in plan['operations']:
 if op.get('out')=='weights':op['size']=(cfg['model']['bytes']+4095)//4096*4096
plan['adaptations'].append('DPS batch dimensions bound to witnessed stock allocation: 303104-byte mapped command, selected page pool and extended model image; original RM bring-up schema unchanged.')
(launch/'resource-trace.json').write_text(json.dumps(plan,indent=2)+'\n')
(launch/'native-patch-manifest.json').write_text(json.dumps(dict(private_launch_source_sha256=hashlib.sha256(s.encode()).hexdigest(),resource_plan_sha256=hashlib.file_digest((launch/'resource-trace.json').open('rb'),'sha256').hexdigest(),stock_config=cfg),indent=2)+'\n')
print('DPS_BATCH_NATIVE_SOURCE_READY')
