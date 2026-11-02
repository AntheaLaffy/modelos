"""Build the stock L1 recorder/reference around the shared batch host protocol."""
import argparse,hashlib,json,shutil,subprocess
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('name');p.add_argument('--policy',type=int,default=0);p.add_argument('--max-batch',type=int,default=16);p.add_argument('--shapes',type=int,default=4);p.add_argument('--pool-pages',type=int,default=32768);a=p.parse_args()
repo=Path(__file__).resolve().parents[2];base=Path('/workspaces/megakernel/batch');out=base/a.name
ref=json.loads((base/'reference.json').read_text());cases=ref['cases']
header='struct db_case {unsigned inputs,outputs;const unsigned *input,*output;};\n'
for i,c in enumerate(cases):
 for name in ('input','output'):header+=f'static const unsigned db_{name}_{i}[]={{'+','.join(map(str,c[name+'_ids']))+'};\n'
header+='static const struct db_case db_cases[]={'+','.join('{'+f'{len(c["input_ids"])},{len(c["output_ids"])},db_input_{i},db_output_{i}'+'}'for i,c in enumerate(cases))+'};\n'
(out/'batch-golden.h').write_text(header)
(out/'batch-run.h').write_text(f'#define DB_POOL {a.pool_pages}\n#define DB_POLICY {a.policy}\n#define DB_MAX_BATCH {a.max_batch}\n#define DB_SHAPES {a.shapes}\n')
subprocess.run(['python3',str(repo/'serve/megakernel/prepare-record.py'),'--build',str(out)],check=True)
s=(out/'reference.c').read_text()
s=s.replace('#include "launch-golden.h"','#include "batch-golden.h"\n#include "batch-protocol.h"')
s=s.replace('names[0]="qwen_dps_request"','names[0]="qwen_dps_batch"')
s=s.replace('cuMemHostAlloc(&host,65536,','cuMemHostAlloc(&host,DB_WORDS*4,').replace('memset(host,0,65536)','memset(host,0,DB_WORDS*4)')
s=s.replace('/workspaces/megakernel/qwen3-fp16.bin','/workspaces/megakernel/batch/qwen3-fp16-2048.bin')
model=json.loads((base/'model.json').read_text())
s=s.replace('st.st_size!=1192235008','st.st_size!='+str(model['bytes']))
s=s.replace('cuMemAlloc_v2(&state,64UL<<20)','cuMemAlloc_v2(&state,DB_SCRATCH)')
s=s.replace('state+0x3b10000,0,82','state+0x17000,0,2')
start=s.index(' if(qwen){\n  struct sample ');end=s.index('\n CHECK(p_cuGraphExecDestroy(executable))',start)
s=s[:start]+f''' if(qwen){{
  db_q=(volatile unsigned *)host;db_graph=executable;db_stream=stream;
  int status=db_suite(db_q,{a.policy},{a.max_batch},{a.shapes});
  if(status){{printf("DPS_BATCH_FAIL code=%d stage=%u iteration=%u produced=%u\\n",status,db_q[5],db_q[6],db_q[DB_HEADER+DB_PRODUCED]);return status;}}
  point("dps-request-complete");
 }}\n'''+s[end:]
marker='int main(void) {'
common='''
#include "batch-run.h"
static volatile unsigned *db_q;
static CUgraphExec db_graph;static CUstream db_stream;
#define DB_PRINT printf
#define DB_FORMAT snprintf
#define DB_CLOCK ticks
#define DB_PAUSE() __asm__ __volatile__("pause")
#define DB_START() do {int e=p_cuGraphLaunch(db_graph,db_stream);if(!timing)printf("GRAPH_CALL p_cuGraphLaunch(executable,stream) status=%d\\n",e);if(e)return 90;}while(0)
#define DB_WAIT() do {if(p_cuStreamSynchronize(db_stream))return 91;}while(0)
#include "batch-host.h"
'''
s=s.replace(marker,common+marker);(out/'reference.c').write_text(s)
for name in ('batch-host.h','batch-protocol.h'):shutil.copyfile(repo/'serve/megakernel'/name,out/name)
cuda=Path('/workspaces/build/perf/cuda/nvidia/cu13')
subprocess.run(['gcc','-O2','-Wall','-Wextra','-I'+str(cuda/'include'),'-I'+str(out),str(out/'reference.c'),'-ldl','-o',str(out/'root/launch-reference')],check=True)
subprocess.run(['bash','-c','find . -print0 | cpio --null -o -H newc 2>/dev/null | gzip -n -1 > ../init.cpio.gz'],cwd=out/'root',check=True)
paths=[out/'parallel.cubin',out/'root/launch-reference',out/'root/recorder.so',out/'init.cpio.gz']
(out/'SHA256SUMS').write_text(''.join(hashlib.file_digest(x.open('rb'),'sha256').hexdigest()+'  '+str(x)+'\n'for x in paths))
(out/'host-config.json').write_text(json.dumps(dict(policy=a.policy,max_batch=a.max_batch,shapes=a.shapes,pool_pages=a.pool_pages,scratch_bytes=0x10000000+2*28*a.pool_pages*8*128*2,model=model,source_sha256={name:hashlib.file_digest((out/name).open('rb'),'sha256').hexdigest()for name in ('reference.c','batch-golden.h','batch-host.h','batch-protocol.h','batch-run.h')}),indent=2)+'\n')
print('BATCH_STOCK_ROOT_READY',a.name,flush=True)
