#!/usr/bin/env python3
"""Install a selectable native launch path into an owned serving tree."""
import json,re,sys
from pathlib import Path
root=Path(sys.argv[1]);here=Path(__file__).resolve().parent;src=root/'linux/init/modelos_l1'
def replace(path,text):
 tmp=path.with_suffix(path.suffix+'.launch-new');tmp.write_text(text);tmp.replace(path)
p=src/'launch.c';s=p.read_text();start=s.index('static NvU32 submit(');end=s.index('static NV_STATUS smoke(',start)
binding=json.loads((root/'binding.json').read_text());offset=(binding['module_bytes']+0x100000+0x1fffff)&~0x1fffff
assert offset+0x1000000<0x10000000
s=s.replace('c->r->host.gpu:c->r->local.gpu;',f'c->r->host.gpu:c->r->local.gpu+{offset}ULL;')
s=s.replace('(void __iomem *)c->r->local.cpu+off,p,n)',f'(void __iomem *)c->r->local.cpu+{offset}ULL+off,p,n)')
start=s.index('static NvU32 submit(');end=s.index('static NV_STATUS smoke(',start)
s=s[:start]+'#include "production-submit.h"\n'+s[end:];s=s.replace('64+6*ARRAY_SIZE(graph_nodes)','64+12*ARRAY_SIZE(graph_nodes)');replace(p,s)
replace(src/'production-submit.h',(here/'submit.h').read_text())
p=src/'production-engine.h';s=p.read_text();s=re.sub(r'memcpy\(\(char \*\)c->r->host.cpu\+(0x[0-9a-f]+),arguments_(\d+),sizeof\(arguments_\2\)\);',r'store(c,\1,arguments_\2,sizeof(arguments_\2));',s); s=s.replace('u64 duration=ktime_get_ns()-start;', 'u64 duration=ktime_get_ns()-start;launch_account(c,root,start,submitted,start+duration);')
s=s.replace('u64 duration=ktime_get_ns()-begin;', 'u64 duration=ktime_get_ns()-begin;launch_account(c,root,begin,submitted,begin+duration);')
s=s.replace(' struct executor *c=production_service;production_service=NULL;', ' launch_report(production_service);\n struct executor *c=production_service;production_service=NULL;');replace(p,s)
# Operand metadata can use its witnessed device allocation rather than the
# mapped-system alias. This changes placement only, never instruction bytes.
batch=binding['batch_size'];snapshot=json.loads((Path(binding['snapshot'])/'schedule.json').read_text())
regions=[]
for host,old,size in [(0xf00000,snapshot['metadata_gpu'],snapshot.get('metadata_bytes',32)),(0xf80000 if batch>1 else 0xf01000,snapshot['prefill_metadata_gpu'],snapshot['prefill_metadata_bytes'])]:
    allocation=next(a for a in snapshot['allocations'] if a['gpu']<=old and old+size<=a['gpu']+a['bytes'])
    regions.append((host,0x40000000+allocation['blob_offset']+old-allocation['gpu'],size))
p=src/'production-submit.h';s=p.read_text();prefix='''static bool device_metadata,copy_metadata;
static u64 metadata_io_ns;
static int __init metadata_arg(char *s){copy_metadata=!strcmp(s,"copy");device_metadata=copy_metadata||!strcmp(s,"vram");return 1;}
__setup("modelos_metadata=",metadata_arg);
static const struct {unsigned host;NvU64 device;unsigned bytes;} metadata_regions[]={
'''+','.join('{%d,%dULL,%d}'%x for x in regions)+'''};
static void metadata_store(struct executor *c,unsigned host,const void *data,unsigned bytes){
 u64 begin=ktime_get_ns();
 if(!device_metadata||copy_metadata)memcpy((char *)c->r->host.cpu+host,data,bytes);
 else for(unsigned i=0;i<ARRAY_SIZE(metadata_regions);i++)if(host==metadata_regions[i].host){
  BUG_ON(bytes>metadata_regions[i].bytes);memcpy_toio((char __iomem *)c->r->local.cpu+metadata_regions[i].device,data,bytes);break;
 }
 metadata_io_ns+=ktime_get_ns()-begin;
}
static NvU64 metadata_token(struct executor *c,unsigned row){
 u64 begin=ktime_get_ns();NvU64 value=device_metadata?readq((char __iomem *)c->r->local.cpu+metadata_regions[0].device+row*8):READ_ONCE(*(NvU64 *)((char *)c->r->host.cpu+metadata_regions[0].host+row*8));
 metadata_io_ns+=ktime_get_ns()-begin;return value;
}
'''
shared=snapshot.get('shared_kv',False)
frames=[]
for name,index in binding['frames'].items():
 if name=='decode':frames.append((index,batch,1))
 elif (m:=re.fullmatch(r'decode_(\d+)',name)):frames.append((index,int(m[1]),1))
 elif (m:=re.fullmatch(r'prefill_(\d+)_p0',name)):frames.append((index,int(m[1])//128,0))
prefix+='struct production_frame {unsigned root,bucket,decode;};\nstatic const struct production_frame production_frames[]={'+','.join('{%d,%d,%d}'%r for r in frames)+'};\n'
prefix+="""static bool production_is_decode(unsigned root){for(unsigned i=0;i<ARRAY_SIZE(production_frames);i++)if(production_frames[i].root==root)return production_frames[i].decode;return false;}
static const struct production_frame *production_choose(unsigned phase,unsigned count){const struct production_frame *best=NULL;for(unsigned i=0;i<ARRAY_SIZE(production_frames);i++){const struct production_frame *p=&production_frames[i];if(p->decode==phase&&p->bucket>=count&&(!best||p->bucket<best->bucket))best=p;}return best;}
"""
prefix+='static unsigned production_preference(unsigned root){'+('for(unsigned i=0;i<ARRAY_SIZE(production_frames);i++)if(production_frames[i].root==root&&production_frames[i].decode&&production_frames[i].bucket==1)return 9;' if shared else '')+'return %d;}\n'%(9 if batch==1 else 26)
prefix+='static unsigned production_split_node(unsigned root){return '+('~0U;' if shared else 'root==0?1:~0U;')+'}\n'
copy_node=next(i for i,n in enumerate(snapshot['nodes']) if n['label']=='sampling/reset')
decode_bytes=min(regions[0][2],snapshot['metadata_layout']['indices']+batch*256*8) if batch>1 else regions[0][2]
# Mixed sequence lengths change SGLang's collective split heuristic. Preserve
# each Request's qualified uniform-bucket partition instead of its neighbours'.
host_splits=batch==16 and binding.get('admission')=='continuous'
split_node=0;split_offset=0;split_device=0;split_table=[]
if host_splits:
 from split_plan import uniform
 if shared:
  split_node=-1;gpu=snapshot['split_gpu'];cores=snapshot['split_policy']['cores'];cap=snapshot['split_policy']['cap']
 else:
  split_node,node=next((i,n)for i,n in enumerate(snapshot['nodes'])if n['label']=='kv_splits')
  scalar=lambda i:int.from_bytes(bytes.fromhex(node['parameters'][i]['hex']),'little')
  assert [scalar(i)for i in [2,3,4]]==[batch,16,8]
  gpu=scalar(0);cores=scalar(6);cap=scalar(5)
 allocation=next(a for a in snapshot['allocations']if a['gpu']<=gpu and gpu+batch*4<=a['gpu']+a['bytes'])
 split_device=0x40000000+allocation['blob_offset']+gpu-allocation['gpu']
 split_offset=decode_bytes;decode_bytes+=batch*4
 assert decode_bytes<=regions[0][2]
 split_table=[uniform(length,batch,cores,cap)for length in range(257)]
prefix+='#define PRODUCTION_SPLIT_WORDS %d\n'%(batch//2)
prefix+='#define PRODUCTION_HOST_SPLITS %d\n#define PRODUCTION_SPLIT_NODE %d\n#define PRODUCTION_SPLIT_OFFSET %d\n#define PRODUCTION_SPLIT_DEVICE %dULL\n'%(host_splits,split_node,split_offset,split_device)
if host_splits:prefix+='static const unsigned char request_kv_splits[]={'+','.join(map(str,split_table))+'};\n'

prefix+='#define PRODUCTION_FRAME_COUNT %d\n'%len(binding['frames'])
prefix+='#define COMMAND_OFFSET %dULL\n#define METADATA_COPY_NODE %d\n#define METADATA_DECODE_BYTES %d\n#define PRODUCTION_SM_PREFERENCE %dU\n'%(offset,copy_node,decode_bytes,9 if batch==1 else 26)+(here/'metadata-copy.h').read_text()
replace(p,prefix+s)
fixes=[];header=(root/'native/init/modelos_l1/l1-launch.h').read_text()
import struct
for m in re.finditer(r'static const unsigned char arguments_(\d+)\[\]=\{([^}]*)\};',header):
    node=int(m[1]);data=bytes(map(int,m[2].split(',')))
    for at in range(0,len(data)-7,4):
        value=struct.unpack_from('<Q',data,at)[0]
        for host,device,size in regions:
            if 0x4000000+host<=value<0x4000000+host+size:
                fixes.append(' {NvU64 address=c->r->local.gpu+%dULL;store(c,0x%x,&address,8);}'%(device+value-0x4000000-host,0x400000+node*0x800+0x380+at))
p=src/'production-engine.h';s=p.read_text()
if host_splits and not shared:
 needle='put32(decode_metadata,PRODUCTION_META_LENGTHS+row*4,length);'
 assert needle in s
 s=s.replace(needle,needle+'\n   BUG_ON(length>=ARRAY_SIZE(request_kv_splits));put32(decode_metadata,PRODUCTION_SPLIT_OFFSET+row*4,request_kv_splits[length]);')
 s=s.replace('PRODUCTION_META_INDICES+cursor*8);root=0;', 'METADATA_DECODE_BYTES);root=0;')
prefix='static void production_metadata_bind(struct executor *c){if(!device_metadata)return;\n'+'\n'.join(fixes)+'\nwmb();}\n'
s=re.sub(r'memcpy\(\(char \*\)(c|production_service)->r->host.cpu\+(0xf00000|0xf01000|0xf80000),([^;]+)\);',r'metadata_store(\1,\2,\3);',s)
s=s.replace('READ_ONCE(*(NvU64 *)((char *)c->r->host.cpu+0xf00000))','metadata_token(c,0)')
s=s.replace('READ_ONCE(*(NvU64 *)((char *)c->r->host.cpu+0xf00000+PRODUCTION_META_IDS+row*8))','metadata_token(c,row)')
s=s.replace('READ_ONCE(*(NvU64 *)((char *)c->r->host.cpu+0xf00000+PRODUCTION_META_IDS+(phase?row:work[row].handle.slot)*8))','metadata_token(c,phase?row:work[row].handle.slot)')
s=s.replace(' launch_report(production_service);',' pr_info("METADATA_IO device=%u ns=%llu\\n",device_metadata,metadata_io_ns);\n launch_report(production_service);')
replace(p,prefix+s)
p=src/'launch.c';s=p.read_text().replace('production_arguments(c);','production_arguments(c);production_metadata_bind(c);');replace(p,s)
