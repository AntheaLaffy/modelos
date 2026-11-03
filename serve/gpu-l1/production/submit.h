/* SPDX-License-Identifier: MIT */
/* Linear graph edges execute only after the predecessor grid completes.
 * QMD task-chasing supplies device ordering; only the final node publishes a
 * system-memory completion. Cubins, arguments and arithmetic stay unchanged. */
static unsigned launch_mode;
static bool launch_timestamps;
static int __init timestamps_arg(char *s){launch_timestamps=!strcmp(s,"1");return 1;}
__setup("modelos_launch_timestamps=",timestamps_arg);
static int __init launch_arg(char *s){launch_mode=!strcmp(s,"cached")?3:!strcmp(s,"chain")?1:!strcmp(s,"profile")?2:0;return 1;}
__setup("modelos_launch=",launch_arg);
#define NODE_TIMES 0xc00000
static struct {u64 submit,gpu,residual,bracket,gap;} launch_samples[128];
static unsigned launch_sample_count;
/* One Rust Instance owns the channel, with one fenced forward in flight.
 * Fixed completion payloads and immutable descriptors are safe only here. */
static bool channel_configured;
static bool ready_roots[ARRAY_SIZE(graph_nodes)];
static unsigned ready_words[ARRAY_SIZE(graph_nodes)];
static void gpu_stamp(NvU32 *push,unsigned *words,NvU64 addr,bool idle){
 unsigned n=*words;push[n++]=0x20050000|(0x5c/4);push[n++]=(NvU32)addr;push[n++]=addr>>32;push[n++]=0;push[n++]=0;
 push[n++]=1U|((NvU32)idle<<20)|(1U<<24)|(1U<<25);*words=n;
}
static NvU32 submit(struct executor *c,unsigned root,bool timestamp)
{
 NvU32 *push=compose_push,completion=launch_mode==3?1:++c->completion;NvU64 entry;unsigned words=0,slot=c->put&1023,end=compose_ends[root];
 bool is_chain=launch_mode==1||launch_mode==3,cached=launch_mode==3;
 BUG_ON(copy_metadata&&(!cached||c->system));
 BUG_ON(PRODUCTION_HOST_SPLITS&&(!copy_metadata||!cached||c->system));
 unsigned push_offset=0x240000+(cached?root*128:0);
 WRITE_ONCE(*release_ptr(c),0);WRITE_ONCE(*(NvU64 *)((char *)c->r->host.cpu+0x1008),0);
 WRITE_ONCE(*(NvU64 *)((char *)c->r->host.cpu+0x1108),0);
 if(!cached||!ready_roots[root]){
 /* Select one feasible shared-memory preference for the entire phase. Keep
  * the 100-KiB ceiling, allowing occupancy to request a larger partition.
  * Encoding follows tinygrad/runtime/ops_nv.py: KiB/4 + 1. */
 unsigned shared128=0;
 for(unsigned node=root;node<end;node++)shared128=max(shared128,c->nodes[node].qmd[36]&2047U);
 unsigned sm_config=max(shared128<=256?9U:shared128<=512?17U:26U,production_preference(root));
 for(unsigned node=root;node<end;node++){
  NvU32 *q=c->nodes[node].qmd;bool last=node+1==end;
  NvU64 release=c->r->host.gpu+(last?0x1000:launch_mode==2?NODE_TIMES+node*32+16:0x1010);
  memset(q,0,16);field(q,288,288,is_chain?last:1);field(q,290,289,(last||launch_mode==2)?0:1);
  field(q,291,291,is_chain?last:1);
    /* PRE_EXIT inherited from CUDA may signal before all predecessor CTAs
   * finish. Direct QMD dependencies require complete-grid ordering. */
  if(is_chain){field(q,1168,1163,sm_config);field(q,1180,1175,sm_config);field(q,625,624,last?1:3);field(q,639,639,0);field(q,1085,1077,min(graph_nodes[node].code_bytes>>8,511U));}
  field(q,511,480,(NvU32)release);field(q,536,512,release>>32);
  field(q,575,544,last?completion:node+1);field(q,607,576,0);
  field(q,336,336,is_chain&&!last);field(q,339,337,cached?1:3);field(q,340,340,is_chain&&!last);
  unsigned next=node+1;if(PRODUCTION_HOST_SPLITS&&production_is_decode(root)&&next==production_split_node(root))next++;
  field(q,415,384,last?0:qmd_address(c,next)>>8);field(q,350,350,is_chain);
  store(c,qmd_address(c,node)-command_gpu(c),q,sizeof(c->nodes[node].qmd));
 }
 /* This channel is private to the fenced Instance; context registers do
  * not change between forwards. Configure once before its first launch. */
 if(!cached||!channel_configured){
 push[words++]=0x20012000;push[words++]=0xcec0;
 push[words++]=0x20012000|(0x310/4);push[words++]=0xa04;
 NvU64 tls=c->r->local.gpu+0x10000000;
 push[words++]=0x20022000|(0x790/4);push[words++]=tls>>32;push[words++]=(NvU32)tls;
 push[words++]=0x20032000|(0x2e4/4);push[words++]=0;push[words++]=0x4b0000;push[words++]=0x55;
 push[words++]=0x20022000|(0x7b0/4);push[words++]=32609;push[words++]=150994944;
 push[words++]=0x20022000|(0x2a0/4);push[words++]=32610;push[words++]=0;
 channel_configured=true;
 }
 if(timestamp&&(launch_mode!=3||launch_timestamps))gpu_stamp(push,&words,c->r->host.gpu+0x1100,!is_chain);
 for(unsigned node=root;node<(is_chain?root+1:end);node++){
  if(PRODUCTION_HOST_SPLITS&&production_is_decode(root)&&node==production_split_node(root))continue;
  if(launch_mode==2)gpu_stamp(push,&words,c->r->host.gpu+NODE_TIMES+node*32,true);
  push[words++]=0x20012000|(0x2b4/4);push[words++]=(is_chain&&copy_metadata?metadata_copy_root(c,node):qmd_address(c,node))>>8;
  push[words++]=0x20012000|(0x2c0/4);push[words++]=9;
  if(!is_chain){push[words++]=0x20012000|(0x110/4);push[words++]=0;}
 }
 store(c,push_offset,push,words*4);
 if(cached){BUG_ON(words>32);ready_roots[root]=true;ready_words[root]=words;}
 }else words=ready_words[root];
 entry=cpu_to_le64((command_gpu(c)+push_offset)|((NvU64)words<<42)|(1ULL<<41));
 memcpy_toio((void __iomem *)c->r->local.cpu+slot*8,&entry,8);wmb();
 writel((++c->put)&1023,(void __iomem *)c->r->local.cpu+0x208c);wmb();writel(c->r->token,(void __iomem *)c->r->doorbell+0x90);
 return completion;
}
static void launch_account(struct executor *c,unsigned root,u64 begin,u64 submitted,u64 done){
 if(!production_is_decode(root))return;
 u64 start=READ_ONCE(*(NvU64 *)((char *)c->r->host.cpu+0x1108));
 u64 finish=READ_ONCE(*(NvU64 *)((char *)c->r->host.cpu+0x1008));
 if(!start||finish<=start)return;
 u64 span=finish-start,bracket=0;
 if(launch_mode==2)for(unsigned node=0;node<compose_ends[0];node++){
  u64 a=READ_ONCE(*(NvU64 *)((char *)c->r->host.cpu+NODE_TIMES+node*32+8));
  u64 b=node+1==compose_ends[0]?finish:READ_ONCE(*(NvU64 *)((char *)c->r->host.cpu+NODE_TIMES+node*32+24));
  if(b>a)bracket+=b-a;
 }
 launch_samples[launch_sample_count++&127]=(typeof(launch_samples[0])){submitted-begin,span,done-submitted>span?done-submitted-span:0,bracket,span>bracket?span-bracket:0};
}
static void launch_report(struct executor *c){
 for(unsigned i=0;i<min(launch_sample_count,128U);i++){
  typeof(launch_samples[0]) *s=&launch_samples[i];
  pr_info("LAUNCH_TIMING mode=%u sample=%u submit_ns=%llu gpu_ns=%llu wait_residual_ns=%llu bracket_ns=%llu gap_ns=%llu\n",launch_mode,i,s->submit,s->gpu,s->residual,s->bracket,s->gap);
 }
 if(launch_mode==2)for(unsigned i=0;i<compose_ends[0];i++)pr_info("LAUNCH_NODE node=%u start=%llu end=%llu\n",i,READ_ONCE(*(NvU64 *)((char *)c->r->host.cpu+NODE_TIMES+i*32+8)),i+1==compose_ends[0]?READ_ONCE(*(NvU64 *)((char *)c->r->host.cpu+0x1008)):READ_ONCE(*(NvU64 *)((char *)c->r->host.cpu+NODE_TIMES+i*32+24)));
}
