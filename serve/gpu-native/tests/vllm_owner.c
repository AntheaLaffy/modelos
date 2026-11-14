/* CPU fixture executing the actual production C owner and Rust composer.
 * Device addresses are inert ranges; no GPU/kernel implementation is mocked. */
#include <assert.h>
#include <errno.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef uint8_t u8;typedef uint32_t u32;typedef uint64_t u64;
#include "serve/core/core.h"
#include "serve/gpu-native/native.h"
#include "serve/engine/native-forward.h"
#define mos_native_vllm8b_arena_bytes_v1 fixture_vllm_arena_bytes
#define mos_native_vllm8b_arena_align_v1 fixture_vllm_arena_align
#define mos_native_vllm8b_compose_step_v2 fixture_vllm_step
#define mos_native_vllm8b_prepare_metadata_v1 fixture_vllm_prepare_metadata
#define mos_native_vllm8b_bind_metadata_v1 fixture_vllm_bind_metadata
#define mos_native_vllm8b_resolve_call_v2 fixture_vllm_resolve_call
#include "serve/engine/native-vllm.h"
#include "serve/engine/native-vllm-plan.h"
extern int fixture_vllm_requirements(const u8 *,size_t,const u8 *,size_t,struct mos_native_prepared *);
static unsigned full_bank_checks,single_bank_checks;
static int owner_resolve_call(const struct mos_vllm8b_call_v2 *call,
 const struct mos_vllm8b_loaded_v2 *bank,size_t count,u64 generation,struct mos_vllm8b_binding_v2 *out){
 assert(count==1||count==20);if(count==20)full_bank_checks++;else single_bank_checks++;
 return fixture_vllm_resolve_call(call,bank,count,generation,out);
}
#undef mos_native_vllm8b_resolve_call_v2
#define mos_native_vllm8b_resolve_call_v2 owner_resolve_call
#define SOURCE_ROWS 2048U
#define SOURCE_OWNERS 129U
#define SOURCE_VLLM_GROUPS 16U
#define SOURCE_VLLM_METADATA (16U*65536)
#define MOS_PROFILE_COMPOSE_NS 0U
#define MOS_PROFILE_KERNELS 1U
#define MOS_PROFILE_DMA_BYTES 2U
#define MOS_PROFILE_ACQUIRES 3U
#define ARRAY_SIZE(x) (sizeof(x)/sizeof((x)[0]))
#define pr_info(...) ((void)0)
static u64 role_now_ns(void){return 1;}
struct source_image {u32 layer_count,hidden_size,intermediate_size,query_heads,kv_heads,head_dim,vocab_size;};
struct source_layout {u32 rows,vllm_metadata;};
static const struct source_layout fixture_layout={SOURCE_ROWS,SOURCE_VLLM_METADATA};
struct source_program {struct mos_native_prepared entry;};
struct source_object {u64 va,bytes;bool mapped;u8 *cpu;};
struct source_compute_cache {
    u32 push[8192];unsigned count,prefix_words,prefix_ops,prefix_release;
    unsigned words,frames,ops,release,chain_frame;
    u64 copy_bytes,acquires;bool valid,profiled,chainable,chain_system,local_bound;
};
struct source_instance {
    const struct source_image *input;struct mos_native_forward forward;
    struct mos_vllm8b_step_v1 vllm;struct mos_vllm8b_layer_v1 vllm_layers[36];
    struct mos_vllm8b_loaded_v2 vllm_bank[20];struct mos_vllm8b_sequence_v1 vllm_sequences[16];
    u32 vllm_pages[16][512],vllm_prefill_tokens[2048];u64 vllm_arena[2048],vllm_metadata,vllm_generation;
    struct mos_native_model_op vllm_op;struct source_program program[20];
    bool vllm_bank_checked;
    struct source_vllm_plan_key vllm_plan;struct source_compute_cache compiled;
    u64 storage_owner,vllm_plan_hits,vllm_plan_misses;
    bool frame_constants_ready,profile_step,kernel_times,chainable,chain_system,local_bound;
    u32 release,chain_frame;
    struct source_object metadata,scratch,kv;u64 attention_metadata;
    u32 count,ends[16],owners[129],credits[129],*slot[129],*prompt[129];
    struct {u32 refs;} kv_blocks[2049];struct mos_work work[16];
    bool pending,round_cpu_write,profile_timestamp;u32 ops,words,frames_used;u64 times[4];
    u32 commands[8192],copies,posted,uploaded,sampled,first_rows,packed_attention,gathered,chunk_attention;
};
static const struct source_layout *source_layout_for(const struct source_instance *m){(void)m;return &fixture_layout;}
static int upload_error;
static u64 source_scratch(struct source_instance *m,u64 *cursor,u64 bytes){
    bytes=(bytes+4095)&~4095ULL;assert(*cursor+bytes<=m->scratch.bytes);
    u64 p=m->scratch.va+*cursor;*cursor+=bytes;return p;
}
static u32 source_kv_slots(struct source_instance *m){(void)m;return 32769;}
static void *source_meta_cpu(struct source_instance *m,u64 p){assert(p>=m->metadata.va&&p-m->metadata.va<m->metadata.bytes);return m->metadata.cpu+p-m->metadata.va;}
static int source_reset_stream(struct source_instance *m){m->ops=m->words=m->frames_used=m->copies=m->posted=m->uploaded=m->sampled=m->first_rows=m->packed_attention=m->gathered=m->release=m->chunk_attention=0;full_bank_checks=single_bank_checks=0;return 0;}
static unsigned source_stream_commands(struct source_instance *m){return sizeof(m->commands);}
static u64 source_signal_va(struct source_instance *m){(void)m;return 0x7000000000ULL;}
static u32 *source_commands(struct source_instance *m){return m->commands;}
static int source_emit(struct source_instance *m,const struct mos_native_model_op *p){
    m->ops++;m->release++;
    if(p->kind==1){
        if(p->source>=m->vllm_metadata&&p->source<m->vllm_metadata+SOURCE_VLLM_METADATA){
            const struct mos_work *w=&m->work[m->copies];
            u32 *ids=source_meta_cpu(m,p->source);assert(ids[0]==(w->position>=w->count?w->token:m->prompt[w->handle.slot][w->position]));
            m->copies++;
        }
        m->words+=17;m->commands[m->words-2]=0x200180c0;m->commands[m->words-1]=1U<<3;
    }else{
        m->compiled.valid=m->frame_constants_ready=false;
        assert(p->role<20);m->frames_used++;
        m->commands[m->words++]=0xc0000000U|p->role;
        if(p->role==0&&!m->first_rows)memcpy(&m->first_rows,p->parameters+40,4);
        if(p->role==12)m->sampled++;
        if(p->role==14) {
            u32 batch,total;memcpy(&batch,p->parameters+176,4);memcpy(&total,p->parameters+212,4);
            if(batch==16){assert(total==16*m->ends[0]);m->packed_attention++;}
            const struct mos_work *w=&m->work[m->copies-1];
            if(w->position && w->position<w->count) {
                u32 q,k;memcpy(&q,p->parameters+180,4);memcpy(&k,p->parameters+184,4);
                assert(k==8192 && q==m->ends[m->copies-1]-w->position);m->chunk_attention++;
            }
        }
        if(p->role==11) {
            u32 rows;memcpy(&rows,p->parameters+48,4);
            if(rows==1024) {
                u64 from,to;memcpy(&from,p->parameters,8);memcpy(&to,p->parameters+24,8);
                assert(from==m->vllm.down+((u64)(m->gathered+1)*m->ends[0]-1)*8192);
                assert(to==m->vllm.group_query+(u64)m->gathered*8192);m->gathered++;
            }
        }
    }
    return 0;
}
static int source_upload_frames(struct source_instance *m){assert(m->ops&&m->frames_used);m->uploaded++;if(!upload_error)m->frame_constants_ready=true;return upload_error;}
static int source_post(struct source_instance *m){assert((full_bank_checks==1&&single_bank_checks+1==m->frames_used)||(!full_bank_checks&&m->compiled.valid));m->posted++;return 0;}
#include "serve/engine/native-vllm-owner.c"

static u64 address(u32 n){return 0x100000000000ULL+(u64)n*(1ULL<<30);}
#define SOURCE_PROGRAM_ROLES 45U
#include "owner-roles.h" /* exact production table, extracted by the CPU test */
static void load_bank(struct source_instance *m,const char *catalog){
    FILE *f=fopen(catalog,"r");assert(f);unsigned loaded=0;
    char role[64],path[2048];u32 dynamic;
    while(!feof(f)){
        char *origin=malloc(513),*entry=malloc(4096);assert(origin&&entry);
        if(fscanf(f,"%63s %512s %4095s %2047s %u",role,origin,entry,path,&dynamic)!=5){free(origin);free(entry);break;}
        unsigned i=0;while(i<20&&strcmp(source_roles[i],role))i++;assert(i<20);
        FILE *module=fopen(path,"rb");assert(module);assert(!fseek(module,0,SEEK_END));long n=ftell(module);rewind(module);
        u8 *data=malloc((size_t)n);assert(data&&fread(data,1,(size_t)n,module)==(size_t)n);fclose(module);
        assert(!fixture_vllm_requirements(data,(size_t)n,(u8*)entry,strlen(entry),&m->program[i].entry));free(data);
        m->program[i].entry.program+=address(1000+i);
        m->vllm_bank[i]=(struct mos_vllm8b_loaded_v2){.version=2,.structure_bytes=sizeof(m->vllm_bank[i]),
            .generation=1,.handle=i,.max_dynamic_shared=dynamic,.origin=(u8*)origin,.origin_bytes=strlen(origin),
            .entry=(u8*)entry,.entry_bytes=strlen(entry),.prepared=&m->program[i].entry};loaded++;
    }
    fclose(f);assert(loaded==20);
}
static void work(struct source_instance *m,unsigned count,unsigned rows,bool decode){
    m->count=count;m->forward.phase=decode?1:0;
    for(unsigned i=0;i<count;i++){
        m->work[i]=(struct mos_work){.handle={.slot=i},.request=i+1,.position=decode?128:0,.count=decode?128:rows,.token=100+i};
        m->ends[i]=decode?129:rows;m->owners[i]=i+1;m->credits[i]=8192;
        for(unsigned j=0;j<8192;j++)m->slot[i][j]=(i*128+j/16)*16+1+j%16;
        for(unsigned j=0;j<8192;j++)m->prompt[i][j]=100+i;
    }
}
int main(int argc,char **argv){
    assert(argc==2);struct source_instance *m=calloc(1,sizeof(*m));assert(m);
    assert(!strcmp(source_roles[MOS_NATIVE_KV_ROLE],"vllm_kv"));
    assert(!strcmp(source_roles[MOS_NATIVE_ARGMAX_ROLE],"vllm_argmax"));
    struct source_image input={36,4096,12288,32,8,128,151936};m->input=&input;
    m->scratch=(struct source_object){.va=0x1000000000ULL,.bytes=1ULL<<30,.mapped=true};m->kv.mapped=true;
    m->metadata=(struct source_object){.va=0x6000000000ULL,.bytes=2<<20,.mapped=true,.cpu=calloc(1,2<<20)};
    m->vllm_metadata=m->metadata.va;m->attention_metadata=0x2000000000ULL;
    struct mos_native_forward *f=&m->forward;f->layer_count=36;f->device_cores=170;
    f->embedding=address(1);f->head=address(3);f->rope=address(5);f->final_norm=address(6);
    f->residual=m->scratch.va;f->hidden=m->scratch.va+(16<<20);f->qkv=m->scratch.va+(32<<20);
    f->attention=m->scratch.va+(64<<20);f->gate_up=m->scratch.va+(96<<20);f->activation=m->scratch.va+(208<<20);
    f->partial=m->scratch.va+(272<<20);f->counters=m->scratch.va+(408<<20);f->logits=m->scratch.va+(416<<20);
    f->logits_f32=m->scratch.va+(424<<20);f->tokens=m->metadata.va+(1536<<10);f->counter_zero=f->tokens+4096;
    f->layers=calloc(36,sizeof(*f->layers));assert(f->layers);
    for(unsigned i=0;i<36;i++){
        struct mos_native_layer *l=&f->layers[i];u64 *fields=(u64*)l;
        for(unsigned j=0;j<10;j++)fields[j]=address(20+i*16+j);
    }
    for(unsigned i=0;i<16;i++){m->slot[i]=calloc(8192,4);m->prompt[i]=calloc(8192,4);assert(m->slot[i]&&m->prompt[i]);}
    for(unsigned i=1;i<=2048;i++)m->kv_blocks[i].refs=1;
    load_bank(m,argv[1]);u64 cursor=448<<20;assert(!source_vllm_bind(m,&cursor));
    m->storage_owner=17;
    work(m,1,128,false);assert(!source_vllm_post(m,0));assert(m->frames_used==365&&m->copies==1&&m->sampled==1&&m->posted==1);
    work(m,1,2048,false);assert(!source_vllm_post(m,0));assert(m->frames_used==365&&m->first_rows==2048);
    work(m,16,128,false);assert(!source_vllm_post(m,0));assert(m->frames_used==381&&m->copies==1&&m->sampled==1&&m->first_rows==2048);
    assert(m->packed_attention==36&&m->gathered==16);
    work(m,16,43,false);assert(!source_vllm_post(m,0)&&m->packed_attention==36&&m->gathered==16&&m->first_rows==688);
    work(m,16,128,true);assert(!source_vllm_post(m,0));assert(m->frames_used==473&&m->copies==1&&m->sampled==1&&m->first_rows==16);
    work(m,3,128,true);assert(!source_vllm_post(m,0));assert(m->frames_used==3*401&&m->copies==3&&m->sampled==3&&m->first_rows==1);
    work(m,1,128,true);assert(!source_vllm_post(m,1));assert(m->profile_timestamp&&((m->commands[m->words-1]>>3)&3)==2);
    work(m,16,128,false);m->slot[15][0]=0;assert(source_vllm_post(m,0)==-EINVAL&&!m->ops&&!m->posted);
    work(m,16,128,false);memcpy(m->slot[15],m->slot[0],128*sizeof(u32));
    assert(source_vllm_post(m,0)==-EINVAL&&!m->ops&&!m->posted);
    work(m,1,128,false);m->vllm_bank[19].generation=2;assert(source_vllm_post(m,0)==-EINVAL&&!m->ops&&!m->posted);m->vllm_bank[19].generation=1;
    work(m,1,128,false);m->vllm_bank[19].handle=0;assert(source_vllm_post(m,0)==-EINVAL&&!m->ops&&!m->posted);m->vllm_bank[19].handle=19;
    for(unsigned rows=1;rows<=129;rows+=(rows==1?6:rows==7?36:rows==43?21:65)) {
        work(m,1,rows,false);assert(!source_vllm_post(m,0)&&m->first_rows==rows&&m->frames_used==365);
    }
    work(m,1,2049,false);assert(source_vllm_post(m,0)==-EOPNOTSUPP&&!m->ops&&!m->posted);
    work(m,1,128,false);upload_error=-EIO;assert(source_vllm_post(m,0)==-EIO&&!m->ops&&!m->posted);upload_error=0;
    /* Complete decode Programs can be retained only after a fenced upload.
     * This fixture completes uploads immediately; production does so only
     * on the exact final poll. Real Rust metadata is prepared on EVERY hit. */
    work(m,1,128,true);assert(!source_vllm_post(m,0)&&full_bank_checks==1&&m->compiled.valid);
    assert(m->frames_used==401&&m->copies==1);
    m->work[0].token=321;m->work[0].position=129;m->ends[0]=130;
    assert(!source_vllm_post(m,0)&&!full_bank_checks&&!single_bank_checks&&m->frames_used==401&&m->copies==1);
    const struct mos_vllm8b_step_v1 *saved=&m->vllm_plan.step;
    assert(*(u32 *)source_meta_cpu(m,m->vllm_metadata+saved->ids_i32-m->attention_metadata)==321);
    assert(*(u64 *)source_meta_cpu(m,m->vllm_metadata+saved->positions_i64-m->attention_metadata)==129);
    for(unsigned j=128;j<144;j++)m->slot[0][j]=1000*16+1+j%16;
    assert(!source_vllm_post(m,0)&&!full_bank_checks&&m->copies==1);
    assert(((u32 *)source_meta_cpu(m,m->vllm_metadata+saved->block_table-m->attention_metadata))[8]==1000);
    m->slot[0][128]=0;assert(source_vllm_post(m,0)==-EINVAL&&!m->compiled.valid&&!m->posted);
    work(m,1,128,true);assert(!source_vllm_post(m,0)&&full_bank_checks==1);
    m->vllm_layers[0].down_weight+=64;assert(!source_vllm_post(m,0)&&full_bank_checks==1);
    m->storage_owner++;assert(!source_vllm_post(m,0)&&full_bank_checks==1);
    m->frame_constants_ready=false;assert(!source_vllm_post(m,0)&&full_bank_checks==1);
    m->profile_step=true;assert(!source_vllm_post(m,0)&&full_bank_checks==1);
    assert(m->vllm_plan_misses==1&&!m->vllm_plan_hits);
    m->kernel_times=true;assert(!source_vllm_post(m,0)&&full_bank_checks==1);
    assert(!source_vllm_post(m,0)&&!full_bank_checks);
    assert(m->vllm_plan_misses==2&&m->vllm_plan_hits==1);
    m->vllm_bank[19].generation++;assert(source_vllm_post(m,0)==-EINVAL&&!m->compiled.valid&&!m->posted);
    m->vllm_bank[19].generation--;assert(!source_vllm_post(m,0)&&full_bank_checks==1);
    upload_error=-EIO;assert(source_vllm_post(m,0)==-EIO&&!m->compiled.valid&&!m->posted);upload_error=0;
    assert(!source_vllm_post(m,0)&&full_bank_checks==1);
    work(m,16,128,true);assert(!source_vllm_post(m,0)&&full_bank_checks==1&&m->frames_used==473);
    assert(!source_vllm_post(m,0)&&!full_bank_checks&&m->frames_used==473&&m->copies==1);
    work(m,1,43,false);assert(!source_vllm_post(m,0)&&!m->compiled.valid&&full_bank_checks==1);
    work(m,1,4096,false);m->ends[0]=2048;
    assert(!source_vllm_post(m,0)&&m->first_rows==2048&&!m->chunk_attention);
    m->work[0].position=2048;m->ends[0]=4096;
    assert(!source_vllm_post(m,0)&&m->first_rows==2048&&m->chunk_attention==36&&!m->compiled.valid);
    work(m,1,171,false);m->work[0].position=128;
    for(unsigned i=0;i<43;i++)m->prompt[0][128+i]=1000+i;
    assert(!source_vllm_post(m,0)&&m->first_rows==43&&m->chunk_attention==36&&m->frames_used==365);
    assert(*(u32 *)source_meta_cpu(m,m->vllm_metadata)==1000);
    m->ends[0]=8193;assert(source_vllm_post(m,0)<0&&!m->posted);
    puts("C_NATIVE_VLLM_OWNER PASS: original20entry bank; packed16freshprefills128/43 with36batchedFA2/16lastrowcopies/oneHead16,decode16,raggeddecode,prefill1/7/43/64/129/2048; decode1/16plan reuse with fresh token/position/pages, staleowner/layer/bank/profile/fence/error invalidation; no GPU/Commit");
    return 0;
}
