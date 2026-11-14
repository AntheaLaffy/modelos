/* SPDX-License-Identifier: MIT */
/* Real host C caller of the production Rust composer; no CUDA/GPU execution. */
#define _POSIX_C_SOURCE 200112L
#include <assert.h>
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <time.h>
typedef uint8_t u8;typedef uint32_t u32;typedef uint64_t u64;
#define mos_native_vllm8b_arena_bytes_v1 fixture_vllm_arena_bytes
#define mos_native_vllm8b_arena_align_v1 fixture_vllm_arena_align
#define mos_native_vllm8b_compose_step_v2 fixture_vllm_step
#define mos_native_vllm8b_prepare_metadata_v1 fixture_vllm_prepare_metadata
#define mos_native_vllm8b_bind_metadata_v1 fixture_vllm_bind_metadata
#define mos_native_vllm8b_resolve_call_v2 fixture_vllm_resolve_call
#include "serve/gpu-native/native.h"
#include "serve/engine/native-vllm.h"
int fixture_vllm_requirements(const u8 *,size_t,const u8 *,size_t,struct mos_native_prepared *);
static u64 va(unsigned i){return 0x100000000ULL+(u64)i*0x10000000ULL;}
static u64 wide(const u8 *p,unsigned at){u64 v;memcpy(&v,p+at,8);return v;}
static u32 word(const u8 *p,unsigned at){u32 v;memcpy(&v,p+at,4);return v;}
struct checks {struct mos_vllm8b_step_v1 *c;unsigned calls,residuals,caches,stop_at;int stop_rc;};
static int named(const struct mos_vllm8b_call_v2 *p,const char *s){return p->entry_bytes==strlen(s)&&!memcmp(p->entry,s,p->entry_bytes);}
static int emit(void *opaque,const struct mos_vllm8b_call_v2 *p){
    struct checks *x=opaque;const struct mos_vllm8b_step_v1 *c=x->c;
    assert(p->version==2&&p->structure_bytes==sizeof(*p));
    assert(p->origin&&p->origin_bytes>0&&p->origin_bytes<=512&&p->entry&&p->entry_bytes>0&&p->entry_bytes<4096);
    assert(p->parameters&&p->parameter_bytes>0&&p->parameter_bytes<=1064);
    for(unsigned i=0;i<p->origin_bytes;i++)assert(p->origin[i]>32&&p->origin[i]<127);
    for(unsigned i=0;i<3;i++)assert(p->grid[i]&&p->block[i]);
    if(!x->calls){
        assert(named(p,"triton_red_fused__to_copy_embedding_rms_norm_0"));
        assert(wide(p->parameters,0)==c->ids_i32&&wide(p->parameters,8)==c->embedding);
        assert(wide(p->parameters,16)==c->layers[0].input_norm);
        assert(wide(p->parameters,24)==c->residual_a&&wide(p->parameters,32)==c->normalized);
        assert(word(p->parameters,40)==c->rows&&word(p->parameters,44)==4096);
    }
    if(named(p,"triton_red_fused_fused_add_rms_norm_2")){
        unsigned i=x->residuals++;assert(i<36);
        assert(wide(p->parameters,0)==c->down&&wide(p->parameters,8)==c->projected);
        assert(wide(p->parameters,16)==(i%2?c->residual_b:c->residual_a));
        assert(wide(p->parameters,24)==(i==35?c->final_norm:c->layers[i+1].input_norm));
        if(i<35){assert(p->parameter_bytes==72);assert(wide(p->parameters,32)==(i%2?c->residual_a:c->residual_b));assert(wide(p->parameters,40)==c->normalized);}
        else assert(p->parameter_bytes==56);
    }
    const char *kv="_ZN4vllm30reshape_and_cache_flash_kernel";
    if(p->entry_bytes>=strlen(kv)&&!memcmp(p->entry,kv,strlen(kv))){
        unsigned i=x->caches++;assert(i<36);
        assert(wide(p->parameters,0)==c->key&&wide(p->parameters,8)==c->qkv+10240);
        assert(wide(p->parameters,16)==c->layers[i].cache&&wide(p->parameters,32)==c->slots_i64);
    }
    const char *attention="_ZN5flash24flash_fwd_splitkv_kernel";
    if(p->entry_bytes>=strlen(attention)&&!memcmp(p->entry,attention,strlen(attention))){
        assert(p->parameter_bytes==472&&x->caches>0);
        assert(wide(p->parameters,224)==(c->phase?c->query_cu:0));
        assert(wide(p->parameters,232)==c->key_cu&&wide(p->parameters,248)==c->used_key);
        assert(wide(p->parameters,352)==c->block_table);
    }
    x->calls++;
    if(x->stop_at&&x->calls==x->stop_at)return x->stop_rc;
    return 0;
}
static struct mos_vllm8b_step_v1 fresh(unsigned rows,struct mos_vllm8b_layer_v1 *layers,void *arena,size_t bytes){
    for(unsigned i=0;i<36;i++){
        unsigned n=100+12*i;
        layers[i]=(struct mos_vllm8b_layer_v1){va(n),va(n+1),va(n+2),va(n+3),va(n+4),va(n+5),va(n+6),va(n+7),va(n+8)};
    }
    return (struct mos_vllm8b_step_v1){.version=1,.structure_bytes=sizeof(struct mos_vllm8b_step_v1),
        .phase=rows>16?1:0,.rows=rows,.device_sms=170,.cache_blocks=512,
        .ids_i32=va(0),.embedding=0x100000000000ULL,.positions_i64=va(1),.rope=va(2),.slots_i64=va(3),
        .k_scale=va(4),.v_scale=va(5),.query_cu=va(7),.key_cu=va(6),.used_key=va(8),.block_table=va(9),
        .residual_a=va(10),.residual_b=va(11),.normalized=va(12),.qkv=va(13),.query=va(14),.key=va(15),
        .attention=va(16),.projected=va(17),.mlp_normalized=va(18),.gate_up=va(19),.activated=va(20),.down=va(21),
        .group_query=va(22),.group_output=va(23),.lse=va(24),.partial_output=va(25),.partial_lse=va(26),
        .final_norm=va(27),.head=0x200000000000ULL,.logits=va(28),.logits_f32=va(29),.tokens=va(30),
        .reduce_workspace=va(31),.counters=va(32),.counter_zero=va(33),.layers=layers,.layer_count=36,
        .arena=arena,.arena_bytes=bytes,.dimensions={4096,4096,1024,12288,151936}};
}
static u64 now(void){struct timespec t;assert(!clock_gettime(CLOCK_MONOTONIC,&t));return (u64)t.tv_sec*1000000000ULL+t.tv_nsec;}
static struct mos_vllm8b_metadata_v1 metadata_input(unsigned rows,struct mos_vllm8b_sequence_v1 *seq,u32 *pages,u32 *tokens,u8 *staging){
    memset(pages,0,16*512*sizeof(*pages));
    for(unsigned i=0;i<2048;i++)tokens[i]=i;
    for(unsigned i=0;i<(rows>16?1:rows);i++){
        unsigned length=rows>16?rows:17,count=(length+15)/16;
        for(unsigned j=0;j<count;j++)pages[i*512+j]=rows>16?(j*3+7)%512:(j?i+1:0);
        seq[i]=(struct mos_vllm8b_sequence_v1){100+i,length,pages+i*512,count};
    }
    return (struct mos_vllm8b_metadata_v1){.version=1,.structure_bytes=sizeof(struct mos_vllm8b_metadata_v1),
        .phase=rows>16?1:0,.rows=rows,.cache_blocks=512,.sequences=seq,.sequence_count=rows>16?1:rows,
        .prefill_tokens=rows>16?tokens:NULL,.prefill_count=rows>16?rows:0,.staging=staging,.staging_bytes=65536,
        .gpu_base=va(50),.gpu_bytes=65536,.generation=41};
}
static void metadata_cases(void *arena,size_t arena_bytes){
    u8 *staging=malloc(65536),*saved=malloc(65536);u32 *pages=malloc(16*512*sizeof(*pages));
    u32 *tokens=malloc(2048*sizeof(*tokens)),*saved_pages=malloc(16*512*sizeof(*pages)),*saved_tokens=malloc(2048*sizeof(*tokens));
    assert(staging&&saved&&pages&&tokens&&saved_pages&&saved_tokens);
    struct mos_vllm8b_sequence_v1 seq[16],saved_seq[16];struct mos_vllm8b_layer_v1 layers[36];
    const unsigned rows[]={1,16,128,2048},lengths[]={2144,33312,4656,43056};
    for(unsigned j=0;j<4;j++){
        struct mos_vllm8b_metadata_v1 m=metadata_input(rows[j],seq,pages,tokens,staging);
        struct mos_vllm8b_metadata_views_v1 v;memset(staging,0xa5,65536);u64 begin=now();
        assert(!fixture_vllm_prepare_metadata(&m,&v));u64 elapsed=now()-begin;
        assert(v.version==1&&v.structure_bytes==sizeof(v)&&v.metadata_bytes==lengths[j]&&v.generation==41);
        assert(v.ids_i32==m.gpu_base);unsigned n=m.sequence_count;
        for(unsigned i=0;i<rows[j];i++){
            assert(word(staging,(unsigned)(v.ids_i32-v.gpu_base)+i*4)==(rows[j]>16?i:100+i));
            u64 position=rows[j]>16?i:16;
            assert(wide(staging,(unsigned)(v.positions_i64-v.gpu_base)+i*8)==position);
            u64 physical=rows[j]>16?(u64)pages[i/16]*16+i%16:(u64)(i+1)*16;
            assert(wide(staging,(unsigned)(v.slots_i64-v.gpu_base)+i*8)==physical);
        }
        for(unsigned i=0;i<n;i++){
            assert(word(staging,(unsigned)(v.used_key-v.gpu_base)+i*4)==(rows[j]>16?rows[j]:17));
            assert(word(staging,(unsigned)(v.block_table-v.gpu_base)+i*512*4)==(rows[j]>16?7:0));
        }
        assert(word(staging,(unsigned)(v.key_cu-v.gpu_base))==0);
        if(rows[j]>16){assert(v.query_cu!=0);assert(word(staging,(unsigned)(v.query_cu-v.gpu_base)+4)==rows[j]);}
        else assert(v.query_cu==0);
        for(unsigned i=v.metadata_bytes;i<65536;i++)assert(staging[i]==0xa5);
        struct mos_vllm8b_step_v1 c=fresh(rows[j],layers,arena,arena_bytes);struct checks x={.c=&c};u64 out=0;
        assert(!fixture_vllm_bind_metadata(&c,&v,41));assert(c.ids_i32==v.ids_i32&&c.slots_i64==v.slots_i64);
        assert(!fixture_vllm_step(&c,&out,&x,emit));assert(out==c.tokens&&x.caches==36&&x.residuals==36);
        printf("C_META rows=%u bytes=%u host_ns=%llu metadata_schema=%zu view_schema=%zu composed=%u\n",rows[j],v.metadata_bytes,(unsigned long long)elapsed,sizeof(m),sizeof(v),x.calls);
    }
    for(unsigned failure=0;failure<34;failure++){
        memset(seq,0,sizeof(seq));struct mos_vllm8b_metadata_v1 m=metadata_input(1,seq,pages,tokens,staging);
        struct mos_vllm8b_metadata_views_v1 v;memset(&v,0xa5,sizeof(v));
        memset(staging,0xa5,65536);struct mos_vllm8b_metadata_views_v1 *destination=&v;
        switch(failure){
        case 0:m.version=0;break;case 1:m.structure_bytes--;break;case 2:m.phase=2;break;case 3:m.rows=128;break;
        case 4:m.cache_blocks=0;break;case 5:m.cache_blocks=0xffffffffU;break;case 6:m.reserved=1;break;
        case 7:m.sequence_count=2;break;case 8:m.sequences=NULL;break;case 9:seq[0].page_count=0;break;
        case 10:seq[0].page_count=513;break;case 11:seq[0].pages=NULL;break;case 12:seq[0].length=0;break;
        case 13:seq[0].length=8193;break;case 14:seq[0].token_id=151936;break;case 15:pages[1]=512;break;
        case 16:m.prefill_count=1;break;case 17:m.staging_bytes=1;break;case 18:m.staging=NULL;break;
        case 19:m.gpu_base=0;break;case 20:m.gpu_base++;break;case 21:m.gpu_base=(1ULL<<57)-16;break;
        case 22:m.gpu_bytes=1;break;case 23:m.staging=(u8*)&m;break;case 24:m.staging=(u8*)seq;break;
        case 25:m.staging=(u8*)pages;break;case 26:destination=(void*)staging;break;case 27:destination=(void*)&m;break;
        case 28:seq[0].pages=(void*)staging;break;
        case 29:m=metadata_input(128,seq,pages,tokens,staging);m.prefill_tokens=(void*)staging;break;
        case 30:destination=(void*)pages;break;
        case 31:m=metadata_input(16,seq,pages,tokens,staging);for(unsigned i=0;i<16;i++){seq[i].length=1;pages[i*512]=0;}break;
        case 32:m=metadata_input(128,seq,pages,tokens,staging);tokens[127]=151936;break;
        case 33:m=metadata_input(128,seq,pages,tokens,staging);pages[1]=pages[0];break;
        }
        struct mos_vllm8b_metadata_v1 before=m;struct mos_vllm8b_metadata_views_v1 old=v;
        memcpy(saved,staging,65536);memcpy(saved_pages,pages,16*512*sizeof(*pages));memcpy(saved_tokens,tokens,2048*sizeof(*tokens));memcpy(saved_seq,seq,sizeof(seq));
        assert(fixture_vllm_prepare_metadata(&m,destination)!=0);
        assert(!memcmp(saved,staging,65536)&&!memcmp(&old,&v,sizeof(v))&&!memcmp(&before,&m,sizeof(m)));
        assert(!memcmp(saved_pages,pages,16*512*sizeof(*pages))&&!memcmp(saved_tokens,tokens,2048*sizeof(*tokens))&&!memcmp(saved_seq,seq,sizeof(seq)));
    }
    struct mos_vllm8b_metadata_v1 m=metadata_input(1,seq,pages,tokens,staging);struct mos_vllm8b_metadata_views_v1 good;
    assert(!fixture_vllm_prepare_metadata(&m,&good));
    for(unsigned failure=0;failure<18;failure++){
        struct mos_vllm8b_step_v1 c=fresh(1,layers,arena,arena_bytes);struct mos_vllm8b_metadata_views_v1 v=good;u64 generation=41;
        switch(failure){
        case 0:v.version=0;break;case 1:v.structure_bytes--;break;case 2:v.phase=1;break;case 3:v.rows=16;break;
        case 4:v.cache_blocks--;break;case 5:v.metadata_bytes--;break;case 6:v.ids_i32+=16;break;
        case 7:v.key_cu+=16;break;case 8:v.slots_i64=0;break;case 9:v.query_cu=16;break;
        case 10:v.gpu_base=0;break;case 11:v.gpu_base++;break;case 12:c.version=0;break;
        case 13:c.structure_bytes--;break;case 14:c.reserved[0]=1;break;case 15:generation=42;break;
        case 16:v.generation=40;break;case 17:v.gpu_base=(1ULL<<57)-16;break;
        }
        struct mos_vllm8b_step_v1 before=c;
        assert(fixture_vllm_bind_metadata(&c,&v,generation)!=0);assert(!memcmp(&c,&before,sizeof(c)));
    }
    struct mos_vllm8b_step_v1 c=fresh(1,layers,arena,arena_bytes),old=c;
    assert(fixture_vllm_bind_metadata(&c,(void*)&c,41)!=0&&!memcmp(&old,&c,sizeof(c)));
    assert(fixture_vllm_prepare_metadata(NULL,&good)!=0&&fixture_vllm_prepare_metadata(&m,NULL)!=0);
    assert(fixture_vllm_bind_metadata(NULL,&good,41)!=0&&fixture_vllm_bind_metadata(&c,NULL,41)!=0);
    puts("C_META PASS:4 prepare-bind-compose shapes,34 unchanged-payload/view failures,18 unchanged-Step failures,alias/null rejection; no GPU publication");
    free(saved_tokens);free(saved_pages);free(tokens);free(pages);free(saved);free(staging);
}
struct original_module {char origin[513],path[2048];};
static struct original_module original[256];static unsigned originals;
static struct mos_vllm8b_loaded_v2 bank[64];static struct mos_native_prepared prepared[64];
static u32 maximum_dynamic[64];
static unsigned bank_count;static int collecting;
static struct mos_vllm8b_call_v2 saved_call;static u8 saved_parameters[2048];
static int bank_emit(void *opaque,const struct mos_vllm8b_call_v2 *call){
    int rc=emit(opaque,call);assert(!rc);unsigned i=0;
    for(;i<bank_count;i++)if(bank[i].entry_bytes==call->entry_bytes&&bank[i].origin_bytes==call->origin_bytes&&!memcmp(bank[i].origin,call->origin,call->origin_bytes)&&!memcmp(bank[i].entry,call->entry,call->entry_bytes))break;
    if(collecting){
        if(i==bank_count){
            assert(bank_count<64);const char *path=NULL;
            for(unsigned j=0;j<originals;j++)if(strlen(original[j].origin)==call->origin_bytes&&!memcmp(original[j].origin,call->origin,call->origin_bytes)){path=original[j].path;break;}
            assert(path);FILE *f=fopen(path,"rb");assert(f);assert(!fseek(f,0,SEEK_END));long n=ftell(f);assert(n>0);rewind(f);
            u8 *bytes=malloc((size_t)n);assert(bytes&&fread(bytes,1,(size_t)n,f)==(size_t)n);fclose(f);
            assert(!fixture_vllm_requirements(bytes,(size_t)n,call->entry,call->entry_bytes,&prepared[i]));free(bytes);
            /* Requirements are the ACTUAL original ELF; this VA is a CPU
             * fixture placement only. No ELF/import is loaded onto a GPU. */
            prepared[i].program+=va(2000+i);
            bank[i]=(struct mos_vllm8b_loaded_v2){.version=2,.structure_bytes=sizeof(bank[i]),.generation=37,
                .handle=1000+i,.max_dynamic_shared=100*1024-prepared[i].shared_section_bytes,
                .origin=call->origin,.origin_bytes=call->origin_bytes,.entry_bytes=call->entry_bytes,.entry=call->entry,.prepared=&prepared[i]};
            bank_count++;
        }
    }else{
        struct mos_vllm8b_binding_v2 out;assert(i<bank_count);
        int status=fixture_vllm_resolve_call(call,bank,bank_count,37,&out);
        if(status){
            fprintf(stderr,"C_BANK resolve status=%d entry=%.*s parameters=%u shared=%u\n",status,(int)call->entry_bytes,call->entry,call->parameter_bytes,call->dynamic_shared);
            for(unsigned j=0;j<bank_count;j++)fprintf(stderr,"C_BANK input handle=%u entry=%.*s program=%llx code=%u regs=%u local=%u shared_section=%u constant0=%zu param_base=%u param_bytes=%u\n",bank[j].handle,(int)bank[j].entry_bytes,bank[j].entry,(unsigned long long)prepared[j].program,prepared[j].code_bytes,prepared[j].registers,prepared[j].local_bytes,prepared[j].shared_section_bytes,prepared[j].constant0_bytes,prepared[j].parameter_base,prepared[j].parameter_bytes);
        }
        assert(!status);
        assert(out.handle==1000+i&&out.prepared==&prepared[i]&&out.generation==37&&out.reserved==0);
        assert(out.shared_bytes==prepared[i].shared_section_bytes+call->dynamic_shared&&out.local_bytes==prepared[i].local_bytes);
    }
    if(call->dynamic_shared>maximum_dynamic[i])maximum_dynamic[i]=call->dynamic_shared;
    if(!saved_call.entry){saved_call=*call;memcpy(saved_parameters,call->parameters,call->parameter_bytes);saved_call.parameters=saved_parameters;}
    return 0;
}
static void bank_cases(const char *catalog,void *arena,size_t arena_bytes){
    FILE *f=fopen(catalog,"r");assert(f);
    while(originals<256&&fscanf(f,"%512s %2047s",original[originals].origin,original[originals].path)==2)originals++;
    fclose(f);assert(originals>0);struct mos_vllm8b_layer_v1 layers[36];const unsigned rows[]={1,16,128,2048};
    for(unsigned pass=0;pass<2;pass++)for(unsigned j=0;j<4;j++){
        collecting=!pass;struct mos_vllm8b_step_v1 c=fresh(rows[j],layers,arena,arena_bytes);struct checks x={.c=&c};u64 out=0,begin=now();
        assert(!fixture_vllm_step(&c,&out,&x,bank_emit));assert(out==c.tokens);
        if(pass)printf("C_BANK rows=%u calls=%u loaded_entries=%u host_ns=%llu loaded_schema=%zu binding_schema=%zu\n",rows[j],x.calls,bank_count,(unsigned long long)(now()-begin),sizeof(bank[0]),sizeof(struct mos_vllm8b_binding_v2));
    }
    assert(bank_count>16);struct mos_vllm8b_loaded_v2 original_bank[64];memcpy(original_bank,bank,sizeof(bank));
    for(unsigned i=0;i<bank_count;i++)printf("C_ENTRY %.*s %.*s %u %u %u %u\n",(int)bank[i].origin_bytes,bank[i].origin,(int)bank[i].entry_bytes,bank[i].entry,prepared[i].parameter_bytes,prepared[i].shared_section_bytes,prepared[i].local_bytes,maximum_dynamic[i]);
    for(unsigned failure=0;failure<29;failure++){
        struct mos_vllm8b_call_v2 c=saved_call;struct mos_vllm8b_binding_v2 out,old;memset(&out,0xa5,sizeof(out));old=out;
        struct mos_native_prepared p=*bank[0].prepared;bank[0].prepared=&p;u8 origin[512];memcpy(origin,c.origin,c.origin_bytes);
        unsigned count=bank_count;u64 generation=37;
        switch(failure){
        case 0:c.version=1;break;case 1:c.structure_bytes--;break;case 2:c.origin_bytes=0;break;case 3:c.entry_bytes=0;break;
        case 4:c.parameters=NULL;break;case 5:c.parameter_bytes++;break;case 6:c.grid[0]=0;break;case 7:c.block[0]=1025;break;
        case 8:c.dynamic_shared=100*1024;break;case 9:generation=38;break;case 10:generation=0;break;case 11:count=0;break;case 12:count=65;break;
        case 13:bank[0].version=1;break;case 14:bank[0].structure_bytes--;break;case 15:bank[0].generation=36;break;
        case 16:bank[1].handle=bank[0].handle;break;case 17:bank[1]=bank[0];bank[1].handle=999;break;
        case 18:p.program++;break;case 19:p.constant0_bytes=1;break;case 20:p.parameter_bytes++;break;case 21:p.registers=256;break;
        case 22:p.shared_section_bytes=100*1024;break;case 23:bank[0].prepared=NULL;break;case 24:bank[0].origin_bytes=0;break;
        case 25:origin[0]=0;c.origin=origin;break;case 26:origin[0]=origin[0]=='x'?'y':'x';c.origin=origin;break;
        case 27:c.entry=(const u8*)"unknown";c.entry_bytes=7;break;case 28:bank[bank_count-1].generation=36;break;
        }
        assert(fixture_vllm_resolve_call(&c,bank,count,generation,&out)!=0);assert(!memcmp(&out,&old,sizeof(out)));
        memcpy(bank,original_bank,sizeof(bank));
    }
    /* Different entry in same original module and SAME entry in different
     * residual modules were both exercised above; neither can use name-only lookup. */
    assert(fixture_vllm_resolve_call(&saved_call,bank,bank_count,37,(void*)saved_parameters)!=0);
    assert(fixture_vllm_resolve_call(&saved_call,bank,bank_count,37,(void*)bank)!=0);
    assert(fixture_vllm_resolve_call(&saved_call,bank,bank_count,37,(void*)&saved_call)!=0);
    assert(fixture_vllm_resolve_call(&saved_call,bank,bank_count,37,(void*)bank[0].prepared)!=0);
    assert(fixture_vllm_resolve_call(NULL,bank,bank_count,37,NULL)!=0);
    puts("C_BANK PASS:4 complete plans resolved to original ELF requirements;29 unchanged-output failures,alias/null; CPU placement only, no GPU/import load");
}
int main(int argc,char **argv){
    size_t bytes=fixture_vllm_arena_bytes(),alignment=fixture_vllm_arena_align();void *arena=NULL;
    assert(bytes>0&&alignment>=sizeof(void*)&&!(alignment&(alignment-1)));
    assert(!posix_memalign(&arena,alignment,bytes));
    struct mos_vllm8b_layer_v1 layers[36];const unsigned rows[]={1,16,128,2048};
    for(unsigned j=0;j<4;j++){
        struct mos_vllm8b_step_v1 c=fresh(rows[j],layers,arena,bytes);struct checks x={.c=&c};u64 out=0xabcdef,begin=now();
        assert(!fixture_vllm_step(&c,&out,&x,emit));u64 elapsed=now()-begin;
        assert(out==c.tokens&&x.residuals==36&&x.caches==36);
        assert(x.calls==(rows[j]==1?401:rows[j]==16?473:365));
        printf("C_ABI rows=%u calls=%u host_ns=%llu arena=%zu align=%zu step_bytes=%zu call_bytes=%zu\n",rows[j],x.calls,(unsigned long long)elapsed,bytes,alignment,sizeof(c),sizeof(struct mos_vllm8b_call_v2));
    }
    for(unsigned failure=0;failure<19;failure++){
        struct mos_vllm8b_step_v1 c=fresh(1,layers,arena,bytes);struct checks x={.c=&c};u64 out=0xabcdef;
        switch(failure){
        case 0:c.version=0;break;case 1:c.structure_bytes--;break;case 2:c.phase=2;break;
        case 3:c.rows=128;break;case 4:c.phase=1;c.rows=2049;break;case 5:c.reserved[0]=1;break;
        case 6:c.layer_count=35;break;case 7:c.layers=NULL;break;case 8:c.arena_bytes=bytes-1;break;
        case 9:c.arena=(u8*)arena+1;break;case 10:c.arena=&c;break;
        case 11:c.layers=arena;break;case 12:layers[35].down_weight=0;break;
        case 13:c.counter_zero=c.counters;break;case 14:c.residual_b=c.residual_a;break;
        case 15:c.normalized=c.residual_a;break;case 16:c.device_sms=169;break;
        case 17:c.cache_blocks=0;break;case 18:c.positions_i64=0;break;
        }
        assert(fixture_vllm_step(&c,&out,&x,emit)!=0);assert(!x.calls&&out==0xabcdef);
    }
    struct mos_vllm8b_step_v1 c=fresh(16,layers,arena,bytes);struct checks x={.c=&c};u64 out=0xabcdef;
    assert(fixture_vllm_step(&c,(u64*)arena,&x,emit)!=0&&!x.calls);
    assert(fixture_vllm_step(&c,&layers[0].cache,&x,emit)!=0&&!x.calls);
    assert(fixture_vllm_step(&c,&c.tokens,&x,emit)!=0&&!x.calls);
    assert(fixture_vllm_step(NULL,&out,&x,emit)!=0);
    assert(fixture_vllm_step(&c,NULL,&x,emit)!=0);
    assert(fixture_vllm_step(&c,&out,&x,NULL)!=0);
    for(unsigned i=0;i<2;i++){
        x=(struct checks){.c=&c,.stop_at=10,.stop_rc=i?7:-77};out=0xabcdef;
        assert(fixture_vllm_step(&c,&out,&x,emit)==x.stop_rc&&x.calls==10&&out==0xabcdef);
    }
    puts("C_ABI PASS:4 full shapes,25 invalid/alias/null cases,2 callback aborts; no GPU publication");
    metadata_cases(arena,bytes);
    assert(argc==2);bank_cases(argv[1],arena,bytes);
    free(arena);return 0;
}
