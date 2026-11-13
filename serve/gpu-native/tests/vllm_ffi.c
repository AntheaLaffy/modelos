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
#define mos_native_vllm8b_compose_step_v1 fixture_vllm_step
#include "serve/engine/native-vllm.h"
static u64 va(unsigned i){return 0x100000000ULL+(u64)i*0x10000000ULL;}
static u64 wide(const u8 *p,unsigned at){u64 v;memcpy(&v,p+at,8);return v;}
static u32 word(const u8 *p,unsigned at){u32 v;memcpy(&v,p+at,4);return v;}
struct checks {struct mos_vllm8b_step_v1 *c;unsigned calls,residuals,caches,stop_at;int stop_rc;};
static int named(const struct mos_vllm8b_call_v1 *p,const char *s){return p->entry_bytes==strlen(s)&&!memcmp(p->entry,s,p->entry_bytes);}
static int emit(void *opaque,const struct mos_vllm8b_call_v1 *p){
    struct checks *x=opaque;const struct mos_vllm8b_step_v1 *c=x->c;
    assert(p->version==1&&p->structure_bytes==sizeof(*p));
    assert(p->sha256&&p->sha256_bytes==64&&p->entry&&p->entry_bytes>0&&p->entry_bytes<4096);
    assert(p->parameters&&p->parameter_bytes>0&&p->parameter_bytes<=1064);
    for(unsigned i=0;i<64;i++)assert((p->sha256[i]>='0'&&p->sha256[i]<='9')||(p->sha256[i]>='a'&&p->sha256[i]<='f'));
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
        .arena=arena,.arena_bytes=bytes};
}
static u64 now(void){struct timespec t;assert(!clock_gettime(CLOCK_MONOTONIC,&t));return (u64)t.tv_sec*1000000000ULL+t.tv_nsec;}
int main(void){
    size_t bytes=fixture_vllm_arena_bytes(),alignment=fixture_vllm_arena_align();void *arena=NULL;
    assert(bytes>0&&alignment>=sizeof(void*)&&!(alignment&(alignment-1)));
    assert(!posix_memalign(&arena,alignment,bytes));
    struct mos_vllm8b_layer_v1 layers[36];const unsigned rows[]={1,16,128,2048};
    for(unsigned j=0;j<4;j++){
        struct mos_vllm8b_step_v1 c=fresh(rows[j],layers,arena,bytes);struct checks x={.c=&c};u64 out=0xabcdef,begin=now();
        assert(!fixture_vllm_step(&c,&out,&x,emit));u64 elapsed=now()-begin;
        assert(out==c.tokens&&x.residuals==36&&x.caches==36);
        assert(x.calls==(rows[j]==1?401:rows[j]==16?473:365));
        printf("C_ABI rows=%u calls=%u host_ns=%llu arena=%zu align=%zu step_bytes=%zu call_bytes=%zu\n",rows[j],x.calls,(unsigned long long)elapsed,bytes,alignment,sizeof(c),sizeof(struct mos_vllm8b_call_v1));
    }
    for(unsigned failure=0;failure<19;failure++){
        struct mos_vllm8b_step_v1 c=fresh(1,layers,arena,bytes);struct checks x={.c=&c};u64 out=0xabcdef;
        switch(failure){
        case 0:c.version=0;break;case 1:c.structure_bytes--;break;case 2:c.phase=2;break;
        case 3:c.rows=128;break;case 4:c.phase=1;break;case 5:c.reserved[0]=1;break;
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
    free(arena);return 0;
}
