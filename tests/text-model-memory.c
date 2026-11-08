/* SPDX-License-Identifier: MIT */
/* Link the actual kernel text-aot.o in a host control. Caller-owned RAM
 * regions exercise its real allocation adapter, not WABT's malloc backend. */
#define _POSIX_C_SOURCE 200809L
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/random.h>
#include "bridge.h"
#include "wasm-rt.h"
static struct mos_text_model_memory reserved;
extern int mos_text_bind_model_memory(void *,size_t,void *,size_t);
void *mos_text_reserved_memory(unsigned table) {return table?reserved.table:reserved.linear;}
void mos_text_kernel_trap(unsigned code) {fprintf(stderr,"kernel text trap%u\n",code);abort();}
static int entropy(unsigned char *p,size_t n) {
 while(n){ssize_t got=getrandom(p,n,0);if(got<=0)return -1;p+=got;n-=got;}return 0;
}
static void *aligned(size_t bytes,size_t alignment) {
 void *p=NULL;assert(!posix_memalign(&p,alignment,bytes));return p;
}
static struct mos_text_model_memory region(size_t linear,size_t table) {
 return (struct mos_text_model_memory){aligned(linear,65536),aligned(table,64),linear,table};
}
static void retire(struct mos_text_model_memory *m) {free(m->linear);free(m->table);memset(m,0,sizeof(*m));}
static char *input(const char *path,size_t *bytes) {
 FILE *f=fopen(path,"rb");assert(f&&!fseek(f,0,SEEK_END));long n=ftell(f);assert(n>0);rewind(f);
 char *p=malloc(n);assert(p&&fread(p,1,n,f)==(size_t)n);fclose(f);*bytes=n;return p;
}
static void binding_isolation(void) {
 struct mos_text_model_memory a=region(4*65536,65536),b=region(4*65536,65536);
 wasm_rt_memory_t left={0},right={0};wasm_rt_funcref_table_t ta={0},tb={0};
 assert(!mos_text_bind_model_memory(a.linear,a.linear_bytes,a.table,a.table_bytes));
 wasm_rt_allocate_memory(&left,1,10,false);wasm_rt_allocate_funcref_table(&ta,1,10);
 assert(!mos_text_bind_model_memory(b.linear,b.linear_bytes,b.table,b.table_bytes));
 wasm_rt_allocate_memory(&right,1,10,false);wasm_rt_allocate_funcref_table(&tb,1,10);
 assert(left.data==a.linear&&right.data==b.linear&&ta.data==a.table&&tb.data==b.table);
 memset(right.data,0x6b,65536);assert(wasm_rt_grow_memory(&left,1)==1);
 assert(left.pages==2&&right.pages==1&&right.data[0]==0x6b&&right.data[65535]==0x6b);
 assert(wasm_rt_grow_memory(&left,1)==UINT32_MAX);
 assert(mos_text_bind_model_memory(a.linear,a.linear_bytes,a.linear,a.table_bytes)<0);
 wasm_rt_free_memory(&left);wasm_rt_free_memory(&right);wasm_rt_free_funcref_table(&ta);wasm_rt_free_funcref_table(&tb);
 retire(&a);retire(&b);
}
static unsigned encode(struct mos_text_model *m,uint32_t *out) {
 int n=mos_text_model_encode(m,"hello world",11,out,128);assert(n>0);return n;
}
static unsigned open_request(struct mos_text_model *m) {
 static char wire[1<<20];const char *body="{\"text\":\"hello world\",\"stream\":true,\"sampling_params\":{\"max_new_tokens\":1}}";
 assert(mos_text_model_http_open(m,body,strlen(body),wire,sizeof(wire))>0);
 uint32_t id;memcpy(&id,wire+16,4);return id;
}
int main(int argc,char **argv) {
 assert(argc==3);binding_isolation();mos_text_set_entropy(entropy);
 reserved=region(1ULL<<30,8ULL<<20);
 size_t nq,nf;char *q=input(argv[1],&nq),*f=input(argv[2],&nf);
 assert(!mos_text_init(q,nq,1));
 size_t bytes=mos_text_model_bytes();struct mos_text_model *a=aligned(bytes,64),*b=aligned(bytes,64);
 memset(a,0,bytes);memset(b,0,bytes);
 struct mos_text_model_memory ma=region(1ULL<<30,8ULL<<20),mb=region(1ULL<<30,8ULL<<20);
 assert(!mos_text_model_init(a,bytes,&ma,q,nq,1));assert(!mos_text_model_init(b,bytes,&mb,f,nf,1));
 uint32_t qa[128],fb[128],again[128];unsigned qn=encode(a,qa),fn=encode(b,fb);
 assert(qn!=fn||memcmp(qa,fb,qn*4));
 unsigned aid=open_request(a),bid=open_request(b);assert(aid==1&&bid==1);
 static char event[1<<16];
 assert(mos_text_model_http_event(a,aid,16,qa[0],event,sizeof(event))>0);
 assert(mos_text_model_http_event(a,aid,17,0,event,sizeof(event))>0);
 assert(mos_text_model_close(a)==-16&&mos_text_model_close(b)==-16);
 mos_text_model_http_drop(a,aid);assert(!mos_text_model_close(a));retire(&ma);
 assert(encode(b,again)==fn&&!memcmp(again,fb,fn*4));
 ma=region(1ULL<<30,8ULL<<20);assert(!mos_text_model_init(a,bytes,&ma,f,nf,1));
 assert(encode(a,again)==fn&&!memcmp(again,fb,fn*4));assert(!mos_text_model_close(a));retire(&ma);
 assert(mos_text_model_close(b)==-16);mos_text_model_http_drop(b,bid);assert(!mos_text_model_close(b));retire(&mb);
 int legacy=mos_text_encode("hello world",11,again,128);assert(legacy==(int)qn&&!memcmp(again,qa,qn*4));
 printf("{\"pass_\":true,\"kernel_allocation_adapter\":true,\"growth_after_other_model_binding\":true,\"scoped_id\":1,\"caller_retired_regions\":true,\"default_retained\":true,\"qwen_ids\":[");
 for(unsigned i=0;i<qn;i++)printf("%s%u",i?",":"",qa[i]);printf("],\"flash_ids\":[");
 for(unsigned i=0;i<fn;i++)printf("%s%u",i?",":"",fb[i]);printf("]}\n");
 free(a);free(b);free(q);free(f);return 0;
}
