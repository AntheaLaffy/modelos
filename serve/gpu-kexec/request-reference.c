// SPDX-License-Identifier: MIT
/* Full Linux producer only. The numerical engine is the existing frozen cubin. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include "qwen.h"
#include "request.h"
#include "l1-golden.h"
#ifndef REQUEST_LAYOUT_TAG
#error REQUEST_LAYOUT_TAG must identify the pinned qwen.h ABI
#endif
typedef unsigned long long deviceptr;
#define API(n,args) static int (*n)args
API(cuInit,(unsigned));API(cuDeviceGet,(int *,int));API(cuCtxCreate_v2,(void **,unsigned,int));
API(cuModuleLoad,(void **,const char *));API(cuModuleGetFunction,(void **,void *,const char *));
API(cuMemHostAlloc,(void **,size_t,unsigned));API(cuMemHostGetDevicePointer_v2,(deviceptr *,void *,unsigned));
API(cuMemAlloc_v2,(deviceptr *,size_t));API(cuMemFree_v2,(deviceptr));
API(cuMemcpyHtoD_v2,(deviceptr,const void *,size_t));API(cuMemcpyDtoH_v2,(void *,deviceptr,size_t));
API(cuMemsetD32_v2,(deviceptr,unsigned,size_t));
API(cuLaunchKernel,(void *,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,void *,void **,void **));
API(cuCtxSynchronize,(void));API(cuMemFreeHost,(void *));API(cuModuleUnload,(void *));API(cuCtxDestroy_v2,(void *));
#define LOAD(n) do{*(void **)(&n)=dlsym(lib,#n);if(!n){printf("REQUEST_MISSING %s\n",#n);return 2;}}while(0)
#define CHECK(c) do{int e=(c);printf("REQUEST_CUDA %s status=%d\n",#c,e);if(e)return 3;}while(0)
static uint64_t now_ns(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return (uint64_t)t.tv_sec*1000000000ULL+t.tv_nsec;}
static void *map_file(const char *name,size_t *bytes)
{
 struct stat st;int fd=open(name,O_RDONLY);if(fd<0||fstat(fd,&st))return MAP_FAILED;
 *bytes=st.st_size;void *p=mmap(NULL,*bytes,PROT_READ,MAP_PRIVATE,fd,0);close(fd);return p;
}
static int step(volatile uint32_t *q,unsigned *serial,unsigned token,unsigned position,unsigned *result)
{
 q[2]=token;q[3]=position;__atomic_store_n(q,++*serial,__ATOMIC_RELEASE);
 uint64_t deadline=now_ns()+20000000000ULL;
 while(__atomic_load_n(q+1,__ATOMIC_ACQUIRE)!=*serial){if(now_ns()>deadline)return 1;usleep(100);}
 if(q[5])return 1;
 *result=q[4];return 0;
}
int main(int argc,char **argv)
{
 setbuf(stdout,NULL);
 if(argc==2&&!strcmp(argv[1],"--layout")) {
  printf("#define L1_REQUEST_ARENA_BYTES %lluULL\n#define L1_REQUEST_LAYOUT_TAG 0x%llxULL\n#define L1_REQUEST_CAPACITY %uU\n#define L1_REQUEST_KV_OFFSET %zuU\n",(unsigned long long)q_arena_bytes(Q_MAX_SEQ),(unsigned long long)REQUEST_LAYOUT_TAG,Q_MAX_SEQ,sizeof(struct q_state));return 0;
 }
 if(argc!=5)return 2;
 unsigned emitted=strtoul(argv[4],NULL,10);if(!emitted||emitted+MODELOS_REQUEST_CONTINUE>l1_cases[0].outputs)return 2;
 size_t model_bytes,cubin_bytes;void *model=map_file(argv[1],&model_bytes),*cubin=map_file(argv[2],&cubin_bytes);
 if(model==MAP_FAILED||cubin==MAP_FAILED||model_bytes!=1192235008ULL||memcmp(model,"MOSQ3B1",7))return 2;
 uint32_t model_fnv=modelos_request_fnv(model,model_bytes),cubin_fnv=modelos_request_fnv(cubin,cubin_bytes);
 void *lib=dlopen("libcuda.so.1",RTLD_NOW),*ctx,*module,*kernel,*host,*record;
 if(!lib){puts(dlerror());return 1;}
 LOAD(cuInit);LOAD(cuDeviceGet);LOAD(cuCtxCreate_v2);LOAD(cuModuleLoad);LOAD(cuModuleGetFunction);
 LOAD(cuMemHostAlloc);LOAD(cuMemHostGetDevicePointer_v2);LOAD(cuMemAlloc_v2);LOAD(cuMemFree_v2);
 LOAD(cuMemcpyHtoD_v2);LOAD(cuMemcpyDtoH_v2);LOAD(cuMemsetD32_v2);LOAD(cuLaunchKernel);LOAD(cuCtxSynchronize);
 LOAD(cuMemFreeHost);LOAD(cuModuleUnload);LOAD(cuCtxDestroy_v2);
 int device;deviceptr weights,state,logits,queue_gpu;
 CHECK(cuInit(0));CHECK(cuDeviceGet(&device,0));CHECK(cuCtxCreate_v2(&ctx,8,device));
 CHECK(cuModuleLoad(&module,argv[2]));CHECK(cuModuleGetFunction(&kernel,module,"qwen_persistent"));
 CHECK(cuMemHostAlloc(&host,4096,2));CHECK(cuMemHostGetDevicePointer_v2(&queue_gpu,host,0));memset(host,0,4096);
 size_t arena=q_arena_bytes(Q_MAX_SEQ),file_bytes=MODELOS_REQUEST_HEADER+arena;
 CHECK(cuMemHostAlloc(&record,file_bytes,0));memset(record,0,file_bytes);
 struct modelos_kho_request *r=record;
 CHECK(cuMemAlloc_v2(&weights,model_bytes));CHECK(cuMemcpyHtoD_v2(weights,model,model_bytes));
 CHECK(cuMemAlloc_v2(&state,64UL<<20));CHECK(cuMemsetD32_v2(state,0,(64UL<<20)/4));logits=state+0x3c00000;
 void *args[]={&queue_gpu,&weights,&state,&logits};
 CHECK(cuLaunchKernel(kernel,1,1,1,32,1,1,0,NULL,args,NULL));
 volatile uint32_t *q=host;unsigned serial=0,result=0,position=0;int bad=0;
 for(unsigned i=0;i<l1_cases[0].inputs;i++) {
  r->history[position]=l1_cases[0].input[i];
  if(step(q,&serial,r->history[position],position,&result)){bad=1;goto stop;}position++;
 }
 for(unsigned i=0;i<emitted;i++) {
  printf("KEXEC_REQUEST_PRODUCER_TOKEN index=%u token=%u expected=%u\n",i,result,l1_cases[0].output[i]);
  if(result!=l1_cases[0].output[i]){bad=1;goto stop;}r->emitted_ids[i]=result;
  if(i+1<emitted){r->history[position]=result;if(step(q,&serial,result,position,&result)){bad=1;goto stop;}position++;}
 }
stop:
 puts("KEXEC_REQUEST_QUIESCE_BEGIN");uint64_t snapshot_start=now_ns();
 __atomic_store_n(q,0xffffffffU,__ATOMIC_RELEASE);CHECK(cuCtxSynchronize());
 if(bad){puts("KEXEC_REQUEST_PRODUCER_MISMATCH");return 5;}
 CHECK(cuMemcpyDtoH_v2((char *)record+MODELOS_REQUEST_HEADER,state,arena));
 memcpy(r->magic,MODELOS_REQUEST_MAGIC,8);r->version=1;r->header_bytes=MODELOS_REQUEST_HEADER;
 r->arena_bytes=arena;r->layout_tag=REQUEST_LAYOUT_TAG;r->old_gpu_va=state;
 r->instance_generation=r->request_generation=1;r->model_fnv=model_fnv;r->cubin_fnv=cubin_fnv;
 r->state_fnv=modelos_request_fnv((char *)record+MODELOS_REQUEST_HEADER,arena);
 r->case_id=0;r->emitted=emitted;r->position=position;r->history_count=position;r->next_token=result;r->capacity=Q_MAX_SEQ;
 r->header_fnv=modelos_request_header_fnv(record);
 FILE *f=fopen(argv[3],"wb");if(!f||fwrite(record,1,file_bytes,f)!=file_bytes||fclose(f))return 6;
 printf("KEXEC_REQUEST_CHECKPOINT_READY emitted=%u position=%u next=%u arena=%zu old_gpu_va=0x%llx state_fnv=%08x snapshot_ns=%llu\n",emitted,position,result,arena,state,r->state_fnv,(unsigned long long)(now_ns()-snapshot_start));
 CHECK(cuMemFree_v2(state));CHECK(cuMemFree_v2(weights));CHECK(cuMemFreeHost(host));CHECK(cuMemFreeHost(record));
 CHECK(cuModuleUnload(module));CHECK(cuCtxDestroy_v2(ctx));
 puts("KEXEC_REQUEST_PRODUCER_PASS context_released=1");return 0;
}
