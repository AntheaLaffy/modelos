// SPDX-License-Identifier: MIT
/* Full-stack recording workload; no component is reused inside ModelOS. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <time.h>
#include <unistd.h>
typedef unsigned long long deviceptr;
#define API(name,args) static int (*name) args
API(cuInit,(unsigned));API(cuDeviceGet,(int *,int));
API(cuCtxCreate_v2,(void **,unsigned,int));
API(cuModuleLoad,(void **,const char *));API(cuModuleGetFunction,(void **,void *,const char *));
API(cuMemHostAlloc,(void **,size_t,unsigned));API(cuMemHostGetDevicePointer_v2,(deviceptr *,void *,unsigned));
API(cuLaunchKernel,(void *,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,void *,void **,void **));
API(cuCtxSynchronize,(void));API(cuMemFreeHost,(void *));
API(cuModuleUnload,(void *));API(cuCtxDestroy_v2,(void *));
static void (*checkpoint)(const char *);
#define LOAD(n) do{*(void **)(&n)=dlsym(lib,#n);if(!n){printf("MISSING %s\n",#n);return 2;}}while(0)
#define CHECK(c) do{int s=(c);printf("L1_CALL %s status=%d\n",#c,s);if(s)return 3;}while(0)
static void point(const char *name){if(checkpoint)checkpoint(name);printf("L1_PHASE %s\n",name);}
int main(void)
{
 setbuf(stdout,NULL);
 void *lib=dlopen("libcuda.so.1",RTLD_NOW),*ctx,*module,*kernel,*host;
 if(!lib){printf("LIBCUDA_ERROR %s\n",dlerror());return 1;}
 *(void **)(&checkpoint)=dlsym(RTLD_DEFAULT,"l1_checkpoint");
 LOAD(cuInit);LOAD(cuDeviceGet);LOAD(cuCtxCreate_v2);LOAD(cuModuleLoad);LOAD(cuModuleGetFunction);
 LOAD(cuMemHostAlloc);LOAD(cuMemHostGetDevicePointer_v2);LOAD(cuLaunchKernel);LOAD(cuCtxSynchronize);
 LOAD(cuMemFreeHost);LOAD(cuModuleUnload);LOAD(cuCtxDestroy_v2);
 int device;deviceptr gpu;
 CHECK(cuInit(0));CHECK(cuDeviceGet(&device,0));CHECK(cuCtxCreate_v2(&ctx,8,device));point("context-created");
 CHECK(cuModuleLoad(&module,"/persistent.cubin"));CHECK(cuModuleGetFunction(&kernel,module,"persistent"));
 CHECK(cuMemHostAlloc(&host,4096,2));CHECK(cuMemHostGetDevicePointer_v2(&gpu,host,0));
 volatile uint32_t *q=host;for(unsigned i=0;i<1024;i++)q[i]=0xdeadbeef;q[0]=q[1]=0;
 printf("L1_QUEUE host=%p gpu=0x%llx bytes=4096\n",host,gpu);point("cubin-and-queue-ready");
 void *args[]={&gpu};CHECK(cuLaunchKernel(kernel,1,1,1,32,1,1,0,NULL,args,NULL));point("persistent-launched-idle");
 __atomic_store_n(&q[0],1,__ATOMIC_RELEASE);
 struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);time_t deadline=t.tv_sec+10;
 while(__atomic_load_n(&q[1],__ATOMIC_ACQUIRE)!=1){clock_gettime(CLOCK_MONOTONIC,&t);if(t.tv_sec>deadline){puts("L1_QUEUE_TIMEOUT");return 4;}usleep(100);}
 int bad=0;for(unsigned i=0;i<32;i++)if(q[16+i]!=3*i+7)bad=1;
 point("request-complete");__atomic_store_n(&q[0],2,__ATOMIC_RELEASE);
 CHECK(cuCtxSynchronize());point("synchronized");
 if(bad){puts("L1_PERSISTENT_MISMATCH");return 5;}
 puts("L1_PERSISTENT_PASS requests=1 words=32 first=7 last=100");
 CHECK(cuMemFreeHost(host));CHECK(cuModuleUnload(module));CHECK(cuCtxDestroy_v2(ctx));point("released");
 return 0;
}
