// SPDX-License-Identifier: MIT
/* Ordinary Linux reference only. Never linked into the ModelOS image. */
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
typedef int result;
typedef unsigned long long deviceptr;
#define API(name, args) static result (*name) args
API(cuInit,(unsigned));
API(cuDeviceGet,(int *,int));
API(cuDeviceGetName,(char *,int,int));
API(cuCtxCreate_v2,(void **,unsigned,int));
API(cuModuleLoad,(void **,const char *));
API(cuModuleGetFunction,(void **,void *,const char *));
API(cuMemAlloc_v2,(deviceptr *,size_t));
API(cuMemsetD32_v2,(deviceptr,unsigned,size_t));
API(cuLaunchKernel,(void *,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,void *,void **,void **));
API(cuCtxSynchronize,(void));
API(cuMemcpyDtoH_v2,(void *,deviceptr,size_t));
API(cuMemFree_v2,(deviceptr));
API(cuModuleUnload,(void *));
API(cuCtxDestroy_v2,(void *));
#define LOAD(name) do { *(void **)(&name)=dlsym(lib,#name); if (!name) { fprintf(stderr,"SYMBOL_MISSING %s\n",#name);return 2; } } while(0)
#define CHECK(call) do { int status=(call); printf("CUDA_CALL %s status=%d\n",#call,status);if(status) return 3; } while(0)
int main(void)
{
 void *lib=dlopen("libcuda.so.1",RTLD_NOW),*ctx,*module,*kernel;
 deviceptr output; int device; char name[256]; uint32_t actual[32];
 setbuf(stdout,NULL);
 if(!lib){fprintf(stderr,"LIBCUDA_ERROR %s\n",dlerror());return 1;}
 LOAD(cuInit);LOAD(cuDeviceGet);LOAD(cuDeviceGetName);LOAD(cuCtxCreate_v2);
 LOAD(cuModuleLoad);LOAD(cuModuleGetFunction);LOAD(cuMemAlloc_v2);LOAD(cuMemsetD32_v2);
 LOAD(cuLaunchKernel);LOAD(cuCtxSynchronize);LOAD(cuMemcpyDtoH_v2);
 LOAD(cuMemFree_v2);LOAD(cuModuleUnload);LOAD(cuCtxDestroy_v2);
 CHECK(cuInit(0));CHECK(cuDeviceGet(&device,0));
 CHECK(cuDeviceGetName(name,sizeof(name),device));printf("REFERENCE_GPU %s\n",name);
 CHECK(cuCtxCreate_v2(&ctx,0,device));CHECK(cuModuleLoad(&module,"/smoke.cubin"));
 CHECK(cuModuleGetFunction(&kernel,module,"smoke"));CHECK(cuMemAlloc_v2(&output,sizeof(actual)));
 CHECK(cuMemsetD32_v2(output,0xdeadbeef,32));
 void *args[]={&output};
 CHECK(cuLaunchKernel(kernel,1,1,1,32,1,1,0,NULL,args,NULL));
 CHECK(cuCtxSynchronize());CHECK(cuMemcpyDtoH_v2(actual,output,sizeof(actual)));
 for(unsigned i=0;i<32;i++) if(actual[i]!=3*i+7){printf("REFERENCE_MISMATCH i=%u actual=%u\n",i,actual[i]);return 4;}
 printf("REFERENCE_COMPUTE_PASS words=32 first=%u last=%u\n",actual[0],actual[31]);
 if(getenv("KEXEC_KEEP_CONTEXT")){FILE *f=fopen("/tmp/context-ready","w");if(!f)return 5;fputs("ready\n",f);fclose(f);puts("KEXEC_REFERENCE_CONTEXT_HELD");for(;;)sleep(1);}
 CHECK(cuMemFree_v2(output));CHECK(cuModuleUnload(module));CHECK(cuCtxDestroy_v2(ctx));
 return 0;
}
