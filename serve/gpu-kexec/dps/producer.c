// SPDX-License-Identifier: MIT
/* Full Linux only. ModelOS reuses the already loaded resident code and mappings. */
#include "../request-cuda.h"
#include "handoff.h"
#include "cases.h"
API(cuFuncSetAttribute,(void *,int,int));
int main(int argc,char **argv)
{
 setbuf(stdout,NULL);if(argc!=5)return 2;
 size_t model_bytes;void *model=map_file(argv[1],&model_bytes);
 if(model==MAP_FAILED||model_bytes!=1192235008ULL||memcmp(model,"MOSQ3B1",7))return 2;
 void *lib=dlopen("libcuda.so.1",RTLD_NOW),*ctx,*module,*kernel,*host;
 if(!lib){puts(dlerror());return 1;}
 LOAD(cuInit);LOAD(cuDeviceGet);LOAD(cuCtxCreate_v2);LOAD(cuModuleLoad);LOAD(cuModuleGetFunction);
 LOAD(cuMemHostAlloc);LOAD(cuMemHostGetDevicePointer_v2);LOAD(cuMemAlloc_v2);
 LOAD(cuMemcpyHtoD_v2);LOAD(cuMemsetD32_v2);LOAD(cuLaunchKernel);LOAD(cuFuncSetAttribute);
 int device;deviceptr weights,state,logits,queue_gpu;
 CHECK(cuInit(0));CHECK(cuDeviceGet(&device,0));CHECK(cuCtxCreate_v2(&ctx,8,device));
 CHECK(cuModuleLoad(&module,argv[2]));CHECK(cuModuleGetFunction(&kernel,module,"qwen_dps_resident"));
 CHECK(cuFuncSetAttribute(kernel,8,81920));
 CHECK(cuMemHostAlloc(&host,4096,2));CHECK(cuMemHostGetDevicePointer_v2(&queue_gpu,host,0));memset(host,0,4096);
 CHECK(cuMemAlloc_v2(&weights,model_bytes));CHECK(cuMemcpyHtoD_v2(weights,model,model_bytes));
 CHECK(cuMemAlloc_v2(&state,64UL<<20));CHECK(cuMemsetD32_v2(state,0,(64UL<<20)/4));logits=state+0x3c00000;
 void *args[]={&queue_gpu,&weights,&state,&logits};
 CHECK(cuLaunchKernel(kernel,170,1,1,320,1,1,81920,NULL,args,NULL));
 volatile uint32_t *q=host;unsigned serial=0;
 for(unsigned repeat=0;repeat<4;repeat++)for(unsigned c=0;c<6;c++){
  const struct dps_case *tc=&dps_cases[c];uint32_t ids[128];uint64_t begin=now_ns(),deadline,gpu_begin,gpu_end,elapsed;
  for(unsigned i=0;i<tc->inputs;i++)q[128+i]=tc->input[i];
  q[2]=tc->inputs;q[3]=tc->outputs;__atomic_store_n(q,++serial,__ATOMIC_RELEASE);
  deadline=now_ns()+10000000000ULL;
  while(__atomic_load_n(q+1,__ATOMIC_ACQUIRE)!=serial){if(now_ns()>deadline){printf("KEXEC_DPS_SOURCE_TIMEOUT serial=%u ack=%u\n",serial,q[1]);return 4;}usleep(10);}
  for(unsigned i=0;i<tc->outputs;i++)ids[i]=q[512+i];
  gpu_begin=*(volatile uint64_t *)(q+12);gpu_end=*(volatile uint64_t *)(q+14);elapsed=now_ns()-begin;
  if(q[5]||memcmp(ids,tc->output,tc->outputs*sizeof(uint32_t))){printf("KEXEC_DPS_SOURCE_MISMATCH case=%u repeat=%u\n",c,repeat);return 5;}
  printf("KEXEC_DPS_REQUEST os=linux case=%u repeat=%u count=%u elapsed_ns=%llu gpu_ns=%llu ids=",c,repeat,tc->outputs,(unsigned long long)elapsed,(unsigned long long)(gpu_end-gpu_begin));
  for(unsigned i=0;i<tc->outputs;i++)printf("%s%u",i?",":"",ids[i]);
  puts("");
 }
 puts("KEXEC_DPS_QUIESCE_BEGIN");
 struct dps_handoff h={0};uint64_t entry=0;int fd=open("/proc/self/pagemap",O_RDONLY);
 if(fd<0||((uintptr_t)host&4095)||pread(fd,&entry,8,((uintptr_t)host/4096)*8)!=8||!(entry&(1ULL<<63))||!(entry&((1ULL<<55)-1)))return 6;
 close(fd);memcpy(h.magic,DPS_MAGIC,8);h.version=1;h.bytes=sizeof(h);h.queue_phys=(entry&((1ULL<<55)-1))*4096;h.serial=serial;
 h.copy_mode=!strcmp(argv[3],"emulated");h.checksum=dps_checksum(&h);
 char temporary[256];snprintf(temporary,sizeof(temporary),"%s.tmp",argv[4]);
 FILE *f=fopen(temporary,"wb");if(!f||fwrite(&h,1,sizeof(h),f)!=sizeof(h)||fclose(f)||rename(temporary,argv[4]))return 7;
 printf("KEXEC_DPS_PARKED queue_phys=%llx serial=%u copy=%u context_released=0\n",h.queue_phys,serial,h.copy_mode);
 for(;;)pause();
}
