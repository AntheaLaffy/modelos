// SPDX-License-Identifier: MIT
/* Full Linux only. Leave the original context, allocations and kernel alive. */
#include "request-cuda.h"
#include "resident.h"
int main(int argc,char **argv)
{
 setbuf(stdout,NULL);if(argc!=4)return 2;
 size_t model_bytes;void *model=map_file(argv[1],&model_bytes);
 if(model==MAP_FAILED||model_bytes!=1192235008ULL||memcmp(model,"MOSQ3B1",7)||modelos_request_fnv(model,model_bytes)!=0x4f3d5733U)return 2;
 void *lib=dlopen("libcuda.so.1",RTLD_NOW),*ctx,*module,*kernel,*host;
 if(!lib){puts(dlerror());return 1;}
 LOAD(cuInit);LOAD(cuDeviceGet);LOAD(cuCtxCreate_v2);LOAD(cuModuleLoad);LOAD(cuModuleGetFunction);
 LOAD(cuMemHostAlloc);LOAD(cuMemHostGetDevicePointer_v2);LOAD(cuMemAlloc_v2);
 LOAD(cuMemcpyHtoD_v2);LOAD(cuMemsetD32_v2);LOAD(cuLaunchKernel);
 int device;deviceptr weights,state,logits,queue_gpu;
 CHECK(cuInit(0));CHECK(cuDeviceGet(&device,0));CHECK(cuCtxCreate_v2(&ctx,8,device));
 CHECK(cuModuleLoad(&module,argv[2]));CHECK(cuModuleGetFunction(&kernel,module,"qwen_persistent"));
 CHECK(cuMemHostAlloc(&host,4096,2));CHECK(cuMemHostGetDevicePointer_v2(&queue_gpu,host,0));memset(host,0,4096);
 CHECK(cuMemAlloc_v2(&weights,model_bytes));CHECK(cuMemcpyHtoD_v2(weights,model,model_bytes));
 CHECK(cuMemAlloc_v2(&state,64UL<<20));CHECK(cuMemsetD32_v2(state,0,(64UL<<20)/4));logits=state+0x3c00000;
 void *args[]={&queue_gpu,&weights,&state,&logits};
 CHECK(cuLaunchKernel(kernel,1,1,1,32,1,1,0,NULL,args,NULL));
 volatile uint32_t *q=host;unsigned serial=0,result=0,position=0;
 for(unsigned i=0;i<l1_cases[0].inputs;i++)if(step(q,&serial,l1_cases[0].input[i],position++,&result))return 4;
 for(unsigned i=0;i<8;i++){
  printf("KEXEC_LIVE_SOURCE_TOKEN index=%u token=%u expected=%u\n",i,result,l1_cases[0].output[i]);
  if(result!=l1_cases[0].output[i])return 5;
  if(i+1<8&&step(q,&serial,result,position++,&result))return 4;
 }
 puts("KEXEC_LIVE_QUIESCE_BEGIN");
 struct live_handoff h={0};uint64_t entry=0;
 int fd=open("/proc/self/pagemap",O_RDONLY);
 if(fd<0||((uintptr_t)host&4095)||pread(fd,&entry,8,((uintptr_t)host/4096)*8)!=8||!(entry&(1ULL<<63))||!(entry&((1ULL<<55)-1)))return 6;
 close(fd);
 memcpy(h.magic,LIVE_MAGIC,8);h.version=1;h.bytes=sizeof(h);h.mode=1;h.generation=1;
 h.queue_phys=(entry&((1ULL<<55)-1))*4096;h.queue_gpu=queue_gpu;
 h.serial=serial;h.emitted=8;h.position=position;h.next_token=result;
 for(unsigned i=0;i<6;i++)h.queue[i]=q[i];
 h.checksum=live_checksum(&h);
 char temporary[256];snprintf(temporary,sizeof(temporary),"%s.tmp",argv[3]);
 FILE *f=fopen(temporary,"wb");if(!f||fwrite(&h,1,sizeof(h),f)!=sizeof(h)||fclose(f)||rename(temporary,argv[3]))return 7;
 printf("KEXEC_LIVE_PARKED queue_phys=%llx queue_gpu=%llx serial=%u position=%u next=%u generation=1 context_released=0\n",h.queue_phys,h.queue_gpu,serial,position,result);
 for(;;)pause();
}
