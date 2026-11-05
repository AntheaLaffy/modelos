// SPDX-License-Identifier: MIT
/* Full-Linux matched-kexec receiver; same cubin/arithmetic as ModelOS. */
#include "request-cuda.h"
API(cuModuleLoadData,(void **,const void *));
struct image_manifest {
 char magic[8];uint64_t weights_bytes,cubin_offset,cubin_bytes;
 uint32_t weights_fnv,cubin_fnv,old_client,old_device,old_subdevice,mode;
 uint64_t producer_tsc;
};
static void phase(const char *name){printf("KEXEC_LINUX_PHASE name=%s uptime_ns=%llu\n",name,(unsigned long long)now_ns());}
static void *map_region(const char *name,size_t bytes)
{int fd=open(name,O_RDONLY);if(fd<0)return MAP_FAILED;void *p=mmap(NULL,bytes,PROT_READ,MAP_SHARED,fd,0);close(fd);return p;}
static int reject(const char *why){printf("KEXEC_REQUEST_REJECT reason=%s receiver=linux\n",why);return 4;}
int main(void)
{
 setbuf(stdout,NULL);phase("client-entry");
 const size_t image_bytes=1280UL<<20;
 const unsigned char *image=map_region("/dev/kexec-image",image_bytes);
 const unsigned char *request=map_region("/dev/kexec-request",MODELOS_REQUEST_REGION);
 if(image==MAP_FAILED||request==MAP_FAILED)return reject("region-map");
 const struct image_manifest *m=(const void *)(image+image_bytes-4096);
 const struct modelos_kho_request *r=(const void *)request;
 if(memcmp(m->magic,"Q3KHO001",8)||m->weights_bytes!=1192235008ULL||m->cubin_offset>image_bytes-4096||m->cubin_bytes>image_bytes-4096-m->cubin_offset||m->mode!=1)return reject("image-header");
 if(m->weights_fnv!=0x4f3d5733||m->cubin_fnv!=0x54dea11a||modelos_request_fnv(image,m->weights_bytes)!=m->weights_fnv||modelos_request_fnv(image+m->cubin_offset,m->cubin_bytes)!=m->cubin_fnv)return reject("image-fnv");
 phase("image-validated");
 if(memcmp(r->magic,MODELOS_REQUEST_MAGIC,8)||r->version!=1||r->header_bytes!=MODELOS_REQUEST_HEADER)return reject("header");
 if(r->arena_bytes!=q_arena_bytes(Q_MAX_SEQ)||r->layout_tag!=REQUEST_LAYOUT_TAG||r->capacity!=Q_MAX_SEQ)return reject("layout");
 if(r->header_fnv!=modelos_request_header_fnv(request))return reject("header-fnv");
 if(r->state_fnv!=modelos_request_fnv(request+MODELOS_REQUEST_HEADER,r->arena_bytes))return reject("state-fnv");
 if(r->model_fnv!=m->weights_fnv||r->cubin_fnv!=m->cubin_fnv||r->case_id||(r->emitted!=8&&r->emitted!=32)||r->position!=l1_cases[0].inputs+r->emitted-1||r->history_count!=r->position||r->next_token!=l1_cases[0].output[r->emitted-1]||!r->instance_generation||!r->request_generation)return reject("cursor");
 for(unsigned i=0;i<r->history_count;i++)if(r->history[i]!=(i<l1_cases[0].inputs?l1_cases[0].input[i]:l1_cases[0].output[i-l1_cases[0].inputs]))return reject("history");
 for(unsigned i=0;i<r->emitted;i++)if(r->emitted_ids[i]!=l1_cases[0].output[i])return reject("outputs");
 printf("KEXEC_LINUX_VALIDATED kho_boot=1 arena=%llu emitted=%u position=%u next=%u generation=%llu state_fnv=%08x\n",(unsigned long long)r->arena_bytes,r->emitted,r->position,r->next_token,(unsigned long long)r->request_generation,r->state_fnv);
 phase("state-validated");
 void *lib=dlopen("libcuda.so.1",RTLD_NOW),*ctx,*module,*kernel,*host;
 if(!lib){puts(dlerror());return 1;}
 LOAD(cuInit);LOAD(cuDeviceGet);LOAD(cuCtxCreate_v2);LOAD(cuModuleLoadData);LOAD(cuModuleGetFunction);
 LOAD(cuMemHostAlloc);LOAD(cuMemHostGetDevicePointer_v2);LOAD(cuMemAlloc_v2);LOAD(cuMemFree_v2);
 LOAD(cuMemcpyHtoD_v2);LOAD(cuMemsetD32_v2);LOAD(cuLaunchKernel);LOAD(cuCtxSynchronize);
 LOAD(cuMemFreeHost);LOAD(cuModuleUnload);LOAD(cuCtxDestroy_v2);
 int device;deviceptr weights,state,logits,queue_gpu;
 CHECK(cuInit(0));phase("cu-init");CHECK(cuDeviceGet(&device,0));CHECK(cuCtxCreate_v2(&ctx,8,device));phase("context-created");
 CHECK(cuModuleLoadData(&module,image+m->cubin_offset));CHECK(cuModuleGetFunction(&kernel,module,"qwen_persistent"));phase("cubin-loaded");
 CHECK(cuMemHostAlloc(&host,4096,2));CHECK(cuMemHostGetDevicePointer_v2(&queue_gpu,host,0));memset(host,0,4096);
 CHECK(cuMemAlloc_v2(&weights,m->weights_bytes));CHECK(cuMemcpyHtoD_v2(weights,image,m->weights_bytes));phase("weights-ready");
 CHECK(cuMemAlloc_v2(&state,64UL<<20));CHECK(cuMemsetD32_v2(state,0,(64UL<<20)/4));CHECK(cuMemcpyHtoD_v2(state,request+MODELOS_REQUEST_HEADER,r->arena_bytes));logits=state+0x3c00000;
 printf("KEXEC_LINUX_ARENA old_gpu_va=0x%llx new_gpu_va=0x%llx bytes=%llu zeroed=1 copied=1\n",(unsigned long long)r->old_gpu_va,state,(unsigned long long)r->arena_bytes);phase("state-ready");
 void *args[]={&queue_gpu,&weights,&state,&logits};CHECK(cuLaunchKernel(kernel,1,1,1,32,1,1,0,NULL,args,NULL));phase("persistent-launched");
 volatile uint32_t *q=host;unsigned serial=0,result=0,token=r->next_token;int bad=0;
 for(unsigned i=r->emitted;i<r->emitted+MODELOS_REQUEST_CONTINUE;i++){
  if(step(q,&serial,token,r->position+i-r->emitted,&result)){bad=1;break;}
  printf("KEXEC_REQUEST_TOKEN index=%u token=%u expected=%u position=%u receiver=linux\n",i,result,l1_cases[0].output[i],r->position+i-r->emitted);
  if(result!=l1_cases[0].output[i]){bad=1;break;}
  if(i==r->emitted)printf("KEXEC_FIRST_TOKEN token=%u expected=%u index=%u receiver=linux uptime_ns=%llu\n",result,l1_cases[0].output[i],i,(unsigned long long)now_ns());
  token=result;
 }
 __atomic_store_n(q,0xffffffffU,__ATOMIC_RELEASE);CHECK(cuCtxSynchronize());
 CHECK(cuMemFree_v2(state));CHECK(cuMemFree_v2(weights));CHECK(cuMemFreeHost(host));CHECK(cuModuleUnload(module));CHECK(cuCtxDestroy_v2(ctx));
 if(bad)return 5;
 puts("KEXEC_LINUX_RELEASE status=0 drained=1 context_released=1");
 printf("KEXEC_REQUEST_PASS mode=restore emitted=%u position=%u tokens=8 gpu_steps=8 receiver=linux\n",r->emitted,r->position);return 0;
}
