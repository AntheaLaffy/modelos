// SPDX-License-Identifier: MIT
/* Full-stack reference only. ModelOS consumes cubins/typed nodes, never this API. */
#define _GNU_SOURCE
#include <cuda.h>
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <time.h>
static int timing;
static uint64_t ticks(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return (uint64_t)t.tv_sec*1000000000ULL+t.tv_nsec;}
#include "launch-golden.h"
extern CUresult cuCtxCreate_v2(CUcontext *,unsigned,CUdevice);
#define API(n) static __typeof__(&n) p_##n
API(cuDeviceGetAttribute);API(cuOccupancyMaxActiveBlocksPerMultiprocessor);API(cuInit);API(cuDeviceGet);API(cuCtxCreate_v2);API(cuCtxDestroy_v2);
API(cuModuleLoad);API(cuModuleGetFunction);API(cuFuncGetAttribute);API(cuFuncSetAttribute);
API(cuMemHostAlloc);API(cuMemHostGetDevicePointer_v2);API(cuMemFreeHost);
API(cuMemAlloc_v2);API(cuMemFree_v2);API(cuMemsetD32_v2);API(cuMemcpyHtoD_v2);API(cuGraphGetEdges_v2);API(cuGraphKernelNodeGetParams_v2);
API(cuLaunchKernel);API(cuStreamCreate);API(cuStreamSynchronize);API(cuStreamDestroy_v2);
API(cuStreamBeginCapture_v2);API(cuStreamEndCapture);API(cuGraphGetNodes);API(cuGraphNodeGetType);
API(cuGraphInstantiateWithFlags);API(cuGraphUpload);API(cuGraphLaunch);API(cuGraphExecDestroy);API(cuGraphDestroy);
static void (*checkpoint)(const char *);
#define LOAD(n) do {void *entry=dlsym(lib,#n);memcpy(&p_##n,&entry,sizeof(entry));if(!p_##n){printf("GRAPH_MISSING %s\n",#n);return 2;}} while(0)
#define CHECK(x) do {int e=(x);if(!timing)printf("GRAPH_CALL %s status=%d\n",#x,e);if(e)return 3;} while(0)
static void point(const char *s){if(timing)return;if(checkpoint)checkpoint(s);printf("GRAPH_PHASE %s\n",s);}
int main(void) {
 setbuf(stdout,NULL);timing=getenv("MEGA_TIMING")!=NULL;void *lib=dlopen("libcuda.so.1",RTLD_NOW);if(!lib)return 1;
 *(void **)(&checkpoint)=dlsym(RTLD_DEFAULT,"l1_checkpoint");
 LOAD(cuDeviceGetAttribute);LOAD(cuOccupancyMaxActiveBlocksPerMultiprocessor);LOAD(cuInit);LOAD(cuDeviceGet);LOAD(cuCtxCreate_v2);LOAD(cuCtxDestroy_v2);LOAD(cuModuleLoad);LOAD(cuModuleGetFunction);LOAD(cuFuncGetAttribute);LOAD(cuFuncSetAttribute);
 LOAD(cuMemHostAlloc);LOAD(cuMemHostGetDevicePointer_v2);LOAD(cuMemFreeHost);LOAD(cuLaunchKernel);LOAD(cuStreamCreate);LOAD(cuStreamSynchronize);LOAD(cuStreamDestroy_v2);
 LOAD(cuStreamBeginCapture_v2);LOAD(cuStreamEndCapture);LOAD(cuGraphGetNodes);LOAD(cuGraphNodeGetType);LOAD(cuGraphInstantiateWithFlags);LOAD(cuGraphUpload);LOAD(cuGraphLaunch);LOAD(cuGraphExecDestroy);LOAD(cuGraphDestroy);
 LOAD(cuMemAlloc_v2);LOAD(cuMemFree_v2);LOAD(cuMemsetD32_v2);LOAD(cuMemcpyHtoD_v2);LOAD(cuGraphGetEdges_v2);LOAD(cuGraphKernelNodeGetParams_v2);
 int parallel=getenv("L1_REFERENCE_WORKLOAD")&&!strcmp(getenv("L1_REFERENCE_WORKLOAD"),"parallel");
 int optim=getenv("L1_REFERENCE_WORKLOAD")&&!strcmp(getenv("L1_REFERENCE_WORKLOAD"),"optim");
 int device_graph=getenv("L1_REFERENCE_WORKLOAD")&&!strcmp(getenv("L1_REFERENCE_WORKLOAD"),"device");
 int qwen=parallel||(getenv("L1_REFERENCE_WORKLOAD")&&!strcmp(getenv("L1_REFERENCE_WORKLOAD"),"qwen"));
 CUdeviceptr weights=0,state=0,logits=0;
 CUdevice device;CUcontext ctx;CUmodule module;CUfunction kernel[5];CUstream stream;CUgraph graph;CUgraphExec executable;
 void *host;CUdeviceptr gpu;const char *names[5];
 int nk=parallel?1:optim?5:3;
 if(parallel){names[0]="qwen_dps_request";}else
 if(optim){names[0]="optim_init";names[1]="optim_tensor";names[2]="optim_flash";names[3]="optim_paged";names[4]="optim_stream";}
 else if(qwen){names[0]="qwen_embed";names[1]="qwen_layers";names[2]="qwen_head";}else{names[0]="graph_seed";names[1]="graph_bias";names[2]="graph_scale";}
 CHECK(p_cuInit(0));CHECK(p_cuDeviceGet(&device,0));CHECK(p_cuCtxCreate_v2(&ctx,8,device));point("graph-context");
 CHECK(p_cuModuleLoad(&module,parallel?"/parallel.cubin":optim?"/launch-optim.cubin":qwen?"/launch-qwen.cubin":"/launch-smoke.cubin"));
 for(int i=0;i<nk;i++){int regs,smem;CHECK(p_cuModuleGetFunction(&kernel[i],module,names[i]));CHECK(p_cuFuncGetAttribute(&regs,CU_FUNC_ATTRIBUTE_NUM_REGS,kernel[i]));CHECK(p_cuFuncGetAttribute(&smem,CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,kernel[i]));CHECK(p_cuFuncSetAttribute(kernel[i],CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,81920));printf("GRAPH_KERNEL name=%s regs=%d smem=%d\n",names[i],regs,smem+81920);}
 CHECK(p_cuMemHostAlloc(&host,65536,CU_MEMHOSTALLOC_DEVICEMAP));CHECK(p_cuMemHostGetDevicePointer_v2(&gpu,host,0));
 printf("GRAPH_QUEUE cpu=%p gpu=0x%llx\n",host,(unsigned long long)gpu);
 memset(host,0,65536);
 if(qwen){
  const char *path="/workspaces/megakernel/qwen3-fp16.bin";int fd=open(path,O_RDONLY);struct stat st;if(fd<0||fstat(fd,&st)||st.st_size!=1192235008)return 6;
  void *model=mmap(NULL,st.st_size,PROT_READ,MAP_PRIVATE,fd,0);if(model==MAP_FAILED)return 6;
  CHECK(p_cuMemAlloc_v2(&weights,st.st_size));CHECK(p_cuMemcpyHtoD_v2(weights,model,st.st_size));munmap(model,st.st_size);close(fd);
  CHECK(p_cuMemAlloc_v2(&state,64UL<<20));logits=state+0x3c00000;if(parallel)CHECK(p_cuMemsetD32_v2(state+0x3b10000,0,82));
  printf("GRAPH_MODEL weights=0x%llx state=0x%llx logits=0x%llx bytes=1192235008\n",weights,state,logits);
 }
 unsigned grid=1,block=32;
 if(parallel){int sms,active;CHECK(p_cuDeviceGetAttribute(&sms,CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,device));CHECK(p_cuOccupancyMaxActiveBlocksPerMultiprocessor(&active,kernel[0],320,81920));grid=sms;block=320;if(active<1)return 11;printf("PARALLEL_GEOMETRY sms=%u grid=%u block=%u active_blocks_per_sm=%d\n",sms,grid,block,active);}
 CHECK(p_cuStreamCreate(&stream,CU_STREAM_NON_BLOCKING));
 point("graph-capture-before");CHECK(p_cuStreamBeginCapture_v2(stream,CU_STREAM_CAPTURE_MODE_THREAD_LOCAL));
 void *args[]={&gpu,&weights,&state,&logits};
 if(optim){uint32_t *q=host;q[64]=2;q[65]=0;q[66]=3;q[67]=1;q[69]=1;q[70]=7;}
 for(int i=0;i<nk;i++)CHECK(p_cuLaunchKernel(kernel[i],grid,1,1,block,1,1,81920,stream,args,NULL));
 CHECK(p_cuStreamEndCapture(stream,&graph));
 CUgraphNode nodes[16];size_t count=16;CHECK(p_cuGraphGetNodes(graph,nodes,&count));printf("GRAPH_NODE_COUNT %zu\n",count);if(count!=(size_t)nk)return 4;
 for(size_t i=0;i<count;i++){CUgraphNodeType type;CHECK(p_cuGraphNodeGetType(nodes[i],&type));printf("GRAPH_NODE index=%zu type=%u opaque=%p\n",i,type,(void *)nodes[i]);}
 CUgraphNode from[16],to[16];size_t edge_count=16;CHECK(p_cuGraphGetEdges_v2(graph,from,to,NULL,&edge_count));
 for(size_t e=0;e<edge_count;e++){size_t f=0,t=0;while(f<count&&nodes[f]!=from[e])f++;while(t<count&&nodes[t]!=to[e])t++;printf("GRAPH_EDGE from=%zu to=%zu\n",f,t);}
 for(size_t i=0;i<count;i++){
  CUDA_KERNEL_NODE_PARAMS_v2 np={0};CHECK(p_cuGraphKernelNodeGetParams_v2(nodes[i],&np));int function=-1;for(int j=0;j<nk;j++)if(np.func==kernel[j])function=j;
  printf("GRAPH_TYPED_NODE index=%zu function=%d grid=%u,%u,%u block=%u,%u,%u shared=%u\n",i,function,np.gridDimX,np.gridDimY,np.gridDimZ,np.blockDimX,np.blockDimY,np.blockDimZ,np.sharedMemBytes);
 }
 point("graph-captured");CHECK(p_cuGraphInstantiateWithFlags(&executable,graph,device_graph?CUDA_GRAPH_INSTANTIATE_FLAG_DEVICE_LAUNCH:0));point("graph-instantiated");
 CHECK(p_cuGraphUpload(executable,stream));CHECK(p_cuStreamSynchronize(stream));point("graph-uploaded");
 CUmodule parent_module=NULL;CUfunction parent=NULL;CUgraph parent_graph=NULL;CUgraphExec parent_exec=NULL;
 if(device_graph){
  point("device-parent-before-load");CHECK(p_cuModuleLoad(&parent_module,"/device-graph-linked.cubin"));CHECK(p_cuModuleGetFunction(&parent,parent_module,"device_graph_parent"));point("device-parent-ready");
  void *parent_args[]={&executable,&gpu};
  CHECK(p_cuStreamBeginCapture_v2(stream,CU_STREAM_CAPTURE_MODE_THREAD_LOCAL));
  CHECK(p_cuLaunchKernel(parent,1,1,1,32,1,1,0,stream,parent_args,NULL));
  CHECK(p_cuStreamEndCapture(stream,&parent_graph));CHECK(p_cuGraphInstantiateWithFlags(&parent_exec,parent_graph,0));CHECK(p_cuGraphUpload(parent_exec,stream));CHECK(p_cuStreamSynchronize(stream));
  printf("DEVICE_GRAPH_HANDLES child=%p parent=%p\n",(void *)executable,(void *)parent_exec);point("device-launch-environment-ready");
 }
 if(optim){
  CHECK(p_cuGraphLaunch(executable,stream));point("optim-issued");CHECK(p_cuStreamSynchronize(stream));point("optim-complete");
  float *f=host;for(unsigned i=0;i<256;i++){int sum=0;for(int k=0;k<16;k++)sum+=((int)((i/16+k)%3)-1)*((int)((k+i%16)%5)-2);if(f[256+i]!=sum)return 9;}
  for(int i=0;i<32;i++){if(f[700+i]!=f[800+i])return 10;printf("OPTIM_ATTENTION index=%d value=%.9g paged=%.9g\n",i,f[700+i],f[800+i]);}
  puts("OPTIM_REFERENCE_PASS tensor=256 flash=32 paged=32");
 }
 if(!qwen&&!optim)for(unsigned launch=0;launch<3;launch++) {
  volatile uint32_t *q=host;for(unsigned i=0;i<32;i++)q[16+i]=0xdeadbeef;
  if(device_graph){CHECK(p_cuGraphLaunch(parent_exec,stream));}else CHECK(p_cuGraphLaunch(executable,stream));char phase[64];snprintf(phase,sizeof(phase),"graph-launch-%u-issued",launch);point(phase);
  CHECK(p_cuStreamSynchronize(stream));snprintf(phase,sizeof(phase),"graph-launch-%u-complete",launch);point(phase);
  if(device_graph&&q[6]!=0){printf("DEVICE_GRAPH_ERROR status=%u\n",q[6]);return 8;}
  for(unsigned i=0;i<32;i++)if(q[16+i]!=6*i+36){printf("GRAPH_BAD launch=%u index=%u got=%u\n",launch,i,q[16+i]);return 5;}
  printf("GRAPH_SMOKE_PASS launch=%u nodes=3 words=32 first=%u last=%u\n",launch,q[16],q[47]);
 }

 if(qwen){
  struct sample {uint64_t cpu,gpu;uint32_t ids[128];} samples[4][6];
  unsigned matched=0,serial=0;volatile uint32_t *q=host;
  for(unsigned repeat=0;repeat<4;repeat++)for(unsigned c=0;c<6;c++){
   q[2]=l1_cases[c].inputs;q[3]=l1_cases[c].outputs;
   for(unsigned i=0;i<q[2];i++)q[128+i]=l1_cases[c].input[i];
   for(unsigned i=0;i<q[3];i++)q[512+i]=0xffffffffU;
   q[0]=++serial;__sync_synchronize();
   point("dps-request-ready");
   uint64_t begin=ticks();CHECK(p_cuGraphLaunch(executable,stream));CHECK(p_cuStreamSynchronize(stream));uint64_t end=ticks();
   point("dps-request-complete");
   samples[repeat][c].cpu=end-begin;
   samples[repeat][c].gpu=*(volatile uint64_t *)(q+14)-*(volatile uint64_t *)(q+12);
   for(unsigned i=0;i<q[3];i++){
    samples[repeat][c].ids[i]=q[512+i];
    if(q[512+i]!=l1_cases[c].output[i]){printf("DPS_BAD repeat=%u case=%u index=%u got=%u expected=%u\n",repeat,c,i,q[512+i],l1_cases[c].output[i]);return 7;}
    matched++;
   }
  }
  for(unsigned repeat=0;repeat<4;repeat++)for(unsigned c=0;c<6;c++){
   printf("FRAMEWORK_LINUX_CASE repeat=%u case=%u input=%u output=%u request_ns=%llu gpu_ns=%llu\n",repeat,c,l1_cases[c].inputs,l1_cases[c].outputs,(unsigned long long)samples[repeat][c].cpu,(unsigned long long)samples[repeat][c].gpu);
   printf("DPS_OUTPUT repeat=%u case=%u ids=",repeat,c);for(unsigned i=0;i<l1_cases[c].outputs;i++)printf("%s%u",i?",":"",samples[repeat][c].ids[i]);puts("");
  }
  printf("DPS_REFERENCE_PASS cases=6 repeats=4 tokens=%u requests=%u\n",matched,serial);
 }

 CHECK(p_cuGraphExecDestroy(executable));CHECK(p_cuGraphDestroy(graph));CHECK(p_cuStreamDestroy_v2(stream));
 CHECK(p_cuMemFreeHost(host));CHECK(p_cuCtxDestroy_v2(ctx));point("released");if(device_graph)puts("DEVICE_GRAPH_PASS launches=3 status=0 words=96");puts("GRAPH_REFERENCE_PASS");return 0;
}
