// SPDX-License-Identifier: MIT
/* Tuned Linux control: same Rust core, image, phases, buffers and TCP protocol. */
#define _GNU_SOURCE
#include <cuda.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include "core.h"
#include "../qwen.h"
#include <stddef.h>
#include "linux-image.h"
extern CUresult cuCtxCreate_v2(CUcontext *,unsigned,CUdevice);
#define API(n) static __typeof__(&n) p_##n
API(cuInit);API(cuDeviceGet);API(cuCtxCreate_v2);API(cuCtxDestroy_v2);
API(cuMemcpyDtoDAsync_v2);API(cuModuleLoad);API(cuModuleGetFunction);API(cuMemHostAlloc);API(cuMemHostGetDevicePointer_v2);
API(cuMemAlloc_v2);API(cuMemcpyHtoD_v2);API(cuMemsetD32_v2);
API(cuStreamCreate);API(cuStreamBeginCapture_v2);API(cuStreamEndCapture);
API(cuLaunchKernel);API(cuGraphInstantiateWithFlags);API(cuGraphUpload);API(cuStreamSynchronize);API(cuGraphLaunch);
#define LOAD(n) do {*(void **)(&p_##n)=dlsym(lib,#n);if(!p_##n)return -1;}while(0)
#define GPU(x) do {if((x)!=CUDA_SUCCESS)return -1;}while(0)
static CUcontext ctx;static CUdeviceptr weights,state;
static CUstream stream;static CUgraphExec graphs[8][2];static volatile u32 *queues[8];
static u32 prompts[8][1024],serial;
static CUgraphExec prefix_graphs[7][2];
static u64 now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec*1000000000ULL+t.tv_nsec;}
static int upload(const char *path,u64 offset,u64 bytes){
 int fd=open(path,O_RDONLY);if(fd<0)return -1;struct stat st;if(fstat(fd,&st)||st.st_size<(off_t)bytes){close(fd);return -1;}
 void *p=mmap(NULL,bytes,PROT_READ,MAP_PRIVATE,fd,0);if(p==MAP_FAILED){close(fd);return -1;}
 int ret=p_cuMemcpyHtoD_v2(weights+offset,p,bytes);munmap(p,bytes);close(fd);return ret? -1:0;
}
int mos_engine_load(void){
 void *lib=dlopen("libcuda.so.1",RTLD_NOW);if(!lib)return -1;
 LOAD(cuInit);LOAD(cuDeviceGet);LOAD(cuCtxCreate_v2);LOAD(cuCtxDestroy_v2);
 LOAD(cuMemcpyDtoDAsync_v2);LOAD(cuModuleLoad);LOAD(cuModuleGetFunction);LOAD(cuMemHostAlloc);LOAD(cuMemHostGetDevicePointer_v2);
 LOAD(cuMemAlloc_v2);LOAD(cuMemcpyHtoD_v2);LOAD(cuMemsetD32_v2);
 LOAD(cuStreamCreate);LOAD(cuStreamBeginCapture_v2);LOAD(cuStreamEndCapture);LOAD(cuLaunchKernel);
 LOAD(cuGraphInstantiateWithFlags);LOAD(cuGraphUpload);LOAD(cuStreamSynchronize);LOAD(cuGraphLaunch);
 CUdevice device;GPU(p_cuInit(0));GPU(p_cuDeviceGet(&device,0));GPU(p_cuCtxCreate_v2(&ctx,8,device));
 GPU(p_cuMemAlloc_v2(&weights,1193283584UL));GPU(p_cuMemAlloc_v2(&state,8UL*512*1024*1024));
 for(unsigned i=0;i<sizeof(blobs)/sizeof(blobs[0]);i++)if(upload(blobs[i].path,blobs[i].offset,blobs[i].bytes))return -1;
 CUmodule decode,prefill;CUfunction kernels[4];GPU(p_cuModuleLoad(&decode,DECODE_CUBIN));GPU(p_cuModuleLoad(&prefill,PREFILL_CUBIN));
 const char *names[]={"alpin_relayout","alpin_layers","alpin_head","qwen_parallel"};
 for(unsigned i=0;i<4;i++)GPU(p_cuModuleGetFunction(&kernels[i],i==3?prefill:decode,names[i]));
 GPU(p_cuStreamCreate(&stream,CU_STREAM_NON_BLOCKING));
 for(unsigned a=0;a<8;a++){
  void *host;CUdeviceptr queue,arena=state+a*(512UL<<20),logits=arena+0x1e000000;
  GPU(p_cuMemHostAlloc(&host,65536,CU_MEMHOSTALLOC_DEVICEMAP));GPU(p_cuMemHostGetDevicePointer_v2(&queue,host,0));
  memset(host,0,65536);queues[a]=host;void *args[]={&queue,&weights,&arena,&logits};
  for(unsigned phase=0;phase<2;phase++){
   CUgraph graph;GPU(p_cuStreamBeginCapture_v2(stream,CU_STREAM_CAPTURE_MODE_THREAD_LOCAL));
   for(unsigned k=phase?0:3;k<(phase?3:4);k++)GPU(p_cuLaunchKernel(kernels[k],geometry[k][0],1,1,geometry[k][1],1,1,0,stream,args,NULL));
   GPU(p_cuStreamEndCapture(stream,&graph));GPU(p_cuGraphInstantiateWithFlags(&graphs[a][phase],graph,0));
   GPU(p_cuGraphUpload(graphs[a][phase],stream));
  }
 }
 GPU(p_cuStreamSynchronize(stream));return 0;
}
int mos_engine_reserve(const struct mos_work *w,const u32 *prompt){
 memcpy(prompts[w->handle.slot],prompt,w->count*4);
 GPU(p_cuMemsetD32_v2(state+w->handle.slot*(512UL<<20)+0x1d100000,0,82));return 0;
}
int mos_engine_batch(u32 phase,const struct mos_work *w,u32 *out){
 volatile u32 *q=queues[w->handle.slot];unsigned n=phase?0:w->count-w->position;if(n>64)n=64;
 q[9]=0;q[7]=n;q[8]=!phase&&w->position+n==w->count;q[2]=w->token;q[3]=w->position;
 for(unsigned i=0;i<n;i++)q[2048+i]=prompts[w->handle.slot][w->position+i];
 q[0]=++serial;__atomic_thread_fence(__ATOMIC_SEQ_CST);
 GPU(p_cuGraphLaunch(graphs[w->handle.slot][phase],stream));GPU(p_cuStreamSynchronize(stream));
 if(q[5])return -1;
 *out=n&&!q[8]?0:q[4];return 0;
}
int mos_engine_release(const struct mos_work *w){(void)w;return 0;}
int mos_engine_prefix(u32 op,const struct mos_work *w){
 const u64 stride=2048UL*1024*4,bytes=64UL*1024*4;
 const u64 offset=offsetof(struct q_state,kv)+(2048-Q_MAX_SEQ)*4;
 if(op==0){
  // D2D Graph is Linux's tuned copy control. No model arithmetic changes.
  for(unsigned a=0;a<7;a++)for(unsigned direction=0;direction<2;direction++){
   CUgraph graph;GPU(p_cuStreamBeginCapture_v2(stream,CU_STREAM_CAPTURE_MODE_THREAD_LOCAL));
   unsigned src=direction?7:a,dst=direction?a:7;
   for(unsigned plane=0;plane<56;plane++)GPU(p_cuMemcpyDtoDAsync_v2(state+dst*(512UL<<20)+offset+plane*stride,state+src*(512UL<<20)+offset+plane*stride,bytes,stream));
   GPU(p_cuStreamEndCapture(stream,&graph));GPU(p_cuGraphInstantiateWithFlags(&prefix_graphs[a][direction],graph,0));GPU(p_cuGraphUpload(prefix_graphs[a][direction],stream));
  }GPU(p_cuStreamSynchronize(stream));return 0;
 }
 if(op==3)return 0;
 if(w->handle.slot>=7)return -1;
 GPU(p_cuGraphLaunch(prefix_graphs[w->handle.slot][op==2],stream));GPU(p_cuStreamSynchronize(stream));return 0;
}
int mos_engine_unload(void){GPU(p_cuCtxDestroy_v2(ctx));return 0;}
void mos_panic(void){abort();}
struct header {u32 magic,op,id,arg;};
struct client {int fd;unsigned have,need;u64 session;bool active;struct mos_handle h;u32 id;unsigned char input[4120];};
static struct client clients[16];
static int writeall(int fd,const void *p,unsigned n){
 while(n){int r=send(fd,p,n,MSG_NOSIGNAL);if(r<0&&(errno==EAGAIN||errno==EINTR)){struct pollfd f={fd,POLLOUT,0};if(poll(&f,1,10000)>0)continue;return -1;}
  if(r<=0)return -1;
  p=(const char *)p+r;n-=r;}return 0;
}
static int frame(int fd,u32 op,u32 id,u32 arg){struct header h={0x31534f4d,op,id,arg};return writeall(fd,&h,16);}
static void closeclient(struct client *c){close(c->fd);memset(c,0,sizeof(*c));c->fd=-1;}
int main(int argc,char **argv){
 signal(SIGPIPE,SIG_IGN);setbuf(stdout,NULL);
 for(unsigned i=0;i<16;i++)clients[i].fd=-1;
 if(mos_init(argc>1&&!strcmp(argv[1],"round-robin")))return 1;
 if(argc>2&&strcmp(argv[2],"none")&&mos_prefix_configure(!strcmp(argv[2],"device")))return 1;
 int listener=socket(AF_INET,SOCK_STREAM|SOCK_NONBLOCK,0),one=1;
 setsockopt(listener,SOL_SOCKET,SO_REUSEADDR,&one,4);
 struct sockaddr_in addr={.sin_family=AF_INET,.sin_port=htons(7373),.sin_addr.s_addr=htonl(INADDR_ANY)};
 if(bind(listener,(void *)&addr,sizeof(addr))||listen(listener,16))return 2;
 puts("MODEL_OBJECTS ready=1 rust=1 linux_control=1");puts("SERVE_READY port=7373");u64 session=0;bool stop=false;
 while(!stop){
  struct mos_prefix_stats prefix;struct mos_accounting stats;mos_stats(&stats);struct pollfd polls[17]={{listener,POLLIN,0}};
  for(unsigned i=0;i<16;i++)polls[i+1]=(struct pollfd){clients[i].fd,POLLIN,0};
  if(poll(polls,17,stats.live?0:-1)<0&&errno!=EINTR)return 3;
  if(polls[0].revents&POLLIN){int fd=accept4(listener,NULL,NULL,SOCK_NONBLOCK);if(fd>=0){
   unsigned i=0;while(i<16&&clients[i].fd>=0)i++;
   if(i==16)close(fd);else{setsockopt(fd,IPPROTO_TCP,TCP_NODELAY,&one,4);clients[i]=(struct client){.fd=fd,.need=16,.session=++session};}
  }}
  for(unsigned i=0;i<16;i++){
   struct client *c=&clients[i];if(c->fd<0||!(polls[i+1].revents&(POLLIN|POLLHUP|POLLERR)))continue;
   int n=recv(c->fd,c->input+c->have,c->need-c->have,0);
   if(n<=0){if(n<0&&(errno==EAGAIN||errno==EINTR))continue;if(c->active){mos_cancel(c->session,c->h);c->have=0;}else closeclient(c);continue;}
   c->have+=n;if(c->have<c->need)continue;struct header *h=(void *)c->input;
   if(h->magic!=0x31534f4d){if(c->active)mos_cancel(c->session,c->h);else closeclient(c);continue;}
   if(c->active){if(h->op==2&&h->id==c->id)mos_cancel(c->session,c->h);c->have=0;c->need=16;continue;}
   if(h->op==3){mos_stats(&stats);mos_prefix_stats(&prefix);u64 data[]={stats.live,stats.live*(512UL<<20),stats.admitted,stats.released,stats.peak,UINT64_MAX,stats.steps,prefix.hits,prefix.publishes,prefix.skipped_tokens};frame(c->fd,18,h->id,stats.live);writeall(c->fd,data,80);closeclient(c);continue;}
   if(h->op==4){int ret=mos_stop();frame(c->fd,ret?19:17,h->id,ret?-ret:0);if(!ret)stop=true;closeclient(c);continue;}
   if(h->op!=1||!h->arg||h->arg>1024){frame(c->fd,19,h->id,EINVAL);closeclient(c);continue;}
   if(c->need==16){c->need=20+h->arg*4;continue;}
   u32 budget;memcpy(&budget,c->input+16,4);c->id=h->id;
   int ret=mos_admit(c->session,h->id,(void *)(c->input+20),h->arg,budget,now(),&c->h);
   if(ret){frame(c->fd,19,c->id,-ret);closeclient(c);}else{c->active=true;c->have=0;c->need=16;}
  }
  if(stop)break;
  struct mos_event e;int ret=mos_advance(&e);if(ret<0)return 4;if(!ret)continue;
  struct client *c=NULL;for(unsigned i=0;i<16;i++)if(clients[i].active&&clients[i].session==e.session)c=&clients[i];
  if(!c)return 5;
  if(e.cancelled){frame(c->fd,17,c->id,1);if(mos_ack(c->session,c->h,now()))return 6;closeclient(c);continue;}
  if(frame(c->fd,16,c->id,e.token)){mos_cancel(c->session,c->h);continue;}
  if(mos_ack(c->session,c->h,now()))return 7;
  if(e.terminal){frame(c->fd,17,c->id,0);if(mos_ack(c->session,c->h,now()))return 8;closeclient(c);}
 }
 puts("CORE_LINUX_PASS");return 0;
}
