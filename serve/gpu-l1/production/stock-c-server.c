/* SPDX-License-Identifier: MIT
 * Stock Linux attribution control only. CUDA Driver API, same captured cubins,
 * graph nodes and operands as ModelOS. No Python in the guest request path. */
#define _GNU_SOURCE
#include <assert.h>
#include <dlfcn.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <time.h>
#include <termios.h>
#include <unistd.h>
typedef uint64_t GPU;
typedef void *Handle;
#define API(name,args) static int (*name) args
API(cuInit,(unsigned));API(cuDeviceGet,(int *,int));
API(cuCtxCreate_v2,(Handle *,unsigned,int));API(cuCtxSetCurrent,(Handle));API(cuCtxSynchronize,(void));
API(cuMemAlloc_v2,(GPU *,size_t));API(cuMemcpyHtoD_v2,(GPU,const void *,size_t));
API(cuMemcpyDtoH_v2,(void *,GPU,size_t));API(cuModuleLoad,(Handle *,const char *));
API(cuModuleGetFunction,(Handle *,Handle,const char *));
API(cuFuncSetAttribute,(Handle,int,int));API(cuStreamCreate,(Handle *,unsigned));
API(cuStreamBeginCapture_v2,(Handle,int));API(cuStreamEndCapture,(Handle,Handle *));
API(cuLaunchKernel,(Handle,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,Handle,void **,void **));
API(cuGraphInstantiateWithFlags,(Handle *,Handle,uint64_t));API(cuGraphUpload,(Handle,Handle));
API(cuGraphLaunch,(Handle,Handle));API(cuStreamSynchronize,(Handle));
#define CHECK(expr) do{int e=(expr);if(e){fprintf(stderr,"CUDA %s=%d\n",#expr,e);abort();}}while(0)
struct allocation {GPU old;size_t bytes,offset;GPU gpu;};
struct function {const char *path,*entry;unsigned shared;Handle module,fn;};
struct parameter {unsigned size;unsigned char *data;};
struct node {unsigned function,grid[3],block[3],shared,count;struct parameter *params;};
struct frame {const char *name;unsigned count;struct node *nodes;Handle graph;};
#include "stock-c-plan.h"
static Handle context,stream;
static pthread_mutex_t lock=PTHREAD_MUTEX_INITIALIZER;
static uint64_t admitted,released,steps,prefill_ns,decode_ns;
static unsigned prefix_valid,prefix_key[3],history_count;
static struct {unsigned input;uint64_t elapsed,prefill,decode;} history[64];
static uint64_t ns(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return (uint64_t)t.tv_sec*1000000000+t.tv_nsec;}
static GPU relocate(GPU old){for(unsigned i=0;i<sizeof(allocations)/sizeof(*allocations);i++){struct allocation *a=allocations+i;if(old>=a->old&&old-a->old<a->bytes)return a->gpu+old-a->old;}return old;}
static void prepare(void){
 void *lib=dlopen("libcuda.so.1",RTLD_NOW);assert(lib);
#define LOAD(n) do{*(void **)(&n)=dlsym(lib,#n);assert(n);}while(0)
 LOAD(cuInit);LOAD(cuDeviceGet);LOAD(cuCtxCreate_v2);LOAD(cuCtxSetCurrent);LOAD(cuCtxSynchronize);LOAD(cuMemAlloc_v2);
 LOAD(cuMemcpyHtoD_v2);LOAD(cuMemcpyDtoH_v2);LOAD(cuModuleLoad);LOAD(cuModuleGetFunction);
 LOAD(cuFuncSetAttribute);LOAD(cuStreamCreate);LOAD(cuStreamBeginCapture_v2);LOAD(cuStreamEndCapture);
 LOAD(cuLaunchKernel);LOAD(cuGraphInstantiateWithFlags);LOAD(cuGraphUpload);LOAD(cuGraphLaunch);LOAD(cuStreamSynchronize);
 CHECK(cuInit(0));int dev;CHECK(cuDeviceGet(&dev,0));CHECK(cuCtxCreate_v2(&context,9,dev));CHECK(cuStreamCreate(&stream,1));
 int fd=open(MEMORY_FILE,O_RDONLY);assert(fd>=0);struct stat st;assert(!fstat(fd,&st));
 unsigned char *data=mmap(NULL,st.st_size,PROT_READ,MAP_PRIVATE,fd,0);assert(data!=MAP_FAILED);
 for(unsigned i=0;i<sizeof(allocations)/sizeof(*allocations);i++){struct allocation *a=allocations+i;CHECK(cuMemAlloc_v2(&a->gpu,a->bytes));CHECK(cuMemcpyHtoD_v2(a->gpu,data+a->offset,a->bytes));}
 munmap(data,st.st_size);close(fd);
 for(unsigned i=0;i<sizeof(functions)/sizeof(*functions);i++){
  struct function *f=functions+i;
  for(unsigned j=0;j<i;j++)if(!strcmp(f->path,functions[j].path)){f->module=functions[j].module;break;}
  if(!f->module)CHECK(cuModuleLoad(&f->module,f->path));
  CHECK(cuModuleGetFunction(&f->fn,f->module,f->entry));
  if(f->shared)CHECK(cuFuncSetAttribute(f->fn,8,f->shared));
  CHECK(cuFuncSetAttribute(f->fn,9,32));
 }
 for(unsigned i=0;i<sizeof(frames)/sizeof(*frames);i++){
  struct frame *f=frames+i;CHECK(cuStreamBeginCapture_v2(stream,1));
  for(unsigned j=0;j<f->count;j++){
   struct node *n=f->nodes+j;void **args=calloc(n->count,sizeof(void *));assert(args);
   for(unsigned k=0;k<n->count;k++){
    struct parameter *p=n->params+k;
    /* Read the original buffer so relocation cannot rewrite overlapping words. */
    unsigned char *original=malloc(p->size);assert(original);memcpy(original,p->data,p->size);
    for(unsigned at=0;at+8<=p->size;at+=4){GPU old;memcpy(&old,original+at,8);GPU value=relocate(old);if(old!=value)memcpy(p->data+at,&value,8);}
    free(original);args[k]=p->data;
   }
   CHECK(cuLaunchKernel(functions[n->function].fn,n->grid[0],n->grid[1],n->grid[2],n->block[0],n->block[1],n->block[2],n->shared,stream,args,NULL));free(args);
  }
  Handle graph;CHECK(cuStreamEndCapture(stream,&graph));CHECK(cuGraphInstantiateWithFlags(&f->graph,graph,0));CHECK(cuGraphUpload(f->graph,stream));
 }
 CHECK(cuStreamSynchronize(stream));
}
static struct frame *frame(const char *name){for(unsigned i=0;i<sizeof(frames)/sizeof(*frames);i++)if(!strcmp(frames[i].name,name))return frames+i;return NULL;}
static void upload_metadata(GPU address,const void *data,size_t bytes){CHECK(cuMemcpyHtoD_v2(relocate(address),data,bytes));CHECK(cuCtxSynchronize());}
static uint32_t execute(struct frame *f,int prefill){
 assert(f);uint64_t start=ns();CHECK(cuGraphLaunch(f->graph,stream));CHECK(cuStreamSynchronize(stream));uint64_t duration=ns()-start;
 if(prefill)prefill_ns+=duration;else decode_ns+=duration;steps++;
 uint64_t token;CHECK(cuMemcpyDtoH_v2(&token,relocate(METADATA_GPU),8));assert(token<151936);return token;
}
static int transfer(int fd,void *p,size_t n,int send){while(n){ssize_t got=send?write(fd,p,n):read(fd,p,n);if(got<0&&errno==EINTR)continue;if(got<=0)return -1;p=(char *)p+got;n-=got;}return 0;}
static int reply(int fd,uint32_t op,uint32_t id,uint32_t arg){uint32_t h[]={0x31534f4d,op,id,arg};return transfer(fd,h,sizeof(h),1);}
static void *connection(void *arg){
 int fd=(int)(intptr_t)arg,one=1;setsockopt(fd,IPPROTO_TCP,TCP_NODELAY,&one,sizeof(one));CHECK(cuCtxSetCurrent(context));
 for(;;){
  uint32_t h[4],budget=0,prompt[128];if(transfer(fd,h,16,0)||h[0]!=0x31534f4d)break;
  if(h[1]==5){if(reply(fd,17,h[2],0))break;continue;}
  if(h[1]==3){pthread_mutex_lock(&lock);unsigned tasks=0;DIR *d=opendir("/proc/self/task");assert(d);struct dirent *entry;while((entry=readdir(d)))if(entry->d_name[0]!='.')tasks++;closedir(d);uint64_t a[]={0,0,admitted,released,1,tasks,steps,0,0,0};reply(fd,18,h[2],0);transfer(fd,a,sizeof(a),1);pthread_mutex_unlock(&lock);break;}
  if(h[1]==4){printf("STOCK_C_ACCOUNT prefill_ns=%llu decode_ns=%llu steps=%llu requests=%llu\n",(unsigned long long)prefill_ns,(unsigned long long)decode_ns,(unsigned long long)steps,(unsigned long long)admitted);for(unsigned i=0;i<history_count;i++)printf("STOCK_C_REQUEST input=%u elapsed_ns=%llu prefill_ns=%llu decode_ns=%llu\n",history[i].input,(unsigned long long)history[i].elapsed,(unsigned long long)history[i].prefill,(unsigned long long)history[i].decode);fflush(stdout);(void)tcdrain(STDOUT_FILENO);reply(fd,17,h[2],0);exit(0);}
  if(h[1]!=1||h[3]>128||!h[3]||transfer(fd,&budget,4,0)||!budget||budget>128||transfer(fd,prompt,h[3]*4,0))break;
  pthread_mutex_lock(&lock);admitted++;uint64_t begin=ns(),base_prefill=prefill_ns,base_decode=decode_ns;
  unsigned prefix=prefix_valid&&h[3]>=3&&!memcmp(prefix_key,prompt,12)?3:0;char name[64];snprintf(name,sizeof(name),"prefill_%u_p%u",h[3],prefix);
  struct frame *f=frame(name);if(!f){prefix=0;snprintf(name,sizeof(name),"prefill_%u_p0",h[3]);f=frame(name);}assert(f);
  uint64_t metadata[512]={0};for(unsigned p=0;p<h[3]-prefix;p++){metadata[p]=prompt[p+prefix];metadata[128+p]=p+prefix;metadata[256+p]=p+prefix+1;}
  metadata[385]=h[3]-prefix;metadata[386]=(uint64_t)prefix<<32;upload_metadata(PREFILL_GPU,metadata,sizeof(metadata));
  uint32_t token=execute(f,1);if(!prefix&&h[3]>=3){memcpy(prefix_key,prompt,12);prefix_valid=1;}
  int reason=0;
  for(unsigned p=0;p<budget;p++){
   if(reply(fd,16,h[2],token)){reason=1;break;}
   uint32_t cancel[4];if(recv(fd,cancel,sizeof(cancel),MSG_PEEK|MSG_DONTWAIT)==sizeof(cancel)&&cancel[1]==2&&cancel[2]==h[2]){transfer(fd,cancel,16,0);reason=1;break;}
   if(p+1<budget){struct {uint64_t token,position,slot;uint32_t begin,end;} m={token,h[3]+p,h[3]+p+1,0,h[3]+p+1};upload_metadata(METADATA_GPU,&m,sizeof(m));token=execute(frame("decode"),0);}
  }
  released++;reply(fd,17,h[2],reason);if(history_count<64)history[history_count++]=(typeof(history[0])){h[3],ns()-begin,prefill_ns-base_prefill,decode_ns-base_decode};pthread_mutex_unlock(&lock);
 }
 close(fd);return NULL;
}
int main(void){
 prepare();int s=socket(AF_INET,SOCK_STREAM,0),one=1;assert(s>=0);setsockopt(s,SOL_SOCKET,SO_REUSEADDR,&one,sizeof(one));
 struct sockaddr_in a={.sin_family=AF_INET,.sin_port=htons(7373),.sin_addr.s_addr=htonl(INADDR_ANY)};assert(!bind(s,(void *)&a,sizeof(a))&&!listen(s,16));
 puts("SERVE_READY port=7373 linux_c=1 cuda_graph=1");fflush(stdout);
 for(;;){int fd=accept(s,NULL,NULL);if(fd<0)continue;pthread_t t;assert(!pthread_create(&t,NULL,connection,(void *)(intptr_t)fd));pthread_detach(t);}
}
