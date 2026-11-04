/* SPDX-License-Identifier: MIT */
/* Same Rust Image/Instance/Request core, retained production CUDA graphs.
 * Loaded only in the stock-Linux compiler worker, which retains allocations.
 * Python is idle throughout the TCP measurement. */
#define _GNU_SOURCE
#include <cuda.h>
#include <assert.h>
#include <dirent.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <pthread.h>
#include <sched.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>
#include "account-net.h"
#include "core.h"
typedef uint64_t NvU64;
typedef uint32_t NvU32;
#define __iomem
#define ARRAY_SIZE(x) (sizeof(x)/sizeof(*(x)))
#define min(a,b) ((a)<(b)?(a):(b))
#define max(a,b) ((a)>(b)?(a):(b))
#define DIV_ROUND_UP(n,d) (((n)+(d)-1)/(d))
#include "linux-data.h"
#define API(n) static __typeof__(&n) p_##n
API(cuInit);API(cuCtxSetCurrent);API(cuStreamCreate);API(cuStreamQuery);
API(cuMemHostAlloc);API(cuMemcpyHtoDAsync_v2);API(cuMemcpyDtoHAsync_v2);
API(cuGraphCreate);API(cuGraphAddChildGraphNode);API(cuGraphInstantiateWithFlags);
API(cuGraphUpload);API(cuGraphLaunch);API(cuEventCreate);API(cuEventRecord);API(cuEventElapsedTime);
#define LOAD(n) do{*(void **)(&p_##n)=dlsym(library,#n);if(!p_##n)return -ENOSYS;}while(0)
#define CUDA(call) do{CUresult mos_cuda_result_=(call);if(mos_cuda_result_!=CUDA_SUCCESS){fprintf(stderr,"LINUX_CUDA_FAIL %s status=%d\n",#call,mos_cuda_result_);abort();}}while(0)
#ifdef MODELOS_LINUX_RUNTIME_BINDINGS
int modelos_linux_bind(const void *programs,size_t count,size_t element_bytes,const void *table,const void *graph_handles,const void *host_outputs){
 if(count!=ARRAY_SIZE(generic_programs)||element_bytes!=sizeof(generic_programs[0]))return -EINVAL;
 const struct generic_program *live=programs;
 for(size_t i=0;i<count;i++)if(live[i].phase!=generic_programs[i].phase||live[i].batch!=generic_programs[i].batch||live[i].tokens!=generic_programs[i].tokens)return -EINVAL;
 memcpy(generic_programs,programs,sizeof(generic_programs));memcpy(&generic_table,table,sizeof(generic_table));
 memcpy(linux_graphs,graph_handles,sizeof(linux_graphs));memcpy(linux_host_outputs,host_outputs,sizeof(linux_host_outputs));return 0;
}
#endif
static CUstream stream;
static CUgraphExec graphs[ARRAY_SIZE(generic_programs)];
static CUgraphExec sampler_graphs[ARRAY_SIZE(generic_programs)];
static CUevent event_start,event_end;
static bool account_enabled;
static volatile u32 *gpu_timer;
static int net_account_status;
static unsigned char *staging;static size_t used;
static bool bar_writable[ARRAY_SIZE(linux_bar)];
static unsigned bar_mode,bar_available;
static void *bar_pointer(u64 address,size_t bytes,unsigned direction){if(!(bar_mode&direction))return NULL;for(unsigned i=0;i<ARRAY_SIZE(linux_bar);i++)if(bar_writable[i]&&address>=linux_bar[i].device&&address-linux_bar[i].device<=linux_bar[i].bytes&&bytes<=linux_bar[i].bytes-(address-linux_bar[i].device))return(void *)(uintptr_t)(linux_bar[i].cpu+address-linux_bar[i].device);return NULL;}
static u64 gpu_phase_ns[2],phase_ns[2],copy_ns,output_ns,submit_ns,gpu_ns,gpu_valid,calls[2],core_ns,tcp_ns;
static u64 now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return (u64)t.tv_sec*1000000000+t.tv_nsec;}
static u64 gpu_time(void){if(!gpu_timer)return 0;u32 high,low,again;do{high=gpu_timer[0x84/4];low=gpu_timer[0x80/4];again=gpu_timer[0x84/4];}while(high!=again);return((u64)(high&0x1fffffff)<<32)|(low&0xffffffe0);}
#define ktime_get_ns now
static u64 cpu_time(void){struct timespec t;clock_gettime(CLOCK_THREAD_CPUTIME_ID,&t);return (u64)t.tv_sec*1000000000+t.tv_nsec;}
#define ACCOUNT_CORE(name,...) ({u64 start_=account_enabled?now():0;int result_=(name)(__VA_ARGS__);if(start_)core_ns+=now()-start_;result_;})
#define mos_admit(...) ACCOUNT_CORE(mos_admit,__VA_ARGS__)
#define mos_admit_batch(...) ACCOUNT_CORE(mos_admit_batch,__VA_ARGS__)
#define mos_advance(...) ACCOUNT_CORE(mos_advance,__VA_ARGS__)
#define mos_ack(...) ACCOUNT_CORE(mos_ack,__VA_ARGS__)
#define mos_cancel(...) ACCOUNT_CORE(mos_cancel,__VA_ARGS__)
static void sync_stream(void){CUresult status;while((status=p_cuStreamQuery(stream))==CUDA_ERROR_NOT_READY)__asm__ volatile("pause");CUDA(status);}
static void memcpy_toio(void *target,const void *source,size_t bytes){
 u64 start=account_enabled?now():0;
 void *bar=bar_pointer((uintptr_t)target,bytes,1);
 if(bar){memcpy(bar,source,bytes);if(account_enabled)copy_ns+=now()-start;return;}
 used=(used+63)&~63ULL;assert(used+bytes<(8UL<<20));memcpy(staging+used,source,bytes);
 CUDA(p_cuMemcpyHtoDAsync_v2((CUdeviceptr)(uintptr_t)target,staging+used,bytes,stream));used+=bytes;
 if(account_enabled)copy_ns+=now()-start;
}
static void writel(u32 value,void *target){memcpy_toio(target,&value,4);}
static void *generic_pointer(const struct generic_slot *slot){return (void *)(uintptr_t)slot->offset;}
static int linux_execute(const struct generic_program *program,unsigned phase,unsigned count,u32 *out){
 __asm__ volatile("sfence":::"memory");
 u64 start=now(),gpu_begin=account_enabled?gpu_time():0;
 if(account_enabled&&!gpu_timer)CUDA(p_cuEventRecord(event_start,stream));u64 submit=now();
 CUDA(p_cuGraphLaunch(graphs[program->first],stream));submit_ns+=now()-submit;
 if(sampler_graphs[program->first]){submit=now();CUDA(p_cuGraphLaunch(sampler_graphs[program->first],stream));submit_ns+=now()-submit;}
 if(account_enabled&&!gpu_timer)CUDA(p_cuEventRecord(event_end,stream));size_t at=(used+63)&~63ULL;
 assert(at+program->output.width*count<(8UL<<20));
 u64 copy_start=account_enabled?now():0;void *bar=linux_host_outputs[program->first]?(void *)(uintptr_t)linux_host_outputs[program->first]:bar_pointer(program->output.offset,program->output.width*count,2);
 if(!bar)CUDA(p_cuMemcpyDtoHAsync_v2(staging+at,program->output.offset,program->output.width*count,stream));
 if(account_enabled)output_ns+=now()-copy_start;
 sync_stream();
 if(account_enabled){u64 elapsed;if(gpu_timer)elapsed=gpu_time()-gpu_begin;else{float ms;CUDA(p_cuEventElapsedTime(&ms,event_start,event_end));elapsed=(u64)(ms*1000000);}if(elapsed&&elapsed<5000000000ULL){gpu_ns+=elapsed;gpu_phase_ns[phase]+=elapsed;gpu_valid++;}}
 phase_ns[phase]+=now()-start;calls[phase]++;
 const volatile void *result=bar?bar:staging+at;u64 read_start=account_enabled?now():0;
 for(unsigned i=0;i<count;i++){out[i]=program->output.width==8?((const volatile u64 *)result)[i]:((const volatile u32 *)result)[i];if(out[i]>=151936)return -EIO;}
 if(account_enabled)output_ns+=now()-read_start;
 used=0;return 0;
}
#include "linux-input.h"
int mos_engine_load(void){return 0;}
int mos_engine_unload(void){sync_stream();printf("LINUX_GENERIC_ACCOUNT prefill_ns=%llu decode_ns=%llu metadata_enqueue_ns=%llu graph_submit_ns=%llu gpu_graph_ns=%llu prefill_calls=%llu decode_calls=%llu\n",(unsigned long long)phase_ns[0],(unsigned long long)phase_ns[1],(unsigned long long)copy_ns,(unsigned long long)submit_ns,(unsigned long long)gpu_ns,(unsigned long long)calls[0],(unsigned long long)calls[1]);return 0;}
void mos_panic(void){abort();}
struct wire {u32 magic,op,id,arg;};
struct client {int fd;unsigned have,need;u64 session;bool active,persistent;struct mos_handle handle;u32 id;
 unsigned count,live;struct mos_handle handles[GENERIC_SLOTS];u32 ids[GENERIC_SLOTS];bool alive[GENERIC_SLOTS];
 unsigned char input[GENERIC_BATCH*(12+GENERIC_MAX_PROMPT*4)+16];};
/* Idle persistent transports and closing peers do not consume Request slots. */
static struct client clients[GENERIC_SLOTS*4+16];
static int writeall(int fd,const void *data,size_t bytes){
 while(bytes){u64 start=account_enabled?cpu_time():0;ssize_t n=send(fd,data,bytes,MSG_NOSIGNAL);if(start)tcp_ns+=cpu_time()-start;if(n<0&&(errno==EAGAIN||errno==EINTR)){__asm__ volatile("pause");continue;}if(n<=0)return -EPIPE;data=(const char *)data+n;bytes-=n;}return 0;
}
static int frame(int fd,u32 op,u32 id,u32 arg){struct wire header={0x31534f4d,op,id,arg};return writeall(fd,&header,sizeof(header));}
static void close_client(struct client *client){close(client->fd);memset(client,0,sizeof(*client));client->fd=-1;}
static void cancel_client(struct client *client){for(unsigned i=0;i<client->count;i++)if(client->alive[i])mos_cancel(client->session,client->handles[i]);}
static unsigned tasks(void){unsigned count=0;DIR *directory=opendir("/proc/self/task");if(directory){struct dirent *entry;while((entry=readdir(directory)))count+=entry->d_name[0]!='.';closedir(directory);}return count;}
static int prepare(CUcontext context){
 void *library=dlopen("libcuda.so.1",RTLD_NOW);if(!library)return -ENODEV;
 LOAD(cuInit);LOAD(cuCtxSetCurrent);LOAD(cuStreamCreate);LOAD(cuStreamQuery);LOAD(cuMemHostAlloc);
 LOAD(cuMemcpyHtoDAsync_v2);LOAD(cuMemcpyDtoHAsync_v2);LOAD(cuGraphCreate);LOAD(cuGraphAddChildGraphNode);
 LOAD(cuGraphInstantiateWithFlags);LOAD(cuGraphUpload);LOAD(cuGraphLaunch);LOAD(cuEventCreate);LOAD(cuEventRecord);LOAD(cuEventElapsedTime);
 CUDA(p_cuInit(0));CUDA(p_cuCtxSetCurrent(context));CUDA(p_cuStreamCreate(&stream,CU_STREAM_NON_BLOCKING));
 CUDA(p_cuMemHostAlloc((void **)&staging,8UL<<20,0));CUDA(p_cuEventCreate(&event_start,0));CUDA(p_cuEventCreate(&event_end,0));
 unsigned mapped=0;for(unsigned i=0;i<ARRAY_SIZE(linux_bar);i++){uintptr_t begin=linux_bar[i].cpu&~4095ULL,end=(linux_bar[i].cpu+linux_bar[i].bytes+4095)&~4095ULL;bar_writable[i]=mprotect((void *)begin,end-begin,PROT_READ|PROT_WRITE)==0;mapped+=bar_writable[i];}
 bar_available=mapped;printf("LINUX_BAR_METADATA ranges=%u total=%zu userspace_stock_driver=1\n",mapped,ARRAY_SIZE(linux_bar));
 if(LINUX_GPU_TIMER&&!mprotect((void *)(uintptr_t)LINUX_GPU_TIMER,0x10000,PROT_READ)){gpu_timer=(void *)(uintptr_t)LINUX_GPU_TIMER;if(!gpu_time())gpu_timer=NULL;}
 printf("LINUX_GPU_CLOCK usermode=%u common_backend_interval=%u\n",!!gpu_timer,!!gpu_timer);
 for(unsigned i=0;i<ARRAY_SIZE(generic_programs);i++){
  if(!linux_graphs[i][1]){CUDA(p_cuGraphInstantiateWithFlags(&graphs[i],(CUgraph)(uintptr_t)linux_graphs[i][0],0));CUDA(p_cuGraphUpload(graphs[i],stream));continue;}
  CUgraph graph;CUgraphNode model,sampler;CUDA(p_cuGraphCreate(&graph,0));
  CUresult joined=p_cuGraphAddChildGraphNode(&model,graph,NULL,0,(CUgraph)(uintptr_t)linux_graphs[i][0]);
  if(joined==CUDA_SUCCESS)joined=p_cuGraphAddChildGraphNode(&sampler,graph,&model,1,(CUgraph)(uintptr_t)linux_graphs[i][1]);
  if(joined==CUDA_SUCCESS)CUDA(p_cuGraphInstantiateWithFlags(&graphs[i],graph,0));
  else {CUDA(p_cuGraphInstantiateWithFlags(&graphs[i],(CUgraph)(uintptr_t)linux_graphs[i][0],0));CUDA(p_cuGraphInstantiateWithFlags(&sampler_graphs[i],(CUgraph)(uintptr_t)linux_graphs[i][1],0));CUDA(p_cuGraphUpload(sampler_graphs[i],stream));printf("LINUX_GRAPH_JOIN_UNSUPPORTED program=%u status=%d production_graphs=2\n",i,joined);}
  CUDA(p_cuGraphUpload(graphs[i],stream));
 }
 sync_stream();memset(staging,0,GENERIC_TABLE_STRIDE*4);
 CUDA(p_cuMemcpyHtoDAsync_v2(generic_table.offset,staging,GENERIC_TABLE_STRIDE*4,stream));sync_stream();
 return mos_init(0);
}
#ifdef MODELOS_NATIVE_TEXT
extern int modelos_linux_text_start(const char *);
#endif
int modelos_linux_serve(void *context){
 cpu_set_t cpu;CPU_ZERO(&cpu);CPU_SET(0,&cpu);if(pthread_setaffinity_np(pthread_self(),sizeof(cpu),&cpu))return -EINVAL;
 int ret=prepare(context);if(ret)return ret;
 for(unsigned i=0;i<ARRAY_SIZE(clients);i++)clients[i].fd=-1;
 int listener=socket(AF_INET,SOCK_STREAM|SOCK_NONBLOCK,0),one=1;setsockopt(listener,SOL_SOCKET,SO_REUSEADDR,&one,sizeof(one));
 struct sockaddr_in address={.sin_family=AF_INET,.sin_port=htons(7373),.sin_addr.s_addr=htonl(INADDR_ANY)};
 if(bind(listener,(void *)&address,sizeof(address))||listen(listener,ARRAY_SIZE(clients)))return -errno;
#ifdef MODELOS_NATIVE_TEXT
 if((ret=modelos_linux_text_start("/workspaces/models/qwen3-0.6b/hf/tokenizer.json")))return ret;
#endif
 printf("MODEL_OBJECTS ready=1 rust=1 linux_control=1\nSERVE_READY port=7373 pinned_cpu=0 busy_poll=1 cuda_graph=1\n");fflush(stdout);
 u64 session=0;bool stop=false;
 while(!stop){
  struct pollfd polls[ARRAY_SIZE(clients)+1]={{listener,POLLIN,0}};
  for(unsigned i=0;i<ARRAY_SIZE(clients);i++)polls[i+1]=(struct pollfd){clients[i].fd,POLLIN,0};
  if(poll(polls,ARRAY_SIZE(polls),0)<0&&errno!=EINTR)return -errno;
  /* Drain a burst before advancing the GPU. One accept per GPU step made
   * connection admission depend on graph latency, even with free Requests. */
  if(polls[0].revents&POLLIN)for(;;){
   int fd=accept4(listener,NULL,NULL,SOCK_NONBLOCK);
   if(fd<0){if(errno==EINTR)continue;if(errno!=EAGAIN&&errno!=EWOULDBLOCK)fprintf(stderr,"LINUX_TCP_ACCEPT errno=%d\n",errno);break;}
   unsigned i=0;while(i<ARRAY_SIZE(clients)&&clients[i].fd>=0)i++;
   if(i==ARRAY_SIZE(clients)){fprintf(stderr,"LINUX_TCP_FULL clients=%zu\n",ARRAY_SIZE(clients));close(fd);}
   else{int busy=50;setsockopt(fd,IPPROTO_TCP,TCP_NODELAY,&one,sizeof(one));setsockopt(fd,SOL_SOCKET,SO_BUSY_POLL,&busy,sizeof(busy));clients[i]=(struct client){.fd=fd,.need=16,.session=++session};}
  }
  for(unsigned i=0;i<ARRAY_SIZE(clients);i++){
   struct client *c=clients+i;if(c->fd<0||!(polls[i+1].revents&(POLLIN|POLLHUP|POLLERR)))continue;
   u64 tcp_start=account_enabled?cpu_time():0;ssize_t n=recv(c->fd,c->input+c->have,c->need-c->have,0);if(tcp_start)tcp_ns+=cpu_time()-tcp_start;
   if(n<=0){if(n<0&&(errno==EAGAIN||errno==EINTR))continue;if(c->active)cancel_client(c);else close_client(c);continue;}
   c->have+=n;if(c->have<c->need)continue;struct wire *h=(void *)c->input;
   if(h->magic!=0x31534f4d)return -EINVAL;
   if(c->active){if(h->op==2)for(unsigned j=0;j<c->count;j++)if(c->alive[j]&&c->ids[j]==h->id)mos_cancel(c->session,c->handles[j]);c->have=0;continue;}
   if(h->op==5){c->persistent=true;frame(c->fd,17,h->id,0);c->have=0;continue;}
   if(h->op==10&&h->arg<=3){struct mos_accounting stats;mos_stats(&stats);if(stats.live){frame(c->fd,19,h->id,EBUSY);}else{bar_mode=h->arg;frame(c->fd,17,h->id,bar_available);}close_client(c);continue;}
   if(h->op==8&&h->arg<=1){account_enabled=h->arg;if(account_enabled){memset(phase_ns,0,sizeof(phase_ns));memset(gpu_phase_ns,0,sizeof(gpu_phase_ns));memset(calls,0,sizeof(calls));copy_ns=output_ns=submit_ns=gpu_ns=gpu_valid=core_ns=tcp_ns=0;net_account_status=modelos_account_net_start();}frame(c->fd,17,h->id,0);close_client(c);continue;}
   if(h->op==7){uint64_t net=0,net_events=0;if(!net_account_status)net_account_status=modelos_account_net_read(&net,&net_events);u64 data[16]={gpu_timer?3:2,calls[0],calls[1],phase_ns[0],phase_ns[1],copy_ns,output_ns,submit_ns,gpu_ns,gpu_valid,core_ns,tcp_ns,net,!net_account_status,gpu_phase_ns[0],gpu_phase_ns[1]};frame(c->fd,18,h->id,ARRAY_SIZE(data));writeall(c->fd,data,sizeof(data));close_client(c);continue;}
   if(h->op==3){struct mos_accounting a;struct mos_prefix_stats p;mos_stats(&a);mos_prefix_stats(&p);u64 data[]={a.live,0,a.admitted,a.released,a.peak,tasks(),a.steps,p.hits,p.publishes,p.skipped_tokens};frame(c->fd,18,h->id,a.live);writeall(c->fd,data,sizeof(data));close_client(c);continue;}
   if(h->op==4){ret=mos_stop();frame(c->fd,ret?19:17,h->id,ret?-ret:0);if(!ret)stop=true;close_client(c);continue;}
   if(h->op==9){
    unsigned count=h->arg,bytes=h->id,offset=0;
    if(!c->persistent||!count||count>GENERIC_BATCH||bytes<count*16||bytes>count*(12+GENERIC_MAX_PROMPT*4)||(bytes&3))return -EINVAL;
    if(c->need==16){c->need=16+bytes;continue;}
    u32 *body=(void *)(c->input+16);struct mos_submission items[GENERIC_SLOTS];
    for(unsigned j=0;j<count;j++){
     if(offset+3>bytes/4)return -EINVAL;
     unsigned id=body[offset++],tokens=body[offset++],budget=body[offset++];
     if(!id||!tokens||tokens>GENERIC_MAX_PROMPT||tokens>bytes/4-offset)return -EINVAL;
     items[j]=(struct mos_submission){.prompt=body+offset,.id=id,.count=tokens,.budget=budget};offset+=tokens;c->ids[j]=id;
    }
    if(offset!=bytes/4)return -EINVAL;
    ret=mos_admit_batch(c->session,count,items,now(),c->handles);
    if(ret){frame(c->fd,19,h->id,-ret);close_client(c);}else{c->active=true;c->count=c->live=count;for(unsigned j=0;j<count;j++)c->alive[j]=true;c->have=0;c->need=16;}
    continue;
   }
   if(h->op!=1||!h->arg||h->arg>GENERIC_MAX_PROMPT)return -EINVAL;
   if(c->need==16){c->need=20+h->arg*4;continue;}
   u32 budget;memcpy(&budget,c->input+16,4);c->id=h->id;
   ret=mos_admit(c->session,c->id,(void *)(c->input+20),h->arg,budget,now(),&c->handle);
   if(ret){frame(c->fd,19,c->id,-ret);close_client(c);}else{c->active=true;c->count=c->live=1;c->handles[0]=c->handle;c->ids[0]=c->id;c->alive[0]=true;c->have=0;c->need=16;}
  }
  if(stop)break;
  struct mos_event events[GENERIC_SLOTS];int count=mos_advance(events);if(count<0)return count;
  for(int i=0;i<count;i++){
   struct mos_event *e=events+i;struct client *c=NULL;
   for(unsigned j=0;j<ARRAY_SIZE(clients);j++)if(clients[j].active&&clients[j].session==e->session){c=clients+j;break;}
   if(!c)return -ENOENT;
   unsigned index=0;while(index<c->count&&(!c->alive[index]||c->ids[index]!=e->request))index++;
   if(index==c->count)return -ENOENT;u32 id=c->ids[index];
   if(e->cancelled){frame(c->fd,17,id,1);if(mos_ack(c->session,e->handle,now()))return -EIO;c->alive[index]=false;if(!--c->live){c->active=false;if(!c->persistent)close_client(c);}continue;}
   if(frame(c->fd,16,id,e->token)){cancel_client(c);continue;}
   if(mos_ack(c->session,e->handle,now()))return -EIO;
   if(e->terminal){frame(c->fd,17,id,0);if(mos_ack(c->session,e->handle,now()))return -EIO;c->alive[index]=false;if(!--c->live){c->active=false;if(!c->persistent)close_client(c);}}
  }
 }
 close(listener);fflush(stdout);return 0;
}
