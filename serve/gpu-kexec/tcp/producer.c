// SPDX-License-Identifier: MIT
/* Full Linux only. ModelOS reuses the already loaded resident code and mappings. */
#include "../request-cuda.h"
#include "handoff.h"
#include "cases.h"
#include "request.h"
#include "wire.h"
#include <sys/socket.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
API(cuFuncSetAttribute,(void *,int,int));
static volatile uint32_t *queue;
static unsigned serial;
static int command(unsigned slot,unsigned inputs,const unsigned *tokens,unsigned position,unsigned count,unsigned expected_offset,unsigned case_id,const char *stage)
{
 const struct dps_case *tc=&dps_cases[case_id];uint32_t ids[128];uint64_t begin=now_ns(),deadline,gpu_begin,gpu_end,elapsed;
 for(unsigned i=0;i<inputs;i++)queue[128+i]=tokens[i];
 for(unsigned i=0;i<128;i++)queue[512+i]=0xffffffffU;
 queue[2]=inputs;queue[3]=count;queue[4]=position;queue[6]=0;queue[7]=slot;
 __atomic_store_n(queue,++serial,__ATOMIC_RELEASE);deadline=now_ns()+10000000000ULL;
 while(__atomic_load_n(queue+1,__ATOMIC_ACQUIRE)!=serial){if(now_ns()>deadline){printf("KEXEC_CONT_SOURCE_TIMEOUT serial=%u ack=%u\n",serial,queue[1]);return 4;}usleep(10);}
 for(unsigned i=0;i<count;i++)ids[i]=queue[512+i];
 gpu_begin=*(volatile uint64_t *)(queue+12);gpu_end=*(volatile uint64_t *)(queue+14);elapsed=now_ns()-begin;
 printf("KEXEC_CONT_CHUNK os=linux stage=%s case=%u slot=%u position=%u offset=%u count=%u elapsed_ns=%llu gpu_ns=%llu ids=",stage,case_id,slot,position,expected_offset,count,(unsigned long long)elapsed,(unsigned long long)(gpu_end-gpu_begin));
 for(unsigned i=0;i<count;i++)printf("%s%u",i?",":"",ids[i]);puts("");
 if(queue[5]||memcmp(ids,tc->output+expected_offset,count*sizeof(uint32_t))){printf("KEXEC_CONT_SOURCE_MISMATCH stage=%s case=%u\n",stage,case_id);return 5;}return 0;
}
static int io(int fd,void *data,size_t n,int send_data)
{
 char *p=data;while(n){ssize_t got=send_data?send(fd,p,n,MSG_NOSIGNAL):recv(fd,p,n,0);if(got<=0)return -1;p+=got;n-=got;}return 0;
}
static int frame(int fd,unsigned op,unsigned id,unsigned value)
{struct ktcp_frame f={KTCP_MAGIC,op,id,value};return io(fd,&f,sizeof(f),1);}
static int receive(int fd,struct ktcp_frame *f)
{return io(fd,f,sizeof(*f),0)||f->magic!=KTCP_MAGIC;}
int main(int argc,char **argv)
{
 setbuf(stdout,NULL);if(argc!=7)return 2;
 unsigned split=(unsigned)atoi(argv[5]),corrupt=(unsigned)atoi(argv[6]);if((split!=8&&split!=32)||corrupt>1)return 2;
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
 CHECK(cuMemAlloc_v2(&state,7UL*64UL<<20));CHECK(cuMemsetD32_v2(state,0,(7UL*64UL<<20)/4));logits=state+0x3c00000;
 void *args[]={&queue_gpu,&weights,&state,&logits};
 CHECK(cuLaunchKernel(kernel,170,1,1,320,1,1,81920,NULL,args,NULL));
 queue=host;
 for(unsigned repeat=0;repeat<4;repeat++)for(unsigned c=0;c<6;c++){
  const struct dps_case *tc=&dps_cases[c];int rc=command(c,tc->inputs,tc->input,0,tc->outputs,0,c,"full");if(rc)return rc;
 }
 for(unsigned c=0;c<6;c++){
  const struct dps_case *tc=&dps_cases[c];unsigned token=tc->output[split-1];int rc;
  if((rc=command(c,tc->inputs,tc->input,0,split,0,c,"control_prefix")))return rc;
  if((rc=command(c,1,&token,tc->inputs+split-1,1,split,c,"control_next")))return rc;
  token=tc->output[split];
  if((rc=command(c,1,&token,tc->inputs+split,tc->outputs-split-1,split+1,c,"control_suffix")))return rc;
 }
 struct dps_request_handoff requests={0};memcpy(requests.magic,DPS_REQUEST_MAGIC,8);requests.version=2;requests.bytes=sizeof(requests);requests.count=6;requests.split=split;
 int listener=socket(AF_INET,SOCK_STREAM,0),one=1;struct sockaddr_in addr={.sin_family=AF_INET,.sin_port=htons(KTCP_PORT),.sin_addr.s_addr=htonl(INADDR_ANY)};
 if(listener<0||setsockopt(listener,SOL_SOCKET,SO_REUSEADDR,&one,sizeof(one))||bind(listener,(void *)&addr,sizeof(addr))||listen(listener,4))return 9;
 puts("KEXEC_TCP_SOURCE_READY port=7373");int connection=accept(listener,NULL,NULL);struct ktcp_frame incoming;
 if(connection<0||setsockopt(connection,IPPROTO_TCP,TCP_NODELAY,&one,sizeof(one))||receive(connection,&incoming)||incoming.op!=KTCP_HELLO||frame(connection,KTCP_DONE,0,2))return 9;
 for(unsigned c=0;c<6;c++){
  const struct dps_case *tc=&dps_cases[c];unsigned budget,inputs[128];
  if(receive(connection,&incoming)||incoming.op!=KTCP_SUBMIT||incoming.id!=c+1||incoming.value!=tc->inputs||io(connection,&budget,4,0)||budget!=tc->outputs||io(connection,inputs,tc->inputs*4,0)||memcmp(inputs,tc->input,tc->inputs*4))return 9;
  int rc=command(c,tc->inputs,inputs,0,split,0,c,"park");if(rc)return rc;
  struct dps_request_cursor *cursor=&requests.request[c];
  cursor->id=c+1;cursor->generation=1;cursor->slot=c;cursor->case_id=c;cursor->emitted=split;cursor->next_pos=tc->inputs+split-1;cursor->last_token=queue[512+split-1];cursor->budget=tc->outputs-split;
  cursor->input_count=tc->inputs;cursor->total=tc->outputs;
  for(unsigned i=0;i<split;i++){
   unsigned token=queue[512+i];cursor->output[i]=token;
   if(frame(connection,KTCP_TOKEN_SEQ,c+1,i)||io(connection,&token,4,1))return 9;
  }
  if(receive(connection,&incoming)||incoming.op!=KTCP_ACK||incoming.id!=c+1||incoming.value>split||incoming.value+1<split)return 9;
  cursor->acked=incoming.value;
 }
 puts("KEXEC_TCP_SOURCE_ACKED requests=6");
 if(frame(connection,KTCP_HANDOFF,0,1))return 9;
 shutdown(connection,SHUT_RDWR);close(connection);close(listener);
 if(serial!=DPS_REQUEST_SOURCE_SERIAL)return 8;
 if(corrupt)requests.request[0].next_pos++;
 requests.checksum=dps_request_checksum(&requests);
 puts("KEXEC_DPS_QUIESCE_BEGIN");
 struct dps_request_bundle bundle={0};struct dps_handoff h={0};uint64_t entry=0;int fd=open("/proc/self/pagemap",O_RDONLY);
 if(fd<0||((uintptr_t)host&4095)||pread(fd,&entry,8,((uintptr_t)host/4096)*8)!=8||!(entry&(1ULL<<63))||!(entry&((1ULL<<55)-1)))return 6;
 close(fd);memcpy(h.magic,DPS_MAGIC,8);h.version=1;h.bytes=sizeof(h);h.queue_phys=(entry&((1ULL<<55)-1))*4096;h.serial=serial;
 h.copy_mode=!strcmp(argv[3],"emulated");h.checksum=dps_checksum(&h);
 char temporary[256];snprintf(temporary,sizeof(temporary),"%s.tmp",argv[4]);
 bundle.instance=h;bundle.requests=requests;
 FILE *f=fopen(temporary,"wb");if(!f||fwrite(&bundle,1,sizeof(bundle),f)!=sizeof(bundle)||fclose(f)||rename(temporary,argv[4]))return 7;
 printf("KEXEC_CONT_PARKED queue_phys=%llx serial=%u copy=%u context_released=0\n",h.queue_phys,serial,h.copy_mode);
 printf("KEXEC_TCP_MANIFEST requests=6 split=%u corrupt=%u\n",split,corrupt);
 for(;;)pause();
}
