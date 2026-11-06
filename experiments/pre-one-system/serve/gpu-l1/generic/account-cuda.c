/* SPDX-License-Identifier: MIT */
/* Optional CUPTI CPU API counters. No activity trace or GPU work is added. */
#include <cupti.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/uio.h>
#include <time.h>
#include <unistd.h>
#include "account-net.h"
static uint64_t *totals;
static CUpti_SubscriberHandle subscriber;
static int subscribed,roles[65536];
static __thread int inside;
static uint64_t cpu_ns(void){struct timespec t;clock_gettime(CLOCK_THREAD_CPUTIME_ID,&t);return(uint64_t)t.tv_sec*1000000000+t.tv_nsec;}
static int api_kind(const char *name){return!strncmp(name,"cuGraphLaunch",13)||!strncmp(name,"cuLaunch",8)?0:!strncmp(name,"cuMemcpy",8)?1:!strncmp(name,"cuEventSynchronize",18)||!strncmp(name,"cuStreamSynchronize",19)||!strcmp(name,"cuCtxSynchronize")?2:-1;}
static void buffer_request(uint8_t **buffer,size_t *size,size_t *records){*size=1UL<<20;*records=0;*buffer=malloc(*size);}
static void buffer_complete(CUcontext context,uint32_t stream,uint8_t *buffer,size_t size,size_t valid)
{
 (void)context;(void)stream;(void)size;CUpti_Activity *activity;
 while(cuptiActivityGetNextRecord(buffer,valid,&activity)==CUPTI_SUCCESS)if(activity->kind==CUPTI_ACTIVITY_KIND_MEMCPY){
  const CUpti_ActivityMemcpy6 *copy=(const void *)activity;
  if((copy->copyKind==CUPTI_ACTIVITY_MEMCPY_KIND_HTOD||copy->copyKind==CUPTI_ACTIVITY_MEMCPY_KIND_DTOH)&&copy->start&&copy->end>=copy->start){__atomic_fetch_add(totals+6,copy->end-copy->start,__ATOMIC_RELAXED);__atomic_fetch_add(totals+7,1,__ATOMIC_RELAXED);}
 }
 free(buffer);
}
int modelos_account_flush(void){return cuptiActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED);}
static void callback(void *unused,CUpti_CallbackDomain domain,CUpti_CallbackId id,const void *opaque)
{
 (void)unused;(void)id;if(domain!=CUPTI_CB_DOMAIN_DRIVER_API)return;
 const CUpti_CallbackData *data=opaque;const char *name=data->functionName;
 int kind=api_kind(name);
 if(kind<0||!data->correlationData)return;
 if(data->callbackSite==CUPTI_API_ENTER)*data->correlationData=cpu_ns();
 else {__atomic_fetch_add(totals+(kind==2?8:kind),cpu_ns()-*data->correlationData,__ATOMIC_RELAXED);__atomic_fetch_add(totals+(kind==2?9:kind+2),1,__ATOMIC_RELAXED);}
}
static int counter_file(const char *path)
{
 if(totals)return 0;
 int fd=open(path,O_RDWR|O_CREAT|O_TRUNC,0600);if(fd<0)return-1;
 if(ftruncate(fd,80)){close(fd);return-2;}
 totals=mmap(NULL,80,PROT_READ|PROT_WRITE,MAP_SHARED,fd,0);close(fd);if(totals==MAP_FAILED){totals=NULL;return-3;}
 return 0;
}
int modelos_account_cuda(const char *path)
{
 int ret=counter_file(path);if(ret||subscribed)return ret;
 CUptiResult status=cuptiSubscribe(&subscriber,callback,NULL);if(status!=CUPTI_SUCCESS)return status;
 /* Query callbacks in a completion-poll loop are intentionally left alone. */
 for(unsigned id=0;id<CUPTI_DRIVER_TRACE_CBID_SIZE;id++){const char *name=NULL;if(cuptiGetCallbackName(CUPTI_CB_DOMAIN_DRIVER_API,id,&name)==CUPTI_SUCCESS&&name&&api_kind(name)>=0){status=cuptiEnableCallback(1,subscriber,CUPTI_CB_DOMAIN_DRIVER_API,id);if(status!=CUPTI_SUCCESS)return status;}}
 status=cuptiActivityRegisterCallbacks(buffer_request,buffer_complete);if(status!=CUPTI_SUCCESS)return status;
 status=cuptiActivityEnable(CUPTI_ACTIVITY_KIND_MEMCPY);if(status==CUPTI_SUCCESS)subscribed=1;return status;
}
__attribute__((constructor)) static void initialize(void){const char *directory=getenv("MODELOS_ACCOUNT_DIR");if(directory){char path[4096];snprintf(path,sizeof(path),"%s/%d.cuda",directory,getpid());counter_file(path);}}
static uint64_t tcp_start(int fd)
{
 if(inside||!totals||fd<0||fd>=65536)return 0;
 if(!roles[fd]){inside=1;struct sockaddr_in address;socklen_t bytes=sizeof(address);roles[fd]=getsockname(fd,(void *)&address,&bytes)==0&&address.sin_family==AF_INET&&address.sin_port==htons(8000)?1:-1;inside=0;}
 return roles[fd]==1?cpu_ns():0;
}
static void tcp_end(uint64_t start){if(start){__atomic_fetch_add(totals+4,cpu_ns()-start,__ATOMIC_RELAXED);__atomic_fetch_add(totals+5,1,__ATOMIC_RELAXED);}}
#define NEXT(name) static __typeof__(&name) next;if(!next)*(void **)(&next)=dlsym(RTLD_NEXT,#name)
ssize_t send(int fd,const void *p,size_t n,int flags){NEXT(send);uint64_t t=tcp_start(fd);ssize_t r=next(fd,p,n,flags);tcp_end(t);return r;}
ssize_t recv(int fd,void *p,size_t n,int flags){NEXT(recv);uint64_t t=tcp_start(fd);ssize_t r=next(fd,p,n,flags);tcp_end(t);return r;}
ssize_t sendto(int fd,const void *p,size_t n,int flags,const struct sockaddr *a,socklen_t z){NEXT(sendto);uint64_t t=tcp_start(fd);ssize_t r=next(fd,p,n,flags,a,z);tcp_end(t);return r;}
ssize_t recvfrom(int fd,void *p,size_t n,int flags,struct sockaddr *a,socklen_t *z){NEXT(recvfrom);uint64_t t=tcp_start(fd);ssize_t r=next(fd,p,n,flags,a,z);tcp_end(t);return r;}
ssize_t sendmsg(int fd,const struct msghdr *p,int flags){NEXT(sendmsg);uint64_t t=tcp_start(fd);ssize_t r=next(fd,p,flags);tcp_end(t);return r;}
ssize_t recvmsg(int fd,struct msghdr *p,int flags){NEXT(recvmsg);uint64_t t=tcp_start(fd);ssize_t r=next(fd,p,flags);tcp_end(t);return r;}
ssize_t write(int fd,const void *p,size_t n){NEXT(write);uint64_t t=tcp_start(fd);ssize_t r=next(fd,p,n);tcp_end(t);return r;}
ssize_t read(int fd,void *p,size_t n){NEXT(read);uint64_t t=tcp_start(fd);ssize_t r=next(fd,p,n);tcp_end(t);return r;}
ssize_t writev(int fd,const struct iovec *p,int n){NEXT(writev);uint64_t t=tcp_start(fd);ssize_t r=next(fd,p,n);tcp_end(t);return r;}
int close(int fd){NEXT(close);if(fd>=0&&fd<65536)roles[fd]=0;return next(fd);}
