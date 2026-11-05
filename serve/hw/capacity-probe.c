/* SPDX-License-Identifier: MIT
 * Capacity snapshots only: abort before the engine's first CUDA allocation.
 * No model inference or syscall tracing is performed here. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <linux/reboot.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <stdint.h>
#include <stdarg.h>
#include <sys/ioctl.h>
#include "nvtypes.h"
#include "nvos.h"
#include "nv-ioctl.h"
#include "nv_escape.h"
#include "ctrl/ctrl2080/ctrl2080fb.h"
static __thread int inside;
static int finished;
static int rm_fd=-1;static NvHandle rm_client,rm_sub;
int ioctl(int fd,unsigned long request,...){
 va_list ap;va_start(ap,request);void*arg=va_arg(ap,void*);va_end(ap);
 long r=syscall(SYS_ioctl,fd,request,arg);int saved=errno;
 if(!r&&_IOC_TYPE(request)==NV_IOCTL_MAGIC&&_IOC_NR(request)==NV_ESC_RM_ALLOC&&_IOC_SIZE(request)==sizeof(NVOS64_PARAMETERS)){
  NVOS64_PARAMETERS*p=arg;if(p->hClass==0x2080&&!p->status){rm_fd=fd;rm_client=p->hRoot;rm_sub=p->hObjectNew;}
 }errno=saved;return r;
}
static void fb_stats(const char*dir){
 char path[8192];snprintf(path,sizeof(path),"%s/fb-stats.json",dir);FILE*f=fopen(path,"w");if(!f)return;
 NV2080_CTRL_CMD_FB_STATS_GET_PARAMS*q=calloc(1,sizeof(*q));
 NVOS54_PARAMETERS c={.hClient=rm_client,.hObject=rm_sub,.cmd=NV2080_CTRL_CMD_FB_STATS_GET,.params=q,.paramsSize=sizeof(*q)};
 int r=rm_fd<0?-1:syscall(SYS_ioctl,rm_fd,_IOWR(NV_IOCTL_MAGIC,NV_ESC_RM_CONTROL,NVOS54_PARAMETERS),&c);
 fprintf(f,"{\"ioctl\":%d,\"status\":%u,\"total\":%llu,\"os\":%llu,\"gsp_carveout\":%llu,\"misc_reserved\":%llu",r,c.status,(unsigned long long)q->total,(unsigned long long)q->os,(unsigned long long)q->gspCarveout,(unsigned long long)q->miscReserved);
 NV2080_CTRL_CMD_RM_FB_STATS_ENTRY*entries[]={&q->cpuFbInfo,&q->gspFbInfo};const char*names[]={"cpu_rm","gsp_rm"};
 for(unsigned j=0;j<2;j++){
  NV2080_CTRL_CMD_RM_FB_STATS_ENTRY*e=entries[j];fprintf(f,",\"%s\":{\"reserved\":%llu,\"heap\":%llu,\"heap_free\":%llu,\"owners\":[",names[j],(unsigned long long)e->reserved,(unsigned long long)e->reservedHeap,(unsigned long long)e->reservedHeapFree);
  int first=1;for(unsigned i=0;i<NV2080_CTRL_CMD_FB_STATS_MAX_OWNER;i++){NV2080_CTRL_CMD_FB_STATS_OWNER_INFO*o=&e->fbBlockInfo[i];if(!o->allocSize&&!o->rsvdSize)continue;
   fprintf(f,"%s{\"index\":%u,\"allocated\":%llu,\"reserved\":%llu,\"blocks\":%u}",first?"":",",i,(unsigned long long)o->allocSize,(unsigned long long)o->rsvdSize,o->numBlocks);first=0;
  }fputs("]}",f);
 }fputs("}\n",f);fclose(f);free(q);
}
static void copy(const char*src,const char*dst){
 int a=open(src,O_RDONLY|O_CLOEXEC),b=open(dst,O_WRONLY|O_CREAT|O_TRUNC|O_CLOEXEC,0644);char buf[16384];ssize_t n;
 if(a>=0&&b>=0)while((n=read(a,buf,sizeof(buf)))>0){ssize_t o=0;while(o<n){ssize_t w=write(b,buf+o,n-o);if(w<=0)break;o+=w;}}
 if(a>=0)close(a);if(b>=0)close(b);
}
static void snapshot(const char*stage,size_t request){
 inside=1;const char*root=getenv("HW_CAPACITY_RUN");if(!root){inside=0;return;}
 char dir[4096],src[4096],dst[4096];snprintf(dir,sizeof(dir),"%s/%s",root,stage);mkdir(dir,0755);
 const char*files[]={"meminfo","vmstat","zoneinfo","slabinfo","modules","vmallocinfo","iomem","kallsyms",NULL};
 for(unsigned i=0;files[i];i++){snprintf(src,sizeof(src),"/proc/%s",files[i]);snprintf(dst,sizeof(dst),"%s/%s",dir,files[i]);copy(src,dst);}
 DIR*proc=opendir("/proc");struct dirent*e;
 if(proc){while((e=readdir(proc)))if(e->d_name[0]>='0'&&e->d_name[0]<='9'){
  char pd[4096];snprintf(pd,sizeof(pd),"%s/pid-%s",dir,e->d_name);mkdir(pd,0755);
  const char*fs[]={"status","smaps","maps","cmdline","stat",NULL};
  for(unsigned i=0;fs[i];i++){snprintf(src,sizeof(src),"/proc/%s/%s",e->d_name,fs[i]);snprintf(dst,sizeof(dst),"%s/%s",pd,fs[i]);copy(src,dst);}
 }closedir(proc);}
 snprintf(dst,sizeof(dst),"%s/gpu.json",dir);FILE*f=fopen(dst,"w");
 if(f){
  fprintf(f,"{\"pid\":%d,\"requested_cuda_bytes\":%zu",getpid(),request);
  void*lib=dlopen("libnvidia-ml.so.1",RTLD_NOW);void*dev=NULL;
  int(*init)(void)=lib?dlsym(lib,"nvmlInit_v2"):NULL;int(*get)(unsigned,void**)=lib?dlsym(lib,"nvmlDeviceGetHandleByIndex_v2"):NULL;
  struct{unsigned version;uint64_t total,reserved,free,used;}m={.version=sizeof(m)|(2U<<24)};
  int(*mem)(void*,void*)=lib?dlsym(lib,"nvmlDeviceGetMemoryInfo_v2"):NULL;
  int status=-1;if(init&&get&&mem&&!(status=init())&&!(status=get(0,&dev)))status=mem(dev,&m);
  fprintf(f,",\"nvml_status\":%d,\"total\":%llu,\"reserved\":%llu,\"free\":%llu,\"used\":%llu}\n",status,(unsigned long long)m.total,(unsigned long long)m.reserved,(unsigned long long)m.free,(unsigned long long)m.used);fclose(f);
 }
 fb_stats(dir);
 inside=0;
}
__attribute__((constructor))static void loaded(void){snapshot("binary-loaded",0);}
int cudaMemGetInfo(size_t*free,size_t*total){
 static int(*next)(size_t*,size_t*);if(!next)next=dlsym(RTLD_NEXT,"cudaMemGetInfo");int r=next(free,total);
 static int once;if(!inside&&!__atomic_exchange_n(&once,1,__ATOMIC_SEQ_CST))snapshot("cuda-context-ready",0);return r;
}
int cudaMalloc(void**p,size_t bytes){
 static int(*next)(void**,size_t);if(!next)next=dlsym(RTLD_NEXT,"cudaMalloc");
 if(inside||__atomic_exchange_n(&finished,1,__ATOMIC_SEQ_CST))return next(p,bytes);
 inside=1;int(*release)(void*)=dlsym(RTLD_NEXT,"cudaFree");if(release)release(NULL);inside=0;
 snapshot("before-first-model-allocation",bytes);
 const char*root=getenv("HW_CAPACITY_RUN");char path[4096];snprintf(path,sizeof(path),"%s/complete.json",root);FILE*f=fopen(path,"w");if(f){fprintf(f,"{\"complete\":true,\"pid\":%d,\"request_bytes\":%zu}\n",getpid(),bytes);fclose(f);}
 if(getpid()==1){sync();syscall(SYS_reboot,LINUX_REBOOT_MAGIC1,LINUX_REBOOT_MAGIC2,LINUX_REBOOT_CMD_POWER_OFF,NULL);}
 _exit(0);
}
