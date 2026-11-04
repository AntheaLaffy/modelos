/* SPDX-License-Identifier: MIT
 * Linux-only audit observer: no memory snapshot, MMIO trap or driver change. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <unistd.h>
#include "nvtypes.h"
#include "nvos.h"
#include "nv-ioctl.h"
#include "nv_escape.h"
#include "uvm_linux_ioctl.h"
#include "alloc/alloc_channel.h"
static pthread_mutex_t lock=PTHREAD_MUTEX_INITIALIZER;
static __thread int inside;
static int detached;
static void bytes(FILE*f,const void*p,unsigned n){const unsigned char*b=p;fputc('"',f);for(unsigned i=0;i<n;i++)fprintf(f,"%02x",b[i]);fputc('"',f);}
int l1_checkpoint(const char*label){(void)label;return 0;}
int l1_image_auxiliary(int on){(void)on;return 0;}
int l1_image_detach(void){detached=1;return 0;}
int ioctl(int fd,unsigned long request,...){
 va_list ap;va_start(ap,request);void*arg=va_arg(ap,void*);va_end(ap);
 if(inside||detached)return syscall(SYS_ioctl,fd,request,arg);
 inside=1;unsigned cls=0,cmd=0,n=0;void*params=NULL;
 if(_IOC_TYPE(request)==NV_IOCTL_MAGIC&&_IOC_NR(request)==NV_ESC_RM_ALLOC&&_IOC_SIZE(request)==sizeof(NVOS64_PARAMETERS)){
  NVOS64_PARAMETERS*p=arg;cls=p->hClass;n=p->paramsSize;params=(void*)(uintptr_t)p->pAllocParms;
  /* Legacy libcuda passes paramsSize=0; RM derives size from the class. */
  if(!n&&params)switch(cls){
   case 0x40:case 0x3e:case 0x50a0:n=sizeof(NV_MEMORY_ALLOCATION_PARAMS);break;
   case 0xc96f:n=sizeof(NV_CHANNEL_ALLOC_PARAMS);break;
   case 0xa06c:n=sizeof(NV_CHANNEL_GROUP_ALLOCATION_PARAMETERS);break;
  }
 }else if(_IOC_TYPE(request)==NV_IOCTL_MAGIC&&_IOC_NR(request)==NV_ESC_RM_CONTROL&&_IOC_SIZE(request)==sizeof(NVOS54_PARAMETERS)){
  NVOS54_PARAMETERS*p=arg;cmd=p->cmd;n=p->paramsSize;params=(void*)(uintptr_t)p->params;
 }
 unsigned char before[4096];unsigned size=n<sizeof(before)?n:sizeof(before);
 if(params&&size)__builtin_memcpy(before,params,size);
 long result=syscall(SYS_ioctl,fd,request,arg);int saved_errno=errno;
 const char*root=getenv("HW_RUN");
 if(root&&(cls||cmd||request==UVM_MAP_EXTERNAL_ALLOCATION)){
  pthread_mutex_lock(&lock);char path[4096];snprintf(path,sizeof(path),"%s/rm-%d.jsonl",root,getpid());FILE*f=fopen(path,"a");
  if(f){fprintf(f,"{\"request\":%lu,\"class\":%u,\"control\":%u,\"result\":%ld,\"size\":%u",request,cls,cmd,result,n);
   if(params&&size){fputs(",\"before\":",f);bytes(f,before,size);fputs(",\"after\":",f);bytes(f,params,size);}
   if(cls&&_IOC_SIZE(request)==sizeof(NVOS64_PARAMETERS)){NVOS64_PARAMETERS*p=arg;fprintf(f,",\"client\":%u,\"parent\":%u,\"handle\":%u,\"status\":%u",p->hRoot,p->hObjectParent,p->hObjectNew,p->status);}
   if(cmd){NVOS54_PARAMETERS*p=arg;fprintf(f,",\"client\":%u,\"handle\":%u,\"status\":%u",p->hClient,p->hObject,p->status);}
   if(request==UVM_MAP_EXTERNAL_ALLOCATION){fputs(",\"uvm\":",f);bytes(f,arg,sizeof(UVM_MAP_EXTERNAL_ALLOCATION_PARAMS));}
   fputs("}\n",f);fclose(f);
  }pthread_mutex_unlock(&lock);
 }inside=0;errno=saved_errno;return result;
}
