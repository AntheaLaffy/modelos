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
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#include "nvtypes.h"
#include "nvos.h"
#include "nv-ioctl.h"
#include "nv_escape.h"
#include "uvm_linux_ioctl.h"
#include "alloc/alloc_channel.h"
#include "nv-unix-nvos-params-wrappers.h"
struct backing {unsigned client,device,memory;int control_fd;size_t size;};
struct mapping {uint64_t va,length,offset;unsigned memory;};
static struct backing backing[4096];static unsigned backing_count;
static struct mapping mappings[4096];static unsigned mapping_count;
static int bar_fd=-1,bar_control=-1;static struct backing bar_backing;static void*bar_base;static size_t bar_size;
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
 if(result==0&&cls==0x40&&params&&backing_count<4096){
  NVOS64_PARAMETERS*p=arg;NV_MEMORY_ALLOCATION_PARAMS*m=params;
  if(!p->status)backing[backing_count++]=(struct backing){p->hRoot,p->hObjectParent,p->hObjectNew,fd,m->size};
 }
 if(result==0&&request==UVM_MAP_EXTERNAL_ALLOCATION&&mapping_count<4096){
  UVM_MAP_EXTERNAL_ALLOCATION_PARAMS*p=arg;
  if(!p->rmStatus)mappings[mapping_count++]=(struct mapping){p->base,p->length,p->offset,p->hMemory};
 }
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

/* Only alias the scratch CUDA allocation requested by dma.py. Never touch
 * arbitrary BAR offsets, weights, code or live model allocations. */
int hw_bar_map(uint64_t va,size_t bytes,void**out){
 struct mapping*m=NULL;struct backing*b=NULL;
 for(unsigned i=mapping_count;i;i--)if(va>=mappings[i-1].va&&va+bytes<=mappings[i-1].va+mappings[i-1].length){m=&mappings[i-1];break;}
 if(!m)return -1;
 for(unsigned i=backing_count;i;i--)if(backing[i-1].memory==m->memory){b=&backing[i-1];break;}
 if(!b)return -2;
 int fd=open("/dev/nvidia0",O_RDWR|O_CLOEXEC);if(fd<0)return -3;
 nv_ioctl_register_fd_t reg={.ctl_fd=b->control_fd};
 if(syscall(SYS_ioctl,fd,_IOWR(NV_IOCTL_MAGIC,NV_ESC_REGISTER_FD,nv_ioctl_register_fd_t),&reg)){close(fd);return -4;}
 nv_ioctl_nvos33_parameters_with_fd map={.fd=fd,.params={.hClient=b->client,.hDevice=b->device,.hMemory=b->memory,.length=b->size,.flags=NVOS33_FLAGS_CACHING_TYPE_DEFAULT<<23}};
 if(syscall(SYS_ioctl,b->control_fd,_IOWR(NV_IOCTL_MAGIC,NV_ESC_RM_MAP_MEMORY,nv_ioctl_nvos33_parameters_with_fd),&map)||map.params.status){close(fd);return -5;}
 void*cpu=mmap(NULL,b->size,PROT_READ|PROT_WRITE,MAP_SHARED,fd,0);if(cpu==MAP_FAILED){close(fd);return -6;}
 bar_fd=fd;bar_control=b->control_fd;bar_backing=*b;bar_base=cpu;bar_size=b->size;
 *out=(char*)cpu+m->offset+va-m->va;return 0;
}
int hw_bar_unmap(void){
 if(!bar_base)return 0;
 NVOS34_PARAMETERS p={.hClient=bar_backing.client,.hDevice=bar_backing.device,.hMemory=bar_backing.memory,.pLinearAddress=bar_base};
 munmap(bar_base,bar_size);
 int r=syscall(SYS_ioctl,bar_control,_IOWR(NV_IOCTL_MAGIC,NV_ESC_RM_UNMAP_MEMORY,NVOS34_PARAMETERS),&p);
 close(bar_fd);bar_base=NULL;return r?r:(int)p.status;
}
void hw_bar_flush(void){__asm__ volatile("sfence":::"memory");if(bar_base)(void)*(volatile unsigned char*)bar_base;}
