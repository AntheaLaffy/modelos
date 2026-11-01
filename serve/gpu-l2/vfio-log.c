// SPDX-License-Identifier: MIT
/* Transparent logging of this QEMU's VFIO DMA ioctl results; no device reads. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <fcntl.h>
#include <unistd.h>
#include <errno.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <linux/vfio.h>
static int (*actual)(int,unsigned long,...);
static int sink=-1;
__attribute__((constructor))static void init(void)
{
 actual=dlsym(RTLD_NEXT,"ioctl");const char *p=getenv("L2_VFIO_DMA_LOG");
 if(p)sink=open(p,O_WRONLY|O_CREAT|O_APPEND|O_CLOEXEC,0600);
}
int ioctl(int fd,unsigned long command,...)
{
 va_list ap;va_start(ap,command);void *arg=va_arg(ap,void *);va_end(ap);
 int result=actual?actual(fd,command,arg):syscall(SYS_ioctl,fd,command,arg),error=errno;
 char path[64],target[128];
 snprintf(path,sizeof(path),"/proc/self/fd/%d",fd);
 ssize_t count=readlink(path,target,sizeof(target)-1);
 if(count>=0)target[count]=0;
 /* VFIO device hot-reset shares the ioctl number; scope it to the container FD. */
 if(sink>=0 && command==VFIO_IOMMU_MAP_DMA && count>=0 && !strcmp(target,"/dev/vfio/vfio")) {
  struct vfio_iommu_type1_dma_map *m=arg;char line[256];
  int n=snprintf(line,sizeof(line),"MAP iova=%llx size=%llx hva=%llx flags=%x result=%d errno=%d\n",
   (unsigned long long)m->iova,(unsigned long long)m->size,(unsigned long long)m->vaddr,m->flags,result,result<0?error:0);
  syscall(SYS_write,sink,line,n);
 }
 errno=error;return result;
}
