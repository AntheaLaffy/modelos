// SPDX-License-Identifier: MIT
/* Reference guest only: retain the identifiers returned by real RM ioctls. */
#define _GNU_SOURCE
#include <sys/syscall.h>
#include <sys/ioctl.h>
#include <unistd.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdarg.h>
#include <stdio.h>
#include <errno.h>
static uint32_t root,device,sub;
int ioctl(int fd,unsigned long request,...)
{
 va_list ap;va_start(ap,request);void *arg=va_arg(ap,void *);va_end(ap);
 int result=syscall(SYS_ioctl,fd,request,arg),saved_errno=errno;
 uint32_t code=_IOC_NR(request),size=_IOC_SIZE(request);void *payload=arg;
 if(code==211&&size==16&&arg){uint32_t *x=arg;code=x[0];size=x[1];payload=(void *)(uintptr_t)*(uint64_t *)(x+2);}
 if(result==0&&code==0x2b&&(size==32||size==48)&&payload){
  uint32_t *p=payload;
  if(p[size==48?10:6]){errno=saved_errno;return result;}
  if(p[0]&&p[0]!=root){root=p[0];device=sub=0;}
  if(p[3]==0x80)device=p[2];
  if(p[3]==0x2080)sub=p[2];
  if(root&&device){
   struct {uint32_t count,pad;uint64_t list;} classes={0};
   struct {uint32_t root,object,command,flags;uint64_t params;uint32_t size,status;} q={root,device,0x800201,0,(uintptr_t)&classes,sizeof(classes),0};
   int valid=syscall(SYS_ioctl,fd,_IOWR('F',0x2a,q),&q);
   /* A diagnostic query is separate from the recorded successful allocation. */
   char proof[160];int proofn=snprintf(proof,sizeof(proof),"KEXEC_OLD_CONTEXT_QUERY root=%x device=%x result=%d status=%x classes=%u\n",root,device,valid,q.status,classes.count);
   syscall(SYS_write,1,proof,proofn);
   char text[160];int n=snprintf(text,sizeof(text),"old_client=%u old_device=%u old_subdevice=%u\n",root,device,sub);
   int out=syscall(SYS_openat,AT_FDCWD,"/tmp/old-state",O_WRONLY|O_CREAT|O_TRUNC,0600);
   if(out>=0){syscall(SYS_write,out,text,n);syscall(SYS_close,out);}
  }
 }
 errno=saved_errno;return result;
}
