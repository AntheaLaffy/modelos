/* SPDX-License-Identifier: MIT */
/* libslirp requests backlog 1 for host forwarding. Preserve burst admission
 * at the shared TCP boundary; this interposer is loaded into QEMU only. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <sys/socket.h>
int listen(int fd,int backlog)
{
 static int (*next_listen)(int,int);
 if(!next_listen)*(void **)(&next_listen)=dlsym(RTLD_NEXT,"listen");
 if(!next_listen){errno=ENOSYS;return -1;}
 struct sockaddr_storage address;socklen_t bytes=sizeof(address);
 int type=0;socklen_t type_bytes=sizeof(type);
 if(backlog<128&&!getsockname(fd,(struct sockaddr *)&address,&bytes)&&
    (address.ss_family==AF_INET||address.ss_family==AF_INET6)&&
    !getsockopt(fd,SOL_SOCKET,SO_TYPE,&type,&type_bytes)&&type==SOCK_STREAM)backlog=128;
 return next_listen(fd,backlog);
}
