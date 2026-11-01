#ifndef MODELOS_REQUEST_CUDA_H
#define MODELOS_REQUEST_CUDA_H
// SPDX-License-Identifier: MIT
/* Full Linux producer only. The numerical engine is the existing frozen cubin. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include "qwen.h"
#include "request.h"
#include "l1-golden.h"
#ifndef REQUEST_LAYOUT_TAG
#error REQUEST_LAYOUT_TAG must identify the pinned qwen.h ABI
#endif
typedef unsigned long long deviceptr;
#define API(n,args) static int (*n)args __attribute__((unused))
API(cuInit,(unsigned));API(cuDeviceGet,(int *,int));API(cuCtxCreate_v2,(void **,unsigned,int));
API(cuModuleLoad,(void **,const char *));API(cuModuleGetFunction,(void **,void *,const char *));
API(cuMemHostAlloc,(void **,size_t,unsigned));API(cuMemHostGetDevicePointer_v2,(deviceptr *,void *,unsigned));
API(cuMemAlloc_v2,(deviceptr *,size_t));API(cuMemFree_v2,(deviceptr));
API(cuMemcpyHtoD_v2,(deviceptr,const void *,size_t));API(cuMemcpyDtoH_v2,(void *,deviceptr,size_t));
API(cuMemsetD32_v2,(deviceptr,unsigned,size_t));
API(cuLaunchKernel,(void *,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,void *,void **,void **));
API(cuCtxSynchronize,(void));API(cuMemFreeHost,(void *));API(cuModuleUnload,(void *));API(cuCtxDestroy_v2,(void *));
#define LOAD(n) do{*(void **)(&n)=dlsym(lib,#n);if(!n){printf("REQUEST_MISSING %s\n",#n);return 2;}}while(0)
#define CHECK(c) do{int e=(c);printf("REQUEST_CUDA %s status=%d\n",#c,e);if(e)return 3;}while(0)
static uint64_t now_ns(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return (uint64_t)t.tv_sec*1000000000ULL+t.tv_nsec;}
static __attribute__((unused)) void *map_file(const char *name,size_t *bytes)
{
 struct stat st;int fd=open(name,O_RDONLY);if(fd<0||fstat(fd,&st))return MAP_FAILED;
 *bytes=st.st_size;void *p=mmap(NULL,*bytes,PROT_READ,MAP_PRIVATE,fd,0);close(fd);return p;
}
static int step(volatile uint32_t *q,unsigned *serial,unsigned token,unsigned position,unsigned *result)
{
 q[2]=token;q[3]=position;__atomic_store_n(q,++*serial,__ATOMIC_RELEASE);
 uint64_t deadline=now_ns()+20000000000ULL;
 while(__atomic_load_n(q+1,__ATOMIC_ACQUIRE)!=*serial){if(now_ns()>deadline)return 1;usleep(100);}
 if(q[5])return 1;
 *result=q[4];return 0;
}

#endif
