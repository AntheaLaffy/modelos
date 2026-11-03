// SPDX-License-Identifier: MIT
/* Measurement parent for the tuned C control. No Python before first token.
 * Retain and lock the already cached raw image across two fresh CUDA contexts. */
#define _GNU_SOURCE
#include <errno.h>
#include <dlfcn.h>
#include <cuda.h>
#include <fcntl.h>
#include <sched.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec+t.tv_nsec*1e-9; }
static void fail(const char *what) { perror(what); exit(1); }
int main(int argc,char **argv) {
 if(argc!=2&&argc<4)return 2;
 setbuf(stdout,NULL);
 const char *image=argc==2?"/workspaces/models/qwen3-0.6b/qwen3-bf16.bin":argv[2];
 int fd=open(image,O_RDONLY);
 struct stat st;if(fd<0||fstat(fd,&st))fail("weights");
 double start=now();
 struct rlimit limit={RLIM_INFINITY,RLIM_INFINITY};if(setrlimit(RLIMIT_MEMLOCK,&limit))fail("memlock limit");
 void *weights=mmap(NULL,st.st_size,PROT_READ,MAP_PRIVATE|MAP_POPULATE,fd,0);
 if(weights==MAP_FAILED||mlock(weights,st.st_size))fail("locked image");
 size_t pages=(st.st_size+4095)/4096;unsigned char *resident=malloc(pages);
 if(!resident)fail("residency allocation");
 printf("COLD_PAGECACHE_READY {\"guest_time\":%.9f,\"read_seconds\":%.9f,\"mlock\":true}\n",now(),now()-start);
 for(unsigned stage=0;stage<2;stage++) {
  if(mincore(weights,st.st_size,resident))fail("mincore");
  for(size_t i=0;i<pages;i++)if(!(resident[i]&1)){errno=ENOENT;fail("nonresident image page");}
  printf("COLD_RESIDENCY {\"stage\":%u,\"pages\":%zu,\"resident\":%zu}\n",stage,pages,pages);
  char log[4096],done[4096];
  snprintf(log,sizeof(log),"%s/server-%u.log",argv[1],stage);
  snprintf(done,sizeof(done),"%s/done-%u",argv[1],stage);
  pid_t pid=fork();if(pid<0)fail("fork");
  if(!pid) {
   if(setsid()<0)fail("setsid");
   if(argc==2){cpu_set_t cpus;CPU_ZERO(&cpus);CPU_SET(0,&cpus);if(sched_setaffinity(0,sizeof(cpus),&cpus))fail("affinity");}
   int out=open(log,O_WRONLY|O_CREAT|O_TRUNC,0644);if(out<0||dup2(out,1)<0||dup2(out,2)<0)fail("server log");
   if(argc>3)execv(argv[3],argv+3);
   else execl("/workspaces/build/core-linux-control/server","server",(char *)NULL);
   fail("exec server");
  }
  printf("COLD_SPAWN {\"stage\":%u,\"pid\":%d,\"guest_time\":%.9f}\n",stage,pid,now());
  int status;
  while(access(done,F_OK)) {
   if(waitpid(pid,&status,WNOHANG)==pid){fprintf(stderr,"server exited: %d\n",status);return 1;}
   usleep(10000);
  }
  if(kill(-pid,SIGKILL)&&errno!=ESRCH)fail("stop process group");
  if(waitpid(pid,&status,0)<0)fail("wait server");
  printf("COLD_STOP {\"stage\":%u,\"guest_time\":%.9f}\n",stage,now());
 }
 // Diagnostic runs after both timed tokens, so cuInit cannot warm startup.
 void *lib=dlopen("libcuda.so.1",RTLD_NOW);
 if(lib) {
  __typeof__(&cuInit) init=dlsym(lib,"cuInit");
  __typeof__(&cuMemGetAllocationGranularity) granularity=dlsym(lib,"cuMemGetAllocationGranularity");
  __typeof__(&cuDeviceGetAttribute) attribute=dlsym(lib,"cuDeviceGetAttribute");
  CUmemAllocationProp prop={.type=CU_MEM_ALLOCATION_TYPE_PINNED,.location={.type=CU_MEM_LOCATION_TYPE_DEVICE,.id=0}};
  size_t minimum=0,recommended=0;int vmm=0;
  CUresult status=init?init(0):CUDA_ERROR_NOT_INITIALIZED;
  CUresult a=status,b=status,c=status;
  if(status==CUDA_SUCCESS&&granularity&&attribute){
   a=granularity(&minimum,&prop,CU_MEM_ALLOC_GRANULARITY_MINIMUM);
   b=granularity(&recommended,&prop,CU_MEM_ALLOC_GRANULARITY_RECOMMENDED);
   c=attribute(&vmm,CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,0);
  }
  printf("COLD_VMM {\"init_status\":%u,\"min_status\":%u,\"recommended_status\":%u,\"supported_status\":%u,\"minimum_bytes\":%zu,\"recommended_bytes\":%zu,\"supported\":%d}\n",status,a,b,c,minimum,recommended,vmm);
 }
 puts("COLD_SERVICE_PASS");free(resident);munlock(weights,st.st_size);munmap(weights,st.st_size);close(fd);return 0;
}
