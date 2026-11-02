// SPDX-License-Identifier: MIT
/* Builder-only CUPTI capture. Never linked into the ModelOS guest. */
#include <cuda.h>
#include <cupti.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <stdint.h>

static CUpti_SubscriberHandle subscriber;
static pthread_mutex_t lock=PTHREAD_MUTEX_INITIALIZER;
static __thread int nested;
static const char *root;
static FILE *logfile;
static unsigned long total;
static char seen[8192][768];
static unsigned nseen;
static __thread unsigned load_events,last_loaded_module;
void modelos_begin_module_load(void){load_events=0;}
unsigned modelos_module_load_count(void){return load_events;}
unsigned modelos_last_loaded_module(void){return last_loaded_module;}
#include "capture-elf.h"
static void phase_name(char phase[80]) {
 char path[1024];strcpy(phase,"startup");snprintf(path,sizeof(path),"%s/phase",root);
 FILE *f=fopen(path,"r");if(f){if(!fgets(phase,80,f))strcpy(phase,"unknown");fclose(f);}
 phase[strcspn(phase,"\r\n")]=0;
}
static void quoted(const char *s) {
 fputc('"',logfile);
 for(;*s;s++) { if(*s=='"'||*s=='\\') fputc('\\',logfile); if((unsigned char)*s>=32) fputc(*s,logfile); }
 fputc('"',logfile);
}
static void CUPTIAPI callback(void *unused, CUpti_CallbackDomain domain, CUpti_CallbackId id, const void *data) {
 (void)unused;
 if(nested) return;
 nested=1;
 pthread_mutex_lock(&lock);
 if(domain==CUPTI_CB_DOMAIN_RESOURCE && id==CUPTI_CBID_RESOURCE_MODULE_LOADED) {
  const CUpti_ResourceData *r=data;
  const CUpti_ModuleResourceData *m=r->resourceDescriptor;
  load_events++;last_loaded_module=m->moduleId;
  char path[1024]; snprintf(path,sizeof(path),"%s/module-%d-%u.cubin",root,getpid(),m->moduleId);
  int saved=0;
  if(m->cubinSize && total+m->cubinSize<2UL*1024*1024*1024) {
   FILE *f=fopen(path,"wb");
   if(f) {saved=fwrite(m->pCubin,1,m->cubinSize,f)==m->cubinSize;fclose(f);total+=m->cubinSize;}
   read_module((const unsigned char*)m->pCubin,m->cubinSize);
  }
  fprintf(logfile,"{\"event\":\"module\",\"pid\":%d,\"module_id\":%u,\"bytes\":%zu,\"saved\":%d}\n",getpid(),m->moduleId,m->cubinSize,saved);
 } else if(domain==CUPTI_CB_DOMAIN_DRIVER_API) {
  const CUpti_CallbackData *d=data;
  if((id==CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiate || id==CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiate_v2 || id==CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiateWithFlags || id==CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiateWithParams || id==CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiateWithParams_ptsz) && d->callbackSite==CUPTI_API_EXIT && *(CUresult*)d->functionReturnValue==CUDA_SUCCESS) {
   /* These three parameter structs share their first two fields. */
   const cuGraphInstantiateWithFlags_params *p=d->functionParams;
   fprintf(logfile,"{\"event\":\"graph\",\"pid\":%d,\"executable\":\"%p\",\"source_graph\":\"%p\",\"nodes\":null}\n",getpid(),(void*)*p->phGraphExec,(void*)p->hGraph);goto done;
  }
  if(d->callbackSite!=CUPTI_API_ENTER) goto done;
  if(id==CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch || id==CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch_ptsz) {
   const cuGraphLaunch_params *p=d->functionParams;char phase[80];phase_name(phase);
   fprintf(logfile,"{\"event\":\"graph_launch\",\"pid\":%d,\"executable\":\"%p\",\"phase\":",getpid(),(void*)p->hGraph);quoted(phase);fprintf(logfile,"}\n");goto done;
  }
  CUfunction fn=NULL; void **params=NULL; void **extra=NULL;
  const CUlaunchConfig *config=NULL;
  unsigned gx,gy,gz,bx,by,bz,sm;
  if(id==CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel || id==CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel_ptsz) {
   const cuLaunchKernel_params *p=d->functionParams;
   fn=p->f;params=p->kernelParams;extra=p->extra;
   gx=p->gridDimX;gy=p->gridDimY;gz=p->gridDimZ;bx=p->blockDimX;by=p->blockDimY;bz=p->blockDimZ;sm=p->sharedMemBytes;
  } else if(id==CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx || id==CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx_ptsz) {
   const cuLaunchKernelEx_params *p=d->functionParams; const CUlaunchConfig *c=p->config;config=c;
   fn=p->f;params=p->kernelParams;extra=p->extra;
   gx=c->gridDimX;gy=c->gridDimY;gz=c->gridDimZ;bx=c->blockDimX;by=c->blockDimY;bz=c->blockDimZ;sm=c->sharedMemBytes;
  } else goto done;
  char phase[80];phase_name(phase);
  const char *name=d->symbolName?d->symbolName:"unknown";
  struct kernel_info *info=find_kernel((void*)fn,name);
  char key[768];snprintf(key,sizeof(key),"%s:%p:%u,%u,%u:%u,%u,%u:%u:%d",phase,(void*)fn,gx,gy,gz,bx,by,bz,sm,info!=NULL);
  for(unsigned i=0;i<nseen;i++)if(!strcmp(seen[i],key))goto done;
  if(nseen>=8192) {fprintf(logfile,"{\"event\":\"gap\",\"reason\":\"launch table full\"}\n");goto done;}
  strcpy(seen[nseen++],key);
  int regs=info?info->registers:-1,shared=info?info->shared:-1;
  fprintf(logfile,"{\"event\":\"launch\",\"pid\":%d,\"phase\":",getpid());quoted(phase);
  fprintf(logfile,",\"function\":%llu,\"name\":",(unsigned long long)(uintptr_t)fn);quoted(name);
  fprintf(logfile,",\"grid\":[%u,%u,%u],\"block\":[%u,%u,%u],\"dynamic_shared\":%u,\"static_shared\":%d,\"registers\":%d,\"extra\":%s,\"attributes\":[",gx,gy,gz,bx,by,bz,sm,shared,regs,extra?"true":"false");
  if(config)for(unsigned i=0;i<config->numAttrs;i++) {
   const CUlaunchAttribute *a=config->attrs+i;if(i)fputc(',',logfile);
   fprintf(logfile,"{\"id\":%d",a->id);
   if(a->id==CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION)fprintf(logfile,",\"programmatic_stream_serialization\":%d",a->value.programmaticStreamSerializationAllowed);
   else if(a->id==CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION)fprintf(logfile,",\"cluster\":[%u,%u,%u]",a->value.clusterDim.x,a->value.clusterDim.y,a->value.clusterDim.z);
   else if(a->id==CU_LAUNCH_ATTRIBUTE_COOPERATIVE)fprintf(logfile,",\"cooperative\":%d",a->value.cooperative);
   else if(a->id==CU_LAUNCH_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT)fprintf(logfile,",\"shared_memory_carveout\":%u",a->value.sharedMemCarveout);
   else fprintf(logfile,",\"value\":\"unknown\"");
   fputc('}',logfile);
  }
  fprintf(logfile,"],\"parameters\":[");
  if(info&&params)for(size_t i=0;i<info->count;i++) {
   size_t offset=info->params[i].offset,size=info->params[i].size;
   if(i)fputc(',',logfile);
   fprintf(logfile,"{\"index\":%zu,\"offset\":%zu,\"size\":%zu,\"hex\":\"",i,offset,size);
   if(size<=4096 && params[i])for(size_t j=0;j<size;j++)fprintf(logfile,"%02x",((unsigned char*)params[i])[j]);
   fprintf(logfile,"\"}");
  }
  fprintf(logfile,"]}\n");
 }
done:
 fflush(logfile);pthread_mutex_unlock(&lock);nested=0;
}
#ifdef CAPTURE_SCHEMA_MAIN
int main(int argc,char **argv) {
 if(argc!=2)return 2;
 FILE *f=fopen(argv[1],"rb");if(!f)return 2;
 fseek(f,0,SEEK_END);size_t n=ftell(f);rewind(f);unsigned char *b=malloc(n);if(fread(b,1,n,f)!=n)return 2;fclose(f);read_module(b,n);
 for(struct kernel_info *k=kernel_infos;k;k=k->next){printf("KERNEL %s regs=%d shared=%d params=%u\n",k->name,k->registers,k->shared,k->count);for(unsigned i=0;i<k->count;i++)printf("PARAM %u %u %u\n",i,k->params[i].offset,k->params[i].size);}return 0;
}
#endif
__attribute__((constructor)) static void initialize(void) {
 root=getenv("MODELOS_KERNEL_CAPTURE");if(!root)return;
 char path[1024];snprintf(path,sizeof(path),"%s/cupti-%d.jsonl",root,getpid());
 logfile=fopen(path,"a");if(!logfile)return;
 CUptiResult status=cuptiSubscribe(&subscriber,callback,NULL);
 fprintf(logfile,"{\"event\":\"subscribe\",\"status\":%d}\n",status);fflush(logfile);
 if(status!=CUPTI_SUCCESS)return;
 cuptiEnableCallback(1,subscriber,CUPTI_CB_DOMAIN_RESOURCE,CUPTI_CBID_RESOURCE_MODULE_LOADED);
 cuptiEnableCallback(1,subscriber,CUPTI_CB_DOMAIN_DRIVER_API,CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel);
 cuptiEnableCallback(1,subscriber,CUPTI_CB_DOMAIN_DRIVER_API,CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel_ptsz);
 cuptiEnableCallback(1,subscriber,CUPTI_CB_DOMAIN_DRIVER_API,CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx);
 cuptiEnableCallback(1,subscriber,CUPTI_CB_DOMAIN_DRIVER_API,CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx_ptsz);
 cuptiEnableCallback(1,subscriber,CUPTI_CB_DOMAIN_DRIVER_API,CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiateWithFlags);
 cuptiEnableCallback(1,subscriber,CUPTI_CB_DOMAIN_DRIVER_API,CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiate);
 cuptiEnableCallback(1,subscriber,CUPTI_CB_DOMAIN_DRIVER_API,CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiate_v2);
 cuptiEnableCallback(1,subscriber,CUPTI_CB_DOMAIN_DRIVER_API,CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiateWithParams);
 cuptiEnableCallback(1,subscriber,CUPTI_CB_DOMAIN_DRIVER_API,CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiateWithParams_ptsz);
 cuptiEnableCallback(1,subscriber,CUPTI_CB_DOMAIN_DRIVER_API,CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch);
 cuptiEnableCallback(1,subscriber,CUPTI_CB_DOMAIN_DRIVER_API,CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch_ptsz);
}
