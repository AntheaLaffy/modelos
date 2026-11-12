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
static int timeline;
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
#include "capture-links.h"
#include "capture-moves.h"
/* Optional production timeline, including the kernels executed by graphs.
 * No CUDA API or device code runs here; Activity supplies device timestamps. */
static void activity_record(const CUpti_Activity *record) {
 if(record->kind==CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL||record->kind==CUPTI_ACTIVITY_KIND_KERNEL) {
  const CUpti_ActivityKernel10 *k=(const void *)record;
  fprintf(logfile,"{\"event\":\"gpu_kernel\",\"pid\":%d,\"start_ns\":%llu,\"end_ns\":%llu,\"context\":%u,\"stream\":%u,\"correlation\":%u,\"graph\":%u,\"graph_node\":%llu,\"grid\":[%d,%d,%d],\"block\":[%d,%d,%d],\"registers\":%u,\"static_shared\":%d,\"dynamic_shared\":%d,\"name\":",
   getpid(),(unsigned long long)k->start,(unsigned long long)k->end,k->contextId,k->streamId,k->correlationId,k->graphId,(unsigned long long)k->graphNodeId,k->gridX,k->gridY,k->gridZ,k->blockX,k->blockY,k->blockZ,(unsigned)k->registersPerThread,k->staticSharedMemory,k->dynamicSharedMemory);
  quoted(k->name?k->name:"");fprintf(logfile,"}\n");
 } else if(record->kind==CUPTI_ACTIVITY_KIND_MEMCPY) {
  const CUpti_ActivityMemcpy6 *m=(const void *)record;
  fprintf(logfile,"{\"event\":\"gpu_copy\",\"pid\":%d,\"start_ns\":%llu,\"end_ns\":%llu,\"context\":%u,\"stream\":%u,\"correlation\":%u,\"graph\":%u,\"graph_node\":%llu,\"bytes\":%llu,\"copy_kind\":%u,\"src_kind\":%u,\"dst_kind\":%u}\n",
   getpid(),(unsigned long long)m->start,(unsigned long long)m->end,m->contextId,m->streamId,m->correlationId,m->graphId,(unsigned long long)m->graphNodeId,(unsigned long long)m->bytes,m->copyKind,m->srcKind,m->dstKind);
 } else if(record->kind==CUPTI_ACTIVITY_KIND_MEMSET) {
  const CUpti_ActivityMemset4 *m=(const void *)record;
  fprintf(logfile,"{\"event\":\"gpu_memset\",\"pid\":%d,\"start_ns\":%llu,\"end_ns\":%llu,\"context\":%u,\"stream\":%u,\"correlation\":%u,\"graph\":%u,\"graph_node\":%llu,\"bytes\":%llu,\"value\":%u}\n",getpid(),(unsigned long long)m->start,(unsigned long long)m->end,m->contextId,m->streamId,m->correlationId,m->graphId,(unsigned long long)m->graphNodeId,(unsigned long long)m->bytes,m->value);
 } else if(record->kind==CUPTI_ACTIVITY_KIND_SYNCHRONIZATION) {
  const CUpti_ActivitySynchronization2 *s=(const void *)record;
  fprintf(logfile,"{\"event\":\"synchronization\",\"pid\":%d,\"start_ns\":%llu,\"end_ns\":%llu,\"context\":%u,\"stream\":%u,\"correlation\":%u,\"type\":%u,\"cuda_event\":%u}\n",
   getpid(),(unsigned long long)s->start,(unsigned long long)s->end,s->contextId,s->streamId,s->correlationId,(unsigned)s->type,s->cudaEventId);
 } else if(record->kind==CUPTI_ACTIVITY_KIND_DRIVER||record->kind==CUPTI_ACTIVITY_KIND_RUNTIME) {
  const CUpti_ActivityAPI *a=(const void *)record;
  fprintf(logfile,"{\"event\":\"%s\",\"pid\":%u,\"thread\":%u,\"start_ns\":%llu,\"end_ns\":%llu,\"callback\":%u,\"correlation\":%u,\"return\":%u}\n",
   record->kind==CUPTI_ACTIVITY_KIND_DRIVER?"driver_api":"runtime_api",a->processId,a->threadId,(unsigned long long)a->start,(unsigned long long)a->end,a->cbid,a->correlationId,a->returnValue);
 }
}
static void CUPTIAPI activity_buffer(uint8_t **buffer,size_t *bytes,size_t *records) {
 *bytes=1<<20;*records=0;*buffer=malloc(*bytes);
 if(!*buffer)*bytes=0;
}
static void CUPTIAPI activity_complete(CUcontext context,uint32_t stream,uint8_t *buffer,size_t bytes,size_t valid) {
 /* CUPTI's in/out iterator takes NULL for the first record of EACH buffer. */
 (void)bytes;CUpti_Activity *record=NULL;CUptiResult rc;
 pthread_mutex_lock(&lock);
 while((rc=cuptiActivityGetNextRecord(buffer,valid,&record))==CUPTI_SUCCESS)activity_record(record);
 size_t dropped=0;CUptiResult status=cuptiActivityGetNumDroppedRecords(context,stream,&dropped);
 fprintf(logfile,"{\"event\":\"activity_buffer\",\"pid\":%d,\"valid_bytes\":%zu,\"dropped\":%zu,\"status\":%d,\"record_status\":%d}\n",getpid(),valid,dropped,status,rc);
 fflush(logfile);pthread_mutex_unlock(&lock);free(buffer);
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
   struct kernel_info *before=kernel_infos;
   read_module((const unsigned char*)m->pCubin,m->cubinSize);
   for(struct kernel_info *k=kernel_infos;k!=before;k=k->next)k->module_id=m->moduleId;
  }
  fprintf(logfile,"{\"event\":\"module\",\"pid\":%d,\"module_id\":%u,\"bytes\":%zu,\"saved\":%d,\"api_correlation\":%u,\"api_domain\":%u}\n",getpid(),m->moduleId,m->cubinSize,saved,link_correlation(),link_domain());
 } else if(domain==CUPTI_CB_DOMAIN_RESOURCE&&id==CUPTI_CBID_RESOURCE_MODULE_UNLOAD_STARTING) {
  const CUpti_ResourceData *r=data;const CUpti_ModuleResourceData *m=r->resourceDescriptor;
  if(m){forget_module_abi(m->moduleId);fprintf(logfile,"{\"event\":\"module_unload\",\"pid\":%d,\"module_id\":%u}\n",getpid(),m->moduleId);}
 } else if(timeline&&domain==CUPTI_CB_DOMAIN_RESOURCE) {
  const CUpti_ResourceData *r=data;
  if(r->resourceDescriptor)link_graph(r->resourceDescriptor,id);
  else fprintf(logfile,"{\"event\":\"gap\",\"reason\":\"missing graph resource descriptor\"}\n");
 } else if(timeline&&domain==CUPTI_CB_DOMAIN_RUNTIME_API) {
  const CUpti_CallbackData *d=data;
  link_api_domain(d,id,domain);
  if(d->callbackSite==CUPTI_API_ENTER)record_runtime_move(d,id);
 } else if(domain==CUPTI_CB_DOMAIN_DRIVER_API) {
  const CUpti_CallbackData *d=data;
  if(timeline)link_api(d,id);
  if((id==CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiate || id==CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiate_v2 || id==CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiateWithFlags || id==CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiateWithParams || id==CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiateWithParams_ptsz) && d->callbackSite==CUPTI_API_EXIT && *(CUresult*)d->functionReturnValue==CUDA_SUCCESS) {
   /* These three parameter structs share their first two fields. */
   const cuGraphInstantiateWithFlags_params *p=d->functionParams;
   fprintf(logfile,"{\"event\":\"graph\",\"pid\":%d,\"executable\":\"%p\",\"source_graph\":\"%p\",\"nodes\":null}\n",getpid(),(void*)*p->phGraphExec,(void*)p->hGraph);goto done;
  }
  if(d->callbackSite!=CUPTI_API_ENTER) goto done;
  if(timeline&&record_driver_move(d,id))goto done;
  if(id==CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch || id==CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch_ptsz) {
   const cuGraphLaunch_params *p=d->functionParams;char phase[80];phase_name(phase);
   fprintf(logfile,"{\"event\":\"graph_launch\",\"pid\":%d,\"executable\":\"%p\",\"stream\":\"%p\",\"correlation\":%u,\"phase\":",getpid(),(void*)p->hGraph,(void*)p->hStream,d->correlationId);quoted(phase);fprintf(logfile,"}\n");goto done;
  }
  CUfunction fn=NULL; void **params=NULL; void **extra=NULL;
  const CUlaunchConfig *config=NULL;
  unsigned gx,gy,gz,bx,by,bz,sm;CUstream stream;
  if(id==CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel || id==CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel_ptsz) {
   const cuLaunchKernel_params *p=d->functionParams;
   fn=p->f;params=p->kernelParams;extra=p->extra;stream=p->hStream;
   gx=p->gridDimX;gy=p->gridDimY;gz=p->gridDimZ;bx=p->blockDimX;by=p->blockDimY;bz=p->blockDimZ;sm=p->sharedMemBytes;
  } else if(id==CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx || id==CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx_ptsz) {
   const cuLaunchKernelEx_params *p=d->functionParams; const CUlaunchConfig *c=p->config;config=c;
   fn=p->f;params=p->kernelParams;extra=p->extra;stream=c->hStream;
   gx=c->gridDimX;gy=c->gridDimY;gz=c->gridDimZ;bx=c->blockDimX;by=c->blockDimY;bz=c->blockDimZ;sm=c->sharedMemBytes;
  } else goto done;
  char phase[80];phase_name(phase);
  const char *name=d->symbolName?d->symbolName:"unknown";
  struct kernel_info *info=find_kernel((void*)fn,name);
  char key[768];snprintf(key,sizeof(key),"%s:%p:%u,%u,%u:%u,%u,%u:%u:%d",phase,(void*)fn,gx,gy,gz,bx,by,bz,sm,info!=NULL);
  if(!timeline) {
   for(unsigned i=0;i<nseen;i++)if(!strcmp(seen[i],key))goto done;
   if(nseen>=8192) {fprintf(logfile,"{\"event\":\"gap\",\"reason\":\"launch table full\"}\n");goto done;}
   strcpy(seen[nseen++],key);
  }
  int regs=info?info->registers:-1,shared=info?info->shared:-1;
  fprintf(logfile,"{\"event\":\"launch\",\"pid\":%d,\"phase\":",getpid());quoted(phase);
  fprintf(logfile,",\"stream\":\"%p\",\"correlation\":%u",(void*)stream,d->correlationId);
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
 timeline=getenv("MODELOS_CAPTURE_TIMELINE")&&strcmp(getenv("MODELOS_CAPTURE_TIMELINE"),"0");
 if(timeline) {
  status=cuptiActivityRegisterCallbacks(activity_buffer,activity_complete);
  fprintf(logfile,"{\"event\":\"activity_setup\",\"operation\":\"callbacks\",\"status\":%d}\n",status);
  const CUpti_ActivityKind kinds[]={CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL,CUPTI_ACTIVITY_KIND_MEMCPY,CUPTI_ACTIVITY_KIND_MEMSET,CUPTI_ACTIVITY_KIND_SYNCHRONIZATION,CUPTI_ACTIVITY_KIND_DRIVER,CUPTI_ACTIVITY_KIND_RUNTIME};
  for(unsigned i=0;i<sizeof(kinds)/sizeof(*kinds);i++) {
   status=cuptiActivityEnable(kinds[i]);
   fprintf(logfile,"{\"event\":\"activity_setup\",\"kind\":%u,\"status\":%d}\n",(unsigned)kinds[i],status);
  }
  status=cuptiActivityFlushPeriod(100);
  fprintf(logfile,"{\"event\":\"activity_setup\",\"operation\":\"flush_100ms\",\"status\":%d}\n",status);
  fflush(logfile);
 }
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
 if(timeline) {
  const CUpti_CallbackId resources[]={CUPTI_CBID_RESOURCE_MODULE_UNLOAD_STARTING,CUPTI_CBID_RESOURCE_GRAPHNODE_CREATED,CUPTI_CBID_RESOURCE_GRAPHNODE_CLONED,
   CUPTI_CBID_RESOURCE_GRAPHNODE_DEPENDENCY_CREATED,CUPTI_CBID_RESOURCE_GRAPHNODE_DEPENDENCY_DESTROY_STARTING,
   CUPTI_CBID_RESOURCE_GRAPH_NODE_UPDATED,CUPTI_CBID_RESOURCE_GRAPH_NODE_SET_PARAMS};
  const CUpti_CallbackId apis[]={CUPTI_DRIVER_TRACE_CBID_cuModuleLoad,CUPTI_DRIVER_TRACE_CBID_cuModuleLoadData,CUPTI_DRIVER_TRACE_CBID_cuModuleLoadDataEx,
   CUPTI_DRIVER_TRACE_CBID_cuModuleLoadFatBinary,CUPTI_DRIVER_TRACE_CBID_cuModuleGetFunction,
   CUPTI_DRIVER_TRACE_CBID_cuLibraryGetModule,CUPTI_DRIVER_TRACE_CBID_cuLibraryGetKernel,CUPTI_DRIVER_TRACE_CBID_cuKernelGetFunction,
   CUPTI_DRIVER_TRACE_CBID_cuGraphKernelNodeSetParams,CUPTI_DRIVER_TRACE_CBID_cuGraphExecKernelNodeSetParams,
   CUPTI_DRIVER_TRACE_CBID_cuGraphKernelNodeSetParams_v2,CUPTI_DRIVER_TRACE_CBID_cuGraphExecKernelNodeSetParams_v2};
  for(unsigned i=0;i<sizeof(resources)/sizeof(*resources);i++) {
   status=cuptiEnableCallback(1,subscriber,CUPTI_CB_DOMAIN_RESOURCE,resources[i]);
   fprintf(logfile,"{\"event\":\"activity_setup\",\"resource_callback\":%u,\"status\":%d}\n",resources[i],status);
  }
  for(unsigned i=0;i<sizeof(apis)/sizeof(*apis);i++) {
   status=cuptiEnableCallback(1,subscriber,CUPTI_CB_DOMAIN_DRIVER_API,apis[i]);
   fprintf(logfile,"{\"event\":\"activity_setup\",\"api_callback\":%u,\"status\":%d}\n",apis[i],status);
  }
  for(unsigned i=0;i<sizeof(move_driver_apis)/sizeof(*move_driver_apis);i++) {
   status=cuptiEnableCallback(1,subscriber,CUPTI_CB_DOMAIN_DRIVER_API,move_driver_apis[i]);
   fprintf(logfile,"{\"event\":\"activity_setup\",\"domain\":%u,\"api_callback\":%u,\"status\":%d}\n",CUPTI_CB_DOMAIN_DRIVER_API,move_driver_apis[i],status);
  }
  for(unsigned i=0;i<sizeof(move_runtime_apis)/sizeof(*move_runtime_apis);i++) {
   status=cuptiEnableCallback(1,subscriber,CUPTI_CB_DOMAIN_RUNTIME_API,move_runtime_apis[i]);
   fprintf(logfile,"{\"event\":\"activity_setup\",\"domain\":%u,\"api_callback\":%u,\"status\":%d}\n",CUPTI_CB_DOMAIN_RUNTIME_API,move_runtime_apis[i],status);
  }
 }
}
__attribute__((destructor)) static void finish_capture(void) {
 if(timeline&&logfile)cuptiActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED);
}
#ifdef CAPTURE_TIMELINE_TEST
int main(void) {
 logfile=stdout;
 CUpti_ActivityKernel10 kernel={.kind=CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL,.start=10,.end=20,.streamId=3,.correlationId=7,.graphId=4,.graphNodeId=99,.gridX=2,.gridY=3,.gridZ=1,.blockX=32,.blockY=4,.blockZ=1,.registersPerThread=24,.name="fixture\\\"kernel"};
 CUpti_ActivityMemcpy6 copy={.kind=CUPTI_ACTIVITY_KIND_MEMCPY,.start=21,.end=24,.streamId=5,.correlationId=8,.bytes=4096,.copyKind=1};
 CUpti_ActivitySynchronization2 sync={.kind=CUPTI_ACTIVITY_KIND_SYNCHRONIZATION,.start=24,.end=30,.streamId=5,.correlationId=9};
 activity_record((const void *)&kernel);activity_record((const void *)&copy);activity_record((const void *)&sync);return 0;
}
#endif
