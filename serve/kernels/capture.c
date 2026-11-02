// SPDX-License-Identifier: MIT
/* Builder-only CUPTI capture. Never linked into the ModelOS guest. */
#include <cuda.h>
#include <cupti.h>
#include <dlfcn.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static CUpti_SubscriberHandle subscriber;
static pthread_mutex_t lock=PTHREAD_MUTEX_INITIALIZER;
static __thread int nested;
static const char *root;
static FILE *logfile;
static unsigned long total;
static char seen[8192][768];
static unsigned nseen;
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
  char path[1024]; snprintf(path,sizeof(path),"%s/module-%d-%u.cubin",root,getpid(),m->moduleId);
  int saved=0;
  if(m->cubinSize && total+m->cubinSize<2UL*1024*1024*1024) {
   FILE *f=fopen(path,"wb");
   if(f) {saved=fwrite(m->pCubin,1,m->cubinSize,f)==m->cubinSize;fclose(f);total+=m->cubinSize;}
  }
  fprintf(logfile,"{\"event\":\"module\",\"pid\":%d,\"module_id\":%u,\"bytes\":%zu,\"saved\":%d}\n",getpid(),m->moduleId,m->cubinSize,saved);
 } else if(domain==CUPTI_CB_DOMAIN_DRIVER_API) {
  const CUpti_CallbackData *d=data;
  if((id==CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiateWithFlags || id==CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiateWithParams || id==CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiateWithParams_ptsz) && d->callbackSite==CUPTI_API_EXIT && *(CUresult*)d->functionReturnValue==CUDA_SUCCESS) {
   /* These three parameter structs share their first two fields. */
   const cuGraphInstantiateWithFlags_params *p=d->functionParams;
   void *lib=dlopen("libcuda.so.1",RTLD_NOW);
   CUresult (*nodes)(CUgraph,CUgraphNode*,size_t*)=dlsym(lib,"cuGraphGetNodes");
   CUresult (*type)(CUgraphNode,CUgraphNodeType*)=dlsym(lib,"cuGraphNodeGetType");
   CUresult (*params)(CUgraphNode,CUDA_KERNEL_NODE_PARAMS*)=dlsym(lib,"cuGraphKernelNodeGetParams_v2");
   CUresult (*namefn)(const char**,CUfunction)=dlsym(lib,"cuFuncGetName");
   if(!params)params=dlsym(lib,"cuGraphKernelNodeGetParams");
   size_t count=0;CUresult status=nodes?nodes(p->hGraph,NULL,&count):CUDA_ERROR_NOT_SUPPORTED;
   CUgraphNode *list=count<=8192?calloc(count,sizeof(*list)):NULL;
   if(status==CUDA_SUCCESS && list && nodes(p->hGraph,list,&count)==CUDA_SUCCESS) {
    fprintf(logfile,"{\"event\":\"graph\",\"pid\":%d,\"executable\":\"%p\",\"nodes\":[",getpid(),(void*)*p->phGraphExec);
    for(size_t i=0;i<count;i++) {
     CUgraphNodeType t;CUDA_KERNEL_NODE_PARAMS v={0};const char *name="unknown";
     if(i)fputc(',',logfile);
     int kind_status=type?type(list[i],&t):CUDA_ERROR_NOT_SUPPORTED;
     fprintf(logfile,"{\"index\":%zu,\"type\":%d",i,kind_status==CUDA_SUCCESS?(int)t:-1);
     if(kind_status==CUDA_SUCCESS && t==CU_GRAPH_NODE_TYPE_KERNEL && params && params(list[i],&v)==CUDA_SUCCESS) {
      if(namefn)namefn(&name,v.func);
      fprintf(logfile,",\"name\":");quoted(name?name:"unknown");
      fprintf(logfile,",\"grid\":[%u,%u,%u],\"block\":[%u,%u,%u],\"dynamic_shared\":%u",v.gridDimX,v.gridDimY,v.gridDimZ,v.blockDimX,v.blockDimY,v.blockDimZ,v.sharedMemBytes);
     }
     fputc('}',logfile);
    }
    fprintf(logfile,"]}\n");
   } else fprintf(logfile,"{\"event\":\"gap\",\"reason\":\"graph enumeration failed\",\"status\":%d}\n",status);
   free(list);goto done;
  }
  if(d->callbackSite!=CUPTI_API_ENTER) goto done;
  if(id==CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch || id==CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch_ptsz) {
   const cuGraphLaunch_params *p=d->functionParams;char phase[80];phase_name(phase);
   fprintf(logfile,"{\"event\":\"graph_launch\",\"pid\":%d,\"executable\":\"%p\",\"phase\":",getpid(),(void*)p->hGraph);quoted(phase);fprintf(logfile,"}\n");goto done;
  }
  CUfunction fn=NULL; void **params=NULL; void **extra=NULL;
  unsigned gx,gy,gz,bx,by,bz,sm;
  if(id==CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel || id==CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel_ptsz) {
   const cuLaunchKernel_params *p=d->functionParams;
   fn=p->f;params=p->kernelParams;extra=p->extra;
   gx=p->gridDimX;gy=p->gridDimY;gz=p->gridDimZ;bx=p->blockDimX;by=p->blockDimY;bz=p->blockDimZ;sm=p->sharedMemBytes;
  } else if(id==CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx || id==CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx_ptsz) {
   const cuLaunchKernelEx_params *p=d->functionParams; const CUlaunchConfig *c=p->config;
   fn=p->f;params=p->kernelParams;extra=p->extra;
   gx=c->gridDimX;gy=c->gridDimY;gz=c->gridDimZ;bx=c->blockDimX;by=c->blockDimY;bz=c->blockDimZ;sm=c->sharedMemBytes;
  } else goto done;
  char phase[80];phase_name(phase);
  const char *name=d->symbolName?d->symbolName:"unknown";
  char key[768];snprintf(key,sizeof(key),"%s:%p:%u,%u,%u:%u,%u,%u:%u",phase,(void*)fn,gx,gy,gz,bx,by,bz,sm);
  for(unsigned i=0;i<nseen;i++)if(!strcmp(seen[i],key))goto done;
  if(nseen>=8192) {fprintf(logfile,"{\"event\":\"gap\",\"reason\":\"launch table full\"}\n");goto done;}
  strcpy(seen[nseen++],key);
  static CUresult (*attr)(int*,CUfunction_attribute,CUfunction);
  static CUresult (*paraminfo)(CUfunction,size_t,size_t*,size_t*);
  static CUresult (*getmodule)(CUmodule*,CUfunction);
  if(!attr) {void *lib=dlopen("libcuda.so.1",RTLD_NOW);attr=dlsym(lib,"cuFuncGetAttribute");paraminfo=dlsym(lib,"cuFuncGetParamInfo");getmodule=dlsym(lib,"cuFuncGetModule");}
  int regs=-1,shared=-1;CUmodule module=NULL;
  if(attr){attr(&regs,CU_FUNC_ATTRIBUTE_NUM_REGS,fn);attr(&shared,CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,fn);}
  if(getmodule)getmodule(&module,fn);
  fprintf(logfile,"{\"event\":\"launch\",\"pid\":%d,\"phase\":",getpid());quoted(phase);
  fprintf(logfile,",\"name\":");quoted(name);
  fprintf(logfile,",\"grid\":[%u,%u,%u],\"block\":[%u,%u,%u],\"dynamic_shared\":%u,\"static_shared\":%d,\"registers\":%d,\"extra\":%s,\"parameters\":[",gx,gy,gz,bx,by,bz,sm,shared,regs,extra?"true":"false");
  if(paraminfo&&params)for(size_t i=0;i<256;i++) {
   size_t offset=0,size=0;if(paraminfo(fn,i,&offset,&size)!=CUDA_SUCCESS)break;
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
 cuptiEnableCallback(1,subscriber,CUPTI_CB_DOMAIN_DRIVER_API,CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiateWithParams);
 cuptiEnableCallback(1,subscriber,CUPTI_CB_DOMAIN_DRIVER_API,CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiateWithParams_ptsz);
 cuptiEnableCallback(1,subscriber,CUPTI_CB_DOMAIN_DRIVER_API,CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch);
 cuptiEnableCallback(1,subscriber,CUPTI_CB_DOMAIN_DRIVER_API,CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch_ptsz);
}
