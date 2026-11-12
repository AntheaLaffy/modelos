// SPDX-License-Identifier: MIT
/* Host-only CUPTI provenance. These queries are CUPTI APIs, never CUDA APIs.
 * A resource graph-node callback occurs inside the creating API's enter/exit
 * pair. Keep nested calls distinct rather than matching kernel names. */
struct link_frame {unsigned correlation,module_before;};
static __thread struct link_frame link_frames[32];
static __thread unsigned link_depth,link_overflow;
static unsigned link_correlation(void) {
 return !link_overflow&&link_depth?link_frames[link_depth-1].correlation:0;
}
static void link_graph(const CUpti_GraphData *g,unsigned operation) {
 uint64_t node=0,original=0,dependency=0;uint32_t graph=0;
 CUptiResult ns=g->node?cuptiGetGraphNodeId(g->node,&node):CUPTI_ERROR_INVALID_PARAMETER;
 CUptiResult os=g->originalNode?cuptiGetGraphNodeId(g->originalNode,&original):CUPTI_ERROR_INVALID_PARAMETER;
 CUptiResult ds=g->dependency?cuptiGetGraphNodeId(g->dependency,&dependency):CUPTI_ERROR_INVALID_PARAMETER;
 CUptiResult gs=g->graph?cuptiGetGraphId(g->graph,&graph):CUPTI_ERROR_INVALID_PARAMETER;
 fprintf(logfile,"{\"event\":\"graph_node\",\"pid\":%d,\"operation\":%u,\"api_correlation\":%u,\"graph\":%u,\"node\":%llu,\"original_node\":%llu,\"dependency\":%llu,\"type\":%d,\"graph_status\":%d,\"node_status\":%d,\"original_status\":%d,\"dependency_status\":%d}\n",
  getpid(),operation,link_correlation(),graph,(unsigned long long)node,
  (unsigned long long)original,(unsigned long long)dependency,(int)g->nodeType,gs,ns,os,ds);
}
static void link_api(const CUpti_CallbackData *d,CUpti_CallbackId id) {
 uint64_t timestamp=0;CUptiResult ts=cuptiGetTimestamp(&timestamp);
 if(d->callbackSite==CUPTI_API_ENTER) {
  if(d->correlationData)*d->correlationData=ts==CUPTI_SUCCESS?timestamp:0;
  if(link_depth<32&&!link_overflow)link_frames[link_depth++]=(struct link_frame){d->correlationId,load_events};
  else {link_overflow++;fprintf(logfile,"{\"event\":\"gap\",\"reason\":\"API provenance stack overflow\"}\n");}
  return;
 }
 fprintf(logfile,"{\"event\":\"callback_api\",\"pid\":%d,\"thread\":%llu,\"start_ns\":%llu,\"end_ns\":%llu,\"callback\":%u,\"correlation\":%u,\"timestamp_status\":%d,\"return\":%d}\n",
  getpid(),(unsigned long long)pthread_self(),(unsigned long long)(d->correlationData?*d->correlationData:0),
  (unsigned long long)timestamp,id,d->correlationId,ts,d->functionReturnValue?(int)*(const CUresult *)d->functionReturnValue:-1);
 if(link_overflow){link_overflow--;return;}
 if(!link_depth||link_frames[link_depth-1].correlation!=d->correlationId) {
  fprintf(logfile,"{\"event\":\"gap\",\"reason\":\"API provenance stack mismatch\"}\n");return;
 }
 unsigned loads=load_events-link_frames[link_depth-1].module_before;
 if(d->functionReturnValue&&*(const CUresult *)d->functionReturnValue==CUDA_SUCCESS) {
  CUmodule module=NULL;
  if(id==CUPTI_DRIVER_TRACE_CBID_cuModuleLoadData||id==CUPTI_DRIVER_TRACE_CBID_cuModuleLoadDataEx||id==CUPTI_DRIVER_TRACE_CBID_cuModuleLoadFatBinary) {
   /* All three SDK parameter structures begin with CUmodule *module. */
   const cuModuleLoadData_params *p=d->functionParams;module=*p->module;
  } else if(id==CUPTI_DRIVER_TRACE_CBID_cuLibraryGetModule) {
   const cuLibraryGetModule_params *p=d->functionParams;module=*p->pMod;
   fprintf(logfile,"{\"event\":\"library_module\",\"pid\":%d,\"library\":\"%p\",\"module\":\"%p\"}\n",getpid(),(void *)p->library,(void *)module);
  } else if(id==CUPTI_DRIVER_TRACE_CBID_cuModuleGetFunction) {
   const cuModuleGetFunction_params *p=d->functionParams;
   fprintf(logfile,"{\"event\":\"function_bind\",\"pid\":%d,\"function\":%llu,\"module\":\"%p\",\"name\":",getpid(),(unsigned long long)(uintptr_t)*p->hfunc,(void *)p->hmod);
   quoted(p->name);fprintf(logfile,"}\n");
  } else if(id==CUPTI_DRIVER_TRACE_CBID_cuLibraryGetKernel) {
   const cuLibraryGetKernel_params *p=d->functionParams;
   fprintf(logfile,"{\"event\":\"library_kernel\",\"pid\":%d,\"kernel\":%llu,\"library\":\"%p\",\"name\":",getpid(),(unsigned long long)(uintptr_t)*p->pKernel,(void *)p->library);
   quoted(p->name);fprintf(logfile,"}\n");
  } else if(id==CUPTI_DRIVER_TRACE_CBID_cuKernelGetFunction) {
   const cuKernelGetFunction_params *p=d->functionParams;
   fprintf(logfile,"{\"event\":\"kernel_function\",\"pid\":%d,\"kernel\":%llu,\"function\":%llu}\n",getpid(),(unsigned long long)(uintptr_t)p->kernel,(unsigned long long)(uintptr_t)*p->pFunc);
  }
  if(module)fprintf(logfile,"{\"event\":\"module_bind\",\"pid\":%d,\"module\":\"%p\",\"loaded_modules\":%u,\"module_id\":%u,\"correlation\":%u}\n",getpid(),(void *)module,loads,loads==1?last_loaded_module:0,d->correlationId);
 }
 link_depth--;
}
