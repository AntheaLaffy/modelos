/* SPDX-License-Identifier: MIT */
/* CPU-only SDK metadata spies; no CUDA context, launch or device code. */
#define cuptiGetGraphNodeId test_node_id
#define cuptiGetGraphId test_graph_id
#define cuptiGetTimestamp test_timestamp
#include "../serve/kernels/capture.c"
#include <assert.h>

CUptiResult CUPTIAPI test_node_id(CUgraphNode node,uint64_t *id) {
 assert((uintptr_t)node==3||(uintptr_t)node==4);
 *id=(uintptr_t)node+1000;return CUPTI_SUCCESS;
}
CUptiResult CUPTIAPI test_graph_id(CUgraph graph,uint32_t *id) {
 (void)graph;(void)id;assert(0 && "unrelated graph handle must not be queried");
 return CUPTI_ERROR_INVALID_PARAMETER;
}
CUptiResult CUPTIAPI test_timestamp(uint64_t *value) {
 static uint64_t now=100;*value=now++;return CUPTI_SUCCESS;
}
static void api(unsigned correlation,CUpti_CallbackId id,const void *params,
                uint64_t *clock,CUpti_ApiCallbackSite site) {
 CUresult success=CUDA_SUCCESS;
 CUpti_CallbackData d={.callbackSite=site,.correlationId=correlation,
  .correlationData=clock,.functionParams=params,.functionReturnValue=&success};
 callback(NULL,CUPTI_CB_DOMAIN_DRIVER_API,id,&d);
}
int main(void) {
 logfile=stdout;timeline=1;
 /* Two real ABI descriptions with one entry name: a name-only lookup must
  * fail until the original module/function handles select the right one.
  * These are host metadata records, with no ELF or device instructions. */
 struct kernel_info first={.name="original-entry",.module_id=42,.count=1,
  .params={{.offset=0,.size=4}}};
 struct kernel_info second={.name="original-entry",.module_id=43,.count=1,
  .params={{.offset=0,.size=8}},.next=&first};
 kernel_infos=&second;
 assert(find_kernel((void *)(uintptr_t)99,"original-entry")==NULL);
 uint64_t outer=0,inner=0;
 CUmodule module=(CUmodule)(uintptr_t)50;
 cuModuleLoad_params load={.module=&module,.fname="original-production.cubin"};
 api(7,CUPTI_DRIVER_TRACE_CBID_cuModuleLoad,&load,&outer,CUPTI_API_ENTER);
 assert(link_correlation()==7);
 /* A nested API/resource pair must restore the outer producer correlation. */
 api(8,999,NULL,&inner,CUPTI_API_ENTER);
 CUpti_GraphData graph={.graph=(CUgraph)(uintptr_t)-1,.node=(CUgraphNode)(uintptr_t)3,
  .originalNode=(CUgraphNode)(uintptr_t)4,.dependency=(CUgraphNode)(uintptr_t)-1,
  .nodeType=CU_GRAPH_NODE_TYPE_KERNEL};
 CUpti_ResourceData resource={.resourceDescriptor=&graph};
 callback(NULL,CUPTI_CB_DOMAIN_RESOURCE,CUPTI_CBID_RESOURCE_GRAPHNODE_CLONED,&resource);
 api(8,999,NULL,&inner,CUPTI_API_EXIT);
 assert(link_correlation()==7);
 graph.dependency=(CUgraphNode)(uintptr_t)5;
 graph.originalNode=(CUgraphNode)(uintptr_t)-1;
 callback(NULL,CUPTI_CB_DOMAIN_RESOURCE,CUPTI_CBID_RESOURCE_GRAPHNODE_DEPENDENCY_CREATED,&resource);
 callback(NULL,CUPTI_CB_DOMAIN_RESOURCE,CUPTI_CBID_RESOURCE_GRAPHNODE_CREATED,&resource);
 load_events++;last_loaded_module=42;
 api(7,CUPTI_DRIVER_TRACE_CBID_cuModuleLoad,&load,&outer,CUPTI_API_EXIT);
 assert(link_correlation()==0 && outer==100 && inner==101);
 CUfunction function=(CUfunction)(uintptr_t)99;
 cuModuleGetFunction_params bind={.hfunc=&function,.hmod=module,.name="original-entry"};
 api(9,CUPTI_DRIVER_TRACE_CBID_cuModuleGetFunction,&bind,&outer,CUPTI_API_ENTER);
 api(9,CUPTI_DRIVER_TRACE_CBID_cuModuleGetFunction,&bind,&outer,CUPTI_API_EXIT);
 assert(find_kernel(function,"original-entry")==&first);
 /* Multiple module loads never become a fabricated unique module ID. */
 api(10,CUPTI_DRIVER_TRACE_CBID_cuModuleLoad,&load,&outer,CUPTI_API_ENTER);
 load_events+=2;last_loaded_module=44;
 api(10,CUPTI_DRIVER_TRACE_CBID_cuModuleLoad,&load,&outer,CUPTI_API_EXIT);
 assert(find_kernel(function,"original-entry")==NULL);
 api(11,CUPTI_DRIVER_TRACE_CBID_cuModuleLoad,&load,&outer,CUPTI_API_ENTER);
 load_events++;last_loaded_module=43;
 api(11,CUPTI_DRIVER_TRACE_CBID_cuModuleLoad,&load,&outer,CUPTI_API_EXIT);
 api(12,CUPTI_DRIVER_TRACE_CBID_cuModuleGetFunction,&bind,&outer,CUPTI_API_ENTER);
 api(12,CUPTI_DRIVER_TRACE_CBID_cuModuleGetFunction,&bind,&outer,CUPTI_API_EXIT);
 assert(find_kernel(function,"original-entry")==&second);
 CUpti_ModuleResourceData unloaded={.moduleId=43};
 CUpti_ResourceData unload_resource={.resourceDescriptor=&unloaded};
 callback(NULL,CUPTI_CB_DOMAIN_RESOURCE,CUPTI_CBID_RESOURCE_MODULE_UNLOAD_STARTING,&unload_resource);
 assert(find_kernel(function,"original-entry")==NULL);
 resource.resourceDescriptor=NULL;
 callback(NULL,CUPTI_CB_DOMAIN_RESOURCE,CUPTI_CBID_RESOURCE_GRAPHNODE_CREATED,&resource);
 assert(!link_depth && !link_overflow);
 return 0;
}
