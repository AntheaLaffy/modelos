/* SPDX-License-Identifier: MIT */
/* Original SDK CPU metadata fixtures. No CUDA API/context or GPU program. */
#define cuptiGetGraphNodeId test_node_id
#define cuptiGetTimestamp test_timestamp
#include "../serve/kernels/capture.c"
#include <assert.h>
CUptiResult CUPTIAPI test_node_id(CUgraphNode node,uint64_t *id) {
 assert((uintptr_t)node==3);*id=1003;return CUPTI_SUCCESS;
}
CUptiResult CUPTIAPI test_timestamp(uint64_t *value) {
 static uint64_t clock=1;*value=clock++;return CUPTI_SUCCESS;
}
static void api(unsigned domain,unsigned id,unsigned correlation,const void *params,uint64_t *clock,int site,int result) {
 CUpti_CallbackData d={.callbackSite=site,.correlationId=correlation,.correlationData=clock,
  .functionParams=params,.functionReturnValue=&result,.contextUid=42,.context=(CUcontext)(uintptr_t)9,.functionName="original-sdk-fixture"};
 callback(NULL,domain,id,&d);
}
#define PAIR(domain,id,corr,params) do {uint64_t clock=0;api(domain,id,corr,params,&clock,CUPTI_API_ENTER,0);api(domain,id,corr,params,&clock,CUPTI_API_EXIT,0);} while(0)
int main(void) {
 logfile=stdout;timeline=1;
 uint64_t outer=0,inner=0;
 cudaMemcpyAsync_v3020_params r={.dst=(void*)0x200,.src=(void*)0x100,.count=8192,.kind=cudaMemcpyDeviceToDevice,.stream=(cudaStream_t)(uintptr_t)5};
 cuMemcpyDtoDAsync_v2_params p={.dstDevice=0x200,.srcDevice=0x100,.ByteCount=8192,.hStream=(CUstream)(uintptr_t)5};
 api(CUPTI_CB_DOMAIN_RUNTIME_API,CUPTI_RUNTIME_TRACE_CBID_cudaMemcpyAsync_v3020,100,&r,&outer,CUPTI_API_ENTER,0);
 assert(link_domain()==CUPTI_CB_DOMAIN_RUNTIME_API);
 api(CUPTI_CB_DOMAIN_DRIVER_API,CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoDAsync_v2,101,&p,&inner,CUPTI_API_ENTER,0);
 CUpti_GraphData graph={.node=(CUgraphNode)(uintptr_t)3,.nodeType=CU_GRAPH_NODE_TYPE_MEMCPY};
 CUpti_ResourceData resource={.resourceDescriptor=&graph};
 callback(NULL,CUPTI_CB_DOMAIN_RESOURCE,CUPTI_CBID_RESOURCE_GRAPHNODE_CREATED,&resource);
 api(CUPTI_CB_DOMAIN_DRIVER_API,CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoDAsync_v2,101,&p,&inner,CUPTI_API_EXIT,0);
 assert(link_domain()==CUPTI_CB_DOMAIN_RUNTIME_API && link_correlation()==100);
 api(CUPTI_CB_DOMAIN_RUNTIME_API,CUPTI_RUNTIME_TRACE_CBID_cudaMemcpyAsync_v3020,100,&r,&outer,CUPTI_API_EXIT,0);
 assert(!link_depth&&!link_overflow);
 /* Runtime callback18 must not be interpreted as Driver cuModuleLoad18. */
 PAIR(CUPTI_CB_DOMAIN_RUNTIME_API,CUPTI_DRIVER_TRACE_CBID_cuModuleLoad,102,NULL);
 cudaGraphAddMemcpyNode1D_v11010_params add={.pGraphNode=(cudaGraphNode_t*)(uintptr_t)-1,.graph=(cudaGraph_t)(uintptr_t)7,.dst=(void*)0x400,.src=(void*)0x300,.count=4096,.kind=cudaMemcpyDeviceToDevice};
 PAIR(CUPTI_CB_DOMAIN_RUNTIME_API,CUPTI_RUNTIME_TRACE_CBID_cudaGraphAddMemcpyNode1D_v11010,103,&add);
 CUDA_MEMCPY3D copy={.srcMemoryType=CU_MEMORYTYPE_DEVICE,.dstMemoryType=CU_MEMORYTYPE_HOST,
  .srcHost=(void*)(uintptr_t)-1,.srcDevice=0x500,.srcArray=(CUarray)(uintptr_t)-1,.srcPitch=256,.srcHeight=8,
  .dstDevice=(CUdeviceptr)-1,.dstArray=(CUarray)(uintptr_t)-1,.dstHost=(void*)0x600,.dstPitch=512,.dstHeight=9,
  .srcXInBytes=16,.srcY=2,.srcZ=3,.dstXInBytes=32,.dstY=4,.dstZ=5,.WidthInBytes=128,.Height=3,.Depth=2};
 cuGraphAddMemcpyNode_params a={.phGraphNode=(CUgraphNode*)(uintptr_t)-1,.hGraph=(CUgraph)(uintptr_t)8,.copyParams=&copy,.ctx=(CUcontext)(uintptr_t)9};
 PAIR(CUPTI_CB_DOMAIN_DRIVER_API,CUPTI_DRIVER_TRACE_CBID_cuGraphAddMemcpyNode,104,&a);
 cuGraphExecMemcpyNodeSetParams_params mutate={.hGraphExec=(CUgraphExec)(uintptr_t)10,.hNode=(CUgraphNode)(uintptr_t)3,.copyParams=&copy};
 PAIR(CUPTI_CB_DOMAIN_DRIVER_API,CUPTI_DRIVER_TRACE_CBID_cuGraphExecMemcpyNodeSetParams,105,&mutate);
 struct cudaMemcpy3DParms array={.srcArray=(cudaArray_t)(uintptr_t)11,.srcPtr={.ptr=(void*)(uintptr_t)-1,.pitch=(size_t)-1,.ysize=(size_t)-1},
  .dstPtr={.ptr=(void*)0x800,.pitch=128,.ysize=12},.srcPos={.x=7,.y=2,.z=3},.extent={.width=5,.height=3,.depth=2},.kind=cudaMemcpyDeviceToDevice};
 cudaGraphAddMemcpyNode_v10000_params ra={.pGraphNode=(cudaGraphNode_t*)(uintptr_t)-1,.graph=(cudaGraph_t)(uintptr_t)12,.pCopyParams=&array};
 PAIR(CUPTI_CB_DOMAIN_RUNTIME_API,CUPTI_RUNTIME_TRACE_CBID_cudaGraphAddMemcpyNode_v10000,106,&ra);
 cudaEventRecordWithFlags_v11010_params er={.event=(cudaEvent_t)(uintptr_t)13,.stream=(cudaStream_t)(uintptr_t)5,.flags=1};
 PAIR(CUPTI_CB_DOMAIN_RUNTIME_API,CUPTI_RUNTIME_TRACE_CBID_cudaEventRecordWithFlags_v11010,107,&er);
 cuStreamWaitEvent_params wait={.hStream=(CUstream)(uintptr_t)6,.hEvent=(CUevent)(uintptr_t)13,.Flags=2};
 PAIR(CUPTI_CB_DOMAIN_DRIVER_API,CUPTI_DRIVER_TRACE_CBID_cuStreamWaitEvent,108,&wait);
 PAIR(CUPTI_CB_DOMAIN_RUNTIME_API,CUPTI_RUNTIME_TRACE_CBID_cudaDeviceSynchronize_v3020,109,NULL);
 /* Failed calls retain their arguments and failed exit status separately. */
 api(CUPTI_CB_DOMAIN_RUNTIME_API,CUPTI_RUNTIME_TRACE_CBID_cudaMemcpyAsync_ptsz_v7000,110,&r,&outer,CUPTI_API_ENTER,0);
 api(CUPTI_CB_DOMAIN_RUNTIME_API,CUPTI_RUNTIME_TRACE_CBID_cudaMemcpyAsync_ptsz_v7000,110,&r,&outer,CUPTI_API_EXIT,201);
 cuMemsetD32Async_params fill={.dstDevice=0x900,.ui=0x12345678,.N=123,.hStream=(CUstream)(uintptr_t)6};
 PAIR(CUPTI_CB_DOMAIN_DRIVER_API,CUPTI_DRIVER_TRACE_CBID_cuMemsetD32Async,111,&fill);
 cudaMemsetAsync_v3020_params rf={.devPtr=(void*)0xa00,.value=-1,.count=456,.stream=(cudaStream_t)(uintptr_t)5};
 PAIR(CUPTI_CB_DOMAIN_RUNTIME_API,CUPTI_RUNTIME_TRACE_CBID_cudaMemsetAsync_v3020,112,&rf);
 cudaMemcpy2DAsync_v3020_params r2={.dst=(void*)0xb00,.dpitch=64,.src=(void*)0xc00,.spitch=128,.width=32,.height=3,.kind=cudaMemcpyDeviceToDevice,.stream=(cudaStream_t)(uintptr_t)5};
 PAIR(CUPTI_CB_DOMAIN_RUNTIME_API,CUPTI_RUNTIME_TRACE_CBID_cudaMemcpy2DAsync_v3020,113,&r2);
 CUpti_ActivityMemset4 memset_activity={.kind=CUPTI_ACTIVITY_KIND_MEMSET,.bytes=492,.value=0x12345678,.start=7,.end=8,.streamId=6,.correlationId=111,.graphId=11,.graphNodeId=17};
 activity_record((const void*)&memset_activity);
 CUpti_ActivityAPI activity={.kind=CUPTI_ACTIVITY_KIND_RUNTIME,.cbid=CUPTI_RUNTIME_TRACE_CBID_cudaMemcpyAsync_v3020,.processId=1,.threadId=2,.start=3,.end=4,.correlationId=100};
 activity_record((const void*)&activity);
 assert(!link_depth&&!link_overflow);
 return 0;
}
