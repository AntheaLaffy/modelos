// SPDX-License-Identifier: MIT
/* CPU-only API operand observation. Never dereferences tensor/host payloads,
 * calls a CUDA API, changes an operation, or emits device instructions. */
static void move_prefix(const CUpti_CallbackData *d,unsigned id,unsigned domain,const char *event) {
 fprintf(logfile,"{\"event\":\"%s\",\"pid\":%d,\"domain\":%u,\"callback\":%u,\"correlation\":%u,\"context_uid\":%u,\"context\":\"%p\",\"api\":",
  event,getpid(),domain,id,d->correlationId,d->contextUid,(void*)d->context);
 quoted(d->functionName?d->functionName:"");
}
static void move_linear(const CUpti_CallbackData *d,unsigned id,unsigned domain,
 uint64_t src,uint64_t dst,size_t bytes,const char *kind,void *stream,void *graph,void *node,void *exec) {
 move_prefix(d,id,domain,"memory_op");
 fprintf(logfile,",\"layout\":\"linear\",\"source_address\":%llu,\"destination_address\":%llu,\"bytes\":%zu,\"direction\":\"%s\",\"stream\":\"%p\",\"graph_handle\":\"%p\",\"node_handle\":\"%p\",\"executable\":\"%p\"}\n",
  (unsigned long long)src,(unsigned long long)dst,bytes,kind,stream,graph,node,exec);
}
static void move_runtime_linear(const CUpti_CallbackData *d,unsigned id,const void *src,void *dst,
 size_t bytes,enum cudaMemcpyKind kind,void *stream,void *graph,void *node,void *exec) {
 const char *direction=kind==cudaMemcpyHostToDevice?"host_to_device":kind==cudaMemcpyDeviceToHost?"device_to_host":kind==cudaMemcpyDeviceToDevice?"device_to_device":kind==cudaMemcpyHostToHost?"host_to_host":"unified";
 move_linear(d,id,CUPTI_CB_DOMAIN_RUNTIME_API,(uintptr_t)src,(uintptr_t)dst,bytes,direction,stream,graph,node,exec);
}
static void move_3d(const CUpti_CallbackData *d,unsigned id,unsigned domain,const CUDA_MEMCPY3D *p,
 void *stream,void *graph,void *node,void *exec,const char *width_units) {
 move_prefix(d,id,domain,"memory_op");
 fprintf(logfile,",\"layout\":\"3d\",\"stream\":\"%p\",\"graph_handle\":\"%p\",\"node_handle\":\"%p\",\"executable\":\"%p\",\"copy_parameters_present\":%s",stream,graph,node,exec,p?"true":"false");
 if(p)fprintf(logfile,",\"width\":%zu,\"width_units\":\"%s\",\"height\":%zu,\"depth\":%zu,\"source\":{\"cuda_memory_type\":%u,\"host\":%llu,\"device\":%llu,\"array\":\"%p\",\"x\":%zu,\"y\":%zu,\"z\":%zu,\"lod\":%zu,\"pitch\":%zu,\"height\":%zu},\"destination\":{\"cuda_memory_type\":%u,\"host\":%llu,\"device\":%llu,\"array\":\"%p\",\"x\":%zu,\"y\":%zu,\"z\":%zu,\"lod\":%zu,\"pitch\":%zu,\"height\":%zu}",
  p->WidthInBytes,width_units,p->Height,p->Depth,p->srcMemoryType,(unsigned long long)(p->srcMemoryType==CU_MEMORYTYPE_HOST?(uintptr_t)p->srcHost:0),(unsigned long long)(p->srcMemoryType==CU_MEMORYTYPE_DEVICE||p->srcMemoryType==CU_MEMORYTYPE_UNIFIED?p->srcDevice:0),(void*)(p->srcMemoryType==CU_MEMORYTYPE_ARRAY?p->srcArray:NULL),p->srcXInBytes,p->srcY,p->srcZ,p->srcLOD,p->srcMemoryType==CU_MEMORYTYPE_ARRAY?0:p->srcPitch,p->srcMemoryType==CU_MEMORYTYPE_ARRAY?0:p->srcHeight,
  p->dstMemoryType,(unsigned long long)(p->dstMemoryType==CU_MEMORYTYPE_HOST?(uintptr_t)p->dstHost:0),(unsigned long long)(p->dstMemoryType==CU_MEMORYTYPE_DEVICE||p->dstMemoryType==CU_MEMORYTYPE_UNIFIED?p->dstDevice:0),(void*)(p->dstMemoryType==CU_MEMORYTYPE_ARRAY?p->dstArray:NULL),p->dstXInBytes,p->dstY,p->dstZ,p->dstLOD,p->dstMemoryType==CU_MEMORYTYPE_ARRAY?0:p->dstPitch,p->dstMemoryType==CU_MEMORYTYPE_ARRAY?0:p->dstHeight);
 fprintf(logfile,"}\n");
}
static void move_runtime_3d(const CUpti_CallbackData *d,unsigned id,const struct cudaMemcpy3DParms *p,
 void *stream,void *graph,void *node,void *exec) {
 if(!p){move_3d(d,id,CUPTI_CB_DOMAIN_RUNTIME_API,NULL,stream,graph,node,exec,"cuda_extent");return;}
 CUDA_MEMCPY3D q={0};
 int sh=p->kind==cudaMemcpyHostToDevice||p->kind==cudaMemcpyHostToHost;
 int dh=p->kind==cudaMemcpyDeviceToHost||p->kind==cudaMemcpyHostToHost;
 q.srcMemoryType=p->srcArray?CU_MEMORYTYPE_ARRAY:sh?CU_MEMORYTYPE_HOST:p->kind==cudaMemcpyDefault?CU_MEMORYTYPE_UNIFIED:CU_MEMORYTYPE_DEVICE;
 q.dstMemoryType=p->dstArray?CU_MEMORYTYPE_ARRAY:dh?CU_MEMORYTYPE_HOST:p->kind==cudaMemcpyDefault?CU_MEMORYTYPE_UNIFIED:CU_MEMORYTYPE_DEVICE;
 q.srcHost=sh&&!p->srcArray?p->srcPtr.ptr:NULL;q.srcDevice=sh||p->srcArray?0:(uintptr_t)p->srcPtr.ptr;q.srcArray=(CUarray)p->srcArray;
 q.dstHost=dh&&!p->dstArray?p->dstPtr.ptr:NULL;q.dstDevice=dh||p->dstArray?0:(uintptr_t)p->dstPtr.ptr;q.dstArray=(CUarray)p->dstArray;
 q.srcXInBytes=p->srcPos.x;q.srcY=p->srcPos.y;q.srcZ=p->srcPos.z;q.srcPitch=p->srcArray?0:p->srcPtr.pitch;q.srcHeight=p->srcArray?0:p->srcPtr.ysize;
 q.dstXInBytes=p->dstPos.x;q.dstY=p->dstPos.y;q.dstZ=p->dstPos.z;q.dstPitch=p->dstArray?0:p->dstPtr.pitch;q.dstHeight=p->dstArray?0:p->dstPtr.ysize;
 q.WidthInBytes=p->extent.width;q.Height=p->extent.height;q.Depth=p->extent.depth;
 /* Runtime extent/position x is in elements for arrays. Retain its units;
  * never claim it is driver WidthInBytes without array element metadata. */
 move_3d(d,id,CUPTI_CB_DOMAIN_RUNTIME_API,&q,stream,graph,node,exec,"cuda_extent");
}
static void move_sync(const CUpti_CallbackData *d,unsigned id,unsigned domain,void *event,void *stream,unsigned flags) {
 move_prefix(d,id,domain,"dependency_op");
 fprintf(logfile,",\"event_handle\":\"%p\",\"stream\":\"%p\",\"flags\":%u}\n",event,stream,flags);
}


static void move_fill(const CUpti_CallbackData *d,unsigned id,unsigned domain,uint64_t dst,
 unsigned value,unsigned element_bytes,size_t width,size_t height,size_t pitch,void *stream,void *graph,void *node,void *exec) {
 move_prefix(d,id,domain,"memory_op");
 fprintf(logfile,",\"layout\":\"fill\",\"destination_address\":%llu,\"value\":%u,\"element_bytes\":%u,\"width_elements\":%zu,\"height\":%zu,\"pitch\":%zu,\"stream\":\"%p\",\"graph_handle\":\"%p\",\"node_handle\":\"%p\",\"executable\":\"%p\"}\n",
  (unsigned long long)dst,value,element_bytes,width,height,pitch,stream,graph,node,exec);
}
static void move_2d(const CUpti_CallbackData *d,unsigned id,const CUDA_MEMCPY2D *p,void *stream) {
 if(!p){move_3d(d,id,CUPTI_CB_DOMAIN_DRIVER_API,NULL,stream,NULL,NULL,NULL,"bytes");return;}
 CUDA_MEMCPY3D q={.srcMemoryType=p->srcMemoryType,.srcXInBytes=p->srcXInBytes,.srcY=p->srcY,
 .dstMemoryType=p->dstMemoryType,.dstXInBytes=p->dstXInBytes,.dstY=p->dstY,.WidthInBytes=p->WidthInBytes,.Height=p->Height,.Depth=1};
 if(p->srcMemoryType==CU_MEMORYTYPE_HOST)q.srcHost=p->srcHost;
 else if(p->srcMemoryType==CU_MEMORYTYPE_ARRAY)q.srcArray=p->srcArray;else q.srcDevice=p->srcDevice;
 if(p->dstMemoryType==CU_MEMORYTYPE_HOST)q.dstHost=p->dstHost;
 else if(p->dstMemoryType==CU_MEMORYTYPE_ARRAY)q.dstArray=p->dstArray;else q.dstDevice=p->dstDevice;
 if(p->srcMemoryType!=CU_MEMORYTYPE_ARRAY)q.srcPitch=p->srcPitch;
 if(p->dstMemoryType!=CU_MEMORYTYPE_ARRAY)q.dstPitch=p->dstPitch;
 move_3d(d,id,CUPTI_CB_DOMAIN_DRIVER_API,&q,stream,NULL,NULL,NULL,"bytes");
}

static const CUpti_CallbackId move_driver_apis[]={CUPTI_DRIVER_TRACE_CBID_cuMemcpyHtoD_v2,CUPTI_DRIVER_TRACE_CBID_cuMemcpyHtoD_v2_ptds,CUPTI_DRIVER_TRACE_CBID_cuMemcpyHtoDAsync_v2,CUPTI_DRIVER_TRACE_CBID_cuMemcpyHtoDAsync_v2_ptsz,CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoH_v2,CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoH_v2_ptds,CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoHAsync_v2,CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoHAsync_v2_ptsz,CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoD_v2,CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoD_v2_ptds,CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoDAsync_v2,CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoDAsync_v2_ptsz,CUPTI_DRIVER_TRACE_CBID_cuMemcpy,CUPTI_DRIVER_TRACE_CBID_cuMemcpy_ptds,CUPTI_DRIVER_TRACE_CBID_cuMemcpyAsync,CUPTI_DRIVER_TRACE_CBID_cuMemcpyAsync_ptsz,CUPTI_DRIVER_TRACE_CBID_cuGraphAddMemcpyNode,CUPTI_DRIVER_TRACE_CBID_cuGraphMemcpyNodeSetParams,CUPTI_DRIVER_TRACE_CBID_cuGraphExecMemcpyNodeSetParams,CUPTI_DRIVER_TRACE_CBID_cuEventRecord,CUPTI_DRIVER_TRACE_CBID_cuEventRecord_ptsz,CUPTI_DRIVER_TRACE_CBID_cuEventRecordWithFlags,CUPTI_DRIVER_TRACE_CBID_cuEventRecordWithFlags_ptsz,CUPTI_DRIVER_TRACE_CBID_cuStreamWaitEvent,CUPTI_DRIVER_TRACE_CBID_cuStreamWaitEvent_ptsz,CUPTI_DRIVER_TRACE_CBID_cuStreamSynchronize,CUPTI_DRIVER_TRACE_CBID_cuStreamSynchronize_ptsz,CUPTI_DRIVER_TRACE_CBID_cuEventSynchronize,CUPTI_DRIVER_TRACE_CBID_cuCtxSynchronize,CUPTI_DRIVER_TRACE_CBID_cuMemcpy3D_v2,CUPTI_DRIVER_TRACE_CBID_cuMemcpy3D_v2_ptds,CUPTI_DRIVER_TRACE_CBID_cuMemcpy2D_v2,CUPTI_DRIVER_TRACE_CBID_cuMemcpy2D_v2_ptds,CUPTI_DRIVER_TRACE_CBID_cuMemcpy3DAsync_v2,CUPTI_DRIVER_TRACE_CBID_cuMemcpy3DAsync_v2_ptsz,CUPTI_DRIVER_TRACE_CBID_cuMemcpy2DAsync_v2,CUPTI_DRIVER_TRACE_CBID_cuMemcpy2DAsync_v2_ptsz,CUPTI_DRIVER_TRACE_CBID_cuMemsetD8_v2,CUPTI_DRIVER_TRACE_CBID_cuMemsetD8_v2_ptds,CUPTI_DRIVER_TRACE_CBID_cuMemsetD8Async,CUPTI_DRIVER_TRACE_CBID_cuMemsetD8Async_ptsz,CUPTI_DRIVER_TRACE_CBID_cuMemsetD16_v2,CUPTI_DRIVER_TRACE_CBID_cuMemsetD16_v2_ptds,CUPTI_DRIVER_TRACE_CBID_cuMemsetD16Async,CUPTI_DRIVER_TRACE_CBID_cuMemsetD16Async_ptsz,CUPTI_DRIVER_TRACE_CBID_cuMemsetD32_v2,CUPTI_DRIVER_TRACE_CBID_cuMemsetD32_v2_ptds,CUPTI_DRIVER_TRACE_CBID_cuMemsetD32Async,CUPTI_DRIVER_TRACE_CBID_cuMemsetD32Async_ptsz};
static const CUpti_CallbackId move_runtime_apis[]={CUPTI_RUNTIME_TRACE_CBID_cudaMemcpy_v3020,CUPTI_RUNTIME_TRACE_CBID_cudaMemcpy_ptds_v7000,CUPTI_RUNTIME_TRACE_CBID_cudaMemcpyAsync_v3020,CUPTI_RUNTIME_TRACE_CBID_cudaMemcpyAsync_ptsz_v7000,CUPTI_RUNTIME_TRACE_CBID_cudaGraphAddMemcpyNode1D_v11010,CUPTI_RUNTIME_TRACE_CBID_cudaGraphMemcpyNodeSetParams1D_v11010,CUPTI_RUNTIME_TRACE_CBID_cudaGraphExecMemcpyNodeSetParams1D_v11010,CUPTI_RUNTIME_TRACE_CBID_cudaGraphAddMemcpyNode_v10000,CUPTI_RUNTIME_TRACE_CBID_cudaGraphMemcpyNodeSetParams_v10000,CUPTI_RUNTIME_TRACE_CBID_cudaGraphExecMemcpyNodeSetParams_v10020,CUPTI_RUNTIME_TRACE_CBID_cudaEventRecord_v3020,CUPTI_RUNTIME_TRACE_CBID_cudaEventRecord_ptsz_v7000,CUPTI_RUNTIME_TRACE_CBID_cudaEventRecordWithFlags_v11010,CUPTI_RUNTIME_TRACE_CBID_cudaEventRecordWithFlags_ptsz_v11010,CUPTI_RUNTIME_TRACE_CBID_cudaStreamWaitEvent_v3020,CUPTI_RUNTIME_TRACE_CBID_cudaStreamWaitEvent_ptsz_v7000,CUPTI_RUNTIME_TRACE_CBID_cudaStreamSynchronize_v3020,CUPTI_RUNTIME_TRACE_CBID_cudaStreamSynchronize_ptsz_v7000,CUPTI_RUNTIME_TRACE_CBID_cudaEventSynchronize_v3020,CUPTI_RUNTIME_TRACE_CBID_cudaDeviceSynchronize_v3020,CUPTI_RUNTIME_TRACE_CBID_cudaMemcpy3D_v3020,CUPTI_RUNTIME_TRACE_CBID_cudaMemcpy3D_ptds_v7000,CUPTI_RUNTIME_TRACE_CBID_cudaMemcpy2D_v3020,CUPTI_RUNTIME_TRACE_CBID_cudaMemcpy2D_ptds_v7000,CUPTI_RUNTIME_TRACE_CBID_cudaMemcpy3DAsync_v3020,CUPTI_RUNTIME_TRACE_CBID_cudaMemcpy3DAsync_ptsz_v7000,CUPTI_RUNTIME_TRACE_CBID_cudaMemcpy2DAsync_v3020,CUPTI_RUNTIME_TRACE_CBID_cudaMemcpy2DAsync_ptsz_v7000,CUPTI_RUNTIME_TRACE_CBID_cudaMemset_v3020,CUPTI_RUNTIME_TRACE_CBID_cudaMemset_ptds_v7000,CUPTI_RUNTIME_TRACE_CBID_cudaMemsetAsync_v3020,CUPTI_RUNTIME_TRACE_CBID_cudaMemsetAsync_ptsz_v7000};
static int record_driver_move(const CUpti_CallbackData *d,unsigned id) {unsigned domain=CUPTI_CB_DOMAIN_DRIVER_API;switch(id){
case CUPTI_DRIVER_TRACE_CBID_cuMemcpy3D_v2:
case CUPTI_DRIVER_TRACE_CBID_cuMemcpy3D_v2_ptds:
{const cuMemcpy3D_v2_params *p=d->functionParams;move_3d(d,id,domain,p->pCopy,NULL,NULL,NULL,NULL,"bytes");return 1;}
case CUPTI_DRIVER_TRACE_CBID_cuMemcpy2D_v2:
case CUPTI_DRIVER_TRACE_CBID_cuMemcpy2D_v2_ptds:
{const cuMemcpy2D_v2_params *p=d->functionParams;move_2d(d,id,p->pCopy,NULL);return 1;}
case CUPTI_DRIVER_TRACE_CBID_cuMemcpy3DAsync_v2:
case CUPTI_DRIVER_TRACE_CBID_cuMemcpy3DAsync_v2_ptsz:
{const cuMemcpy3DAsync_v2_params *p=d->functionParams;move_3d(d,id,domain,p->pCopy,(void*)p->hStream,NULL,NULL,NULL,"bytes");return 1;}
case CUPTI_DRIVER_TRACE_CBID_cuMemcpy2DAsync_v2:
case CUPTI_DRIVER_TRACE_CBID_cuMemcpy2DAsync_v2_ptsz:
{const cuMemcpy2DAsync_v2_params *p=d->functionParams;move_2d(d,id,p->pCopy,(void*)p->hStream);return 1;}
case CUPTI_DRIVER_TRACE_CBID_cuMemsetD8_v2:
case CUPTI_DRIVER_TRACE_CBID_cuMemsetD8_v2_ptds:
{const cuMemsetD8_v2_params *p=d->functionParams;move_fill(d,id,domain,p->dstDevice,p->uc,1,p->N,1,0,NULL,NULL,NULL,NULL);return 1;}
case CUPTI_DRIVER_TRACE_CBID_cuMemsetD8Async:
case CUPTI_DRIVER_TRACE_CBID_cuMemsetD8Async_ptsz:
{const cuMemsetD8Async_params *p=d->functionParams;move_fill(d,id,domain,p->dstDevice,p->uc,1,p->N,1,0,(void*)p->hStream,NULL,NULL,NULL);return 1;}
case CUPTI_DRIVER_TRACE_CBID_cuMemsetD16_v2:
case CUPTI_DRIVER_TRACE_CBID_cuMemsetD16_v2_ptds:
{const cuMemsetD16_v2_params *p=d->functionParams;move_fill(d,id,domain,p->dstDevice,p->us,2,p->N,1,0,NULL,NULL,NULL,NULL);return 1;}
case CUPTI_DRIVER_TRACE_CBID_cuMemsetD16Async:
case CUPTI_DRIVER_TRACE_CBID_cuMemsetD16Async_ptsz:
{const cuMemsetD16Async_params *p=d->functionParams;move_fill(d,id,domain,p->dstDevice,p->us,2,p->N,1,0,(void*)p->hStream,NULL,NULL,NULL);return 1;}
case CUPTI_DRIVER_TRACE_CBID_cuMemsetD32_v2:
case CUPTI_DRIVER_TRACE_CBID_cuMemsetD32_v2_ptds:
{const cuMemsetD32_v2_params *p=d->functionParams;move_fill(d,id,domain,p->dstDevice,p->ui,4,p->N,1,0,NULL,NULL,NULL,NULL);return 1;}
case CUPTI_DRIVER_TRACE_CBID_cuMemsetD32Async:
case CUPTI_DRIVER_TRACE_CBID_cuMemsetD32Async_ptsz:
{const cuMemsetD32Async_params *p=d->functionParams;move_fill(d,id,domain,p->dstDevice,p->ui,4,p->N,1,0,(void*)p->hStream,NULL,NULL,NULL);return 1;}
case CUPTI_DRIVER_TRACE_CBID_cuMemcpyHtoD_v2:
case CUPTI_DRIVER_TRACE_CBID_cuMemcpyHtoD_v2_ptds:
 {const cuMemcpyHtoD_v2_params *p=d->functionParams;move_linear(d,id,domain,(uintptr_t)p->srcHost,p->dstDevice,p->ByteCount,"host_to_device",NULL,NULL,NULL,NULL);return 1;}
case CUPTI_DRIVER_TRACE_CBID_cuMemcpyHtoDAsync_v2:
case CUPTI_DRIVER_TRACE_CBID_cuMemcpyHtoDAsync_v2_ptsz:
 {const cuMemcpyHtoDAsync_v2_params *p=d->functionParams;move_linear(d,id,domain,(uintptr_t)p->srcHost,p->dstDevice,p->ByteCount,"host_to_device",(void*)p->hStream,NULL,NULL,NULL);return 1;}
case CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoH_v2:
case CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoH_v2_ptds:
 {const cuMemcpyDtoH_v2_params *p=d->functionParams;move_linear(d,id,domain,p->srcDevice,(uintptr_t)p->dstHost,p->ByteCount,"device_to_host",NULL,NULL,NULL,NULL);return 1;}
case CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoHAsync_v2:
case CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoHAsync_v2_ptsz:
 {const cuMemcpyDtoHAsync_v2_params *p=d->functionParams;move_linear(d,id,domain,p->srcDevice,(uintptr_t)p->dstHost,p->ByteCount,"device_to_host",(void*)p->hStream,NULL,NULL,NULL);return 1;}
case CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoD_v2:
case CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoD_v2_ptds:
 {const cuMemcpyDtoD_v2_params *p=d->functionParams;move_linear(d,id,domain,p->srcDevice,p->dstDevice,p->ByteCount,"device_to_device",NULL,NULL,NULL,NULL);return 1;}
case CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoDAsync_v2:
case CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoDAsync_v2_ptsz:
 {const cuMemcpyDtoDAsync_v2_params *p=d->functionParams;move_linear(d,id,domain,p->srcDevice,p->dstDevice,p->ByteCount,"device_to_device",(void*)p->hStream,NULL,NULL,NULL);return 1;}
case CUPTI_DRIVER_TRACE_CBID_cuMemcpy:
case CUPTI_DRIVER_TRACE_CBID_cuMemcpy_ptds:
 {const cuMemcpy_params *p=d->functionParams;move_linear(d,id,domain,p->src,p->dst,p->ByteCount,"unified",NULL,NULL,NULL,NULL);return 1;}
case CUPTI_DRIVER_TRACE_CBID_cuMemcpyAsync:
case CUPTI_DRIVER_TRACE_CBID_cuMemcpyAsync_ptsz:
 {const cuMemcpyAsync_params *p=d->functionParams;move_linear(d,id,domain,p->src,p->dst,p->ByteCount,"unified",(void*)p->hStream,NULL,NULL,NULL);return 1;}
case CUPTI_DRIVER_TRACE_CBID_cuGraphAddMemcpyNode:
 {const cuGraphAddMemcpyNode_params *p=d->functionParams;move_3d(d,id,domain,p->copyParams,NULL,p->hGraph,NULL,NULL,"bytes");return 1;}
case CUPTI_DRIVER_TRACE_CBID_cuGraphMemcpyNodeSetParams:
 {const cuGraphMemcpyNodeSetParams_params *p=d->functionParams;move_3d(d,id,domain,p->nodeParams,NULL,NULL,p->hNode,NULL,"bytes");return 1;}
case CUPTI_DRIVER_TRACE_CBID_cuGraphExecMemcpyNodeSetParams:
 {const cuGraphExecMemcpyNodeSetParams_params *p=d->functionParams;move_3d(d,id,domain,p->copyParams,NULL,NULL,p->hNode,p->hGraphExec,"bytes");return 1;}
case CUPTI_DRIVER_TRACE_CBID_cuEventRecord:
case CUPTI_DRIVER_TRACE_CBID_cuEventRecord_ptsz:
 {const cuEventRecord_params *p=d->functionParams;move_sync(d,id,domain,(void*)p->hEvent,(void*)p->hStream,0);return 1;}
case CUPTI_DRIVER_TRACE_CBID_cuEventRecordWithFlags:
case CUPTI_DRIVER_TRACE_CBID_cuEventRecordWithFlags_ptsz:
 {const cuEventRecordWithFlags_params *p=d->functionParams;move_sync(d,id,domain,(void*)p->hEvent,(void*)p->hStream,p->flags);return 1;}
case CUPTI_DRIVER_TRACE_CBID_cuStreamWaitEvent:
case CUPTI_DRIVER_TRACE_CBID_cuStreamWaitEvent_ptsz:
 {const cuStreamWaitEvent_params *p=d->functionParams;move_sync(d,id,domain,(void*)p->hEvent,(void*)p->hStream,p->Flags);return 1;}
case CUPTI_DRIVER_TRACE_CBID_cuStreamSynchronize:
case CUPTI_DRIVER_TRACE_CBID_cuStreamSynchronize_ptsz:
 {const cuStreamSynchronize_params *p=d->functionParams;move_sync(d,id,domain,(void*)NULL,(void*)p->hStream,0);return 1;}
case CUPTI_DRIVER_TRACE_CBID_cuEventSynchronize:
 {const cuEventSynchronize_params *p=d->functionParams;move_sync(d,id,domain,(void*)p->hEvent,NULL,0);return 1;}
case CUPTI_DRIVER_TRACE_CBID_cuCtxSynchronize: move_sync(d,id,domain,NULL,NULL,0);return 1;
default:return 0;}}
static int record_runtime_move(const CUpti_CallbackData *d,unsigned id) {unsigned domain=CUPTI_CB_DOMAIN_RUNTIME_API;switch(id){
case CUPTI_RUNTIME_TRACE_CBID_cudaMemcpy3D_v3020:
case CUPTI_RUNTIME_TRACE_CBID_cudaMemcpy3D_ptds_v7000:
{const cudaMemcpy3D_v3020_params *p=d->functionParams;move_runtime_3d(d,id,p->p,NULL,NULL,NULL,NULL);return 1;}
case CUPTI_RUNTIME_TRACE_CBID_cudaMemcpy2D_v3020:
case CUPTI_RUNTIME_TRACE_CBID_cudaMemcpy2D_ptds_v7000:
{const cudaMemcpy2D_v3020_params *p=d->functionParams;struct cudaMemcpy3DParms q={.srcPtr={.ptr=(void*)p->src,.pitch=p->spitch},.dstPtr={.ptr=p->dst,.pitch=p->dpitch},.extent={.width=p->width,.height=p->height,.depth=1},.kind=p->kind};move_runtime_3d(d,id,&q,NULL,NULL,NULL,NULL);return 1;}
case CUPTI_RUNTIME_TRACE_CBID_cudaMemcpy3DAsync_v3020:
case CUPTI_RUNTIME_TRACE_CBID_cudaMemcpy3DAsync_ptsz_v7000:
{const cudaMemcpy3DAsync_v3020_params *p=d->functionParams;move_runtime_3d(d,id,p->p,(void*)p->stream,NULL,NULL,NULL);return 1;}
case CUPTI_RUNTIME_TRACE_CBID_cudaMemcpy2DAsync_v3020:
case CUPTI_RUNTIME_TRACE_CBID_cudaMemcpy2DAsync_ptsz_v7000:
{const cudaMemcpy2DAsync_v3020_params *p=d->functionParams;struct cudaMemcpy3DParms q={.srcPtr={.ptr=(void*)p->src,.pitch=p->spitch},.dstPtr={.ptr=p->dst,.pitch=p->dpitch},.extent={.width=p->width,.height=p->height,.depth=1},.kind=p->kind};move_runtime_3d(d,id,&q,(void*)p->stream,NULL,NULL,NULL);return 1;}
case CUPTI_RUNTIME_TRACE_CBID_cudaMemset_v3020:
case CUPTI_RUNTIME_TRACE_CBID_cudaMemset_ptds_v7000:
{const cudaMemset_v3020_params *p=d->functionParams;move_fill(d,id,domain,(uintptr_t)p->devPtr,(unsigned char)p->value,1,p->count,1,0,NULL,NULL,NULL,NULL);return 1;}
case CUPTI_RUNTIME_TRACE_CBID_cudaMemsetAsync_v3020:
case CUPTI_RUNTIME_TRACE_CBID_cudaMemsetAsync_ptsz_v7000:
{const cudaMemsetAsync_v3020_params *p=d->functionParams;move_fill(d,id,domain,(uintptr_t)p->devPtr,(unsigned char)p->value,1,p->count,1,0,(void*)p->stream,NULL,NULL,NULL);return 1;}
case CUPTI_RUNTIME_TRACE_CBID_cudaMemcpy_v3020:
case CUPTI_RUNTIME_TRACE_CBID_cudaMemcpy_ptds_v7000:
 {const cudaMemcpy_v3020_params *p=d->functionParams;move_runtime_linear(d,id,p->src,p->dst,p->count,p->kind,NULL,NULL,NULL,NULL);return 1;}
case CUPTI_RUNTIME_TRACE_CBID_cudaMemcpyAsync_v3020:
case CUPTI_RUNTIME_TRACE_CBID_cudaMemcpyAsync_ptsz_v7000:
 {const cudaMemcpyAsync_v3020_params *p=d->functionParams;move_runtime_linear(d,id,p->src,p->dst,p->count,p->kind,(void*)p->stream,NULL,NULL,NULL);return 1;}
case CUPTI_RUNTIME_TRACE_CBID_cudaGraphAddMemcpyNode1D_v11010:
 {const cudaGraphAddMemcpyNode1D_v11010_params *p=d->functionParams;move_runtime_linear(d,id,p->src,p->dst,p->count,p->kind,NULL,p->graph,NULL,NULL);return 1;}
case CUPTI_RUNTIME_TRACE_CBID_cudaGraphMemcpyNodeSetParams1D_v11010:
 {const cudaGraphMemcpyNodeSetParams1D_v11010_params *p=d->functionParams;move_runtime_linear(d,id,p->src,p->dst,p->count,p->kind,NULL,NULL,p->node,NULL);return 1;}
case CUPTI_RUNTIME_TRACE_CBID_cudaGraphExecMemcpyNodeSetParams1D_v11010:
 {const cudaGraphExecMemcpyNodeSetParams1D_v11010_params *p=d->functionParams;move_runtime_linear(d,id,p->src,p->dst,p->count,p->kind,NULL,NULL,p->node,p->hGraphExec);return 1;}
case CUPTI_RUNTIME_TRACE_CBID_cudaGraphAddMemcpyNode_v10000:
 {const cudaGraphAddMemcpyNode_v10000_params *p=d->functionParams;move_runtime_3d(d,id,p->pCopyParams,NULL,p->graph,NULL,NULL);return 1;}
case CUPTI_RUNTIME_TRACE_CBID_cudaGraphMemcpyNodeSetParams_v10000:
 {const cudaGraphMemcpyNodeSetParams_v10000_params *p=d->functionParams;move_runtime_3d(d,id,p->pNodeParams,NULL,NULL,p->node,NULL);return 1;}
case CUPTI_RUNTIME_TRACE_CBID_cudaGraphExecMemcpyNodeSetParams_v10020:
 {const cudaGraphExecMemcpyNodeSetParams_v10020_params *p=d->functionParams;move_runtime_3d(d,id,p->pNodeParams,NULL,NULL,p->node,p->hGraphExec);return 1;}
case CUPTI_RUNTIME_TRACE_CBID_cudaEventRecord_v3020:
case CUPTI_RUNTIME_TRACE_CBID_cudaEventRecord_ptsz_v7000:
 {const cudaEventRecord_v3020_params *p=d->functionParams;move_sync(d,id,domain,(void*)p->event,(void*)p->stream,0);return 1;}
case CUPTI_RUNTIME_TRACE_CBID_cudaEventRecordWithFlags_v11010:
case CUPTI_RUNTIME_TRACE_CBID_cudaEventRecordWithFlags_ptsz_v11010:
 {const cudaEventRecordWithFlags_v11010_params *p=d->functionParams;move_sync(d,id,domain,(void*)p->event,(void*)p->stream,p->flags);return 1;}
case CUPTI_RUNTIME_TRACE_CBID_cudaStreamWaitEvent_v3020:
case CUPTI_RUNTIME_TRACE_CBID_cudaStreamWaitEvent_ptsz_v7000:
 {const cudaStreamWaitEvent_v3020_params *p=d->functionParams;move_sync(d,id,domain,(void*)p->event,(void*)p->stream,p->flags);return 1;}
case CUPTI_RUNTIME_TRACE_CBID_cudaStreamSynchronize_v3020:
case CUPTI_RUNTIME_TRACE_CBID_cudaStreamSynchronize_ptsz_v7000:
 {const cudaStreamSynchronize_v3020_params *p=d->functionParams;move_sync(d,id,domain,(void*)NULL,(void*)p->stream,0);return 1;}
case CUPTI_RUNTIME_TRACE_CBID_cudaEventSynchronize_v3020:
 {const cudaEventSynchronize_v3020_params *p=d->functionParams;move_sync(d,id,domain,(void*)p->event,NULL,0);return 1;}
case CUPTI_RUNTIME_TRACE_CBID_cudaDeviceSynchronize_v3020:move_sync(d,id,domain,NULL,NULL,0);return 1;
default:return 0;}}
