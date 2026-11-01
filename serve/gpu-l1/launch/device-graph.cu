// SPDX-License-Identifier: MIT
#include <cuda_runtime.h>
extern "C" __global__ void device_graph_parent(cudaGraphExec_t graph,unsigned *queue) {
 if(threadIdx.x==0)queue[6]=(unsigned)cudaGraphLaunch(graph,cudaStreamGraphFireAndForget);
}
