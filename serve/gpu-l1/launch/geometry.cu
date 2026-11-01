// SPDX-License-Identifier: MIT
// Read-only compiler-ABI fixture: ordinary CUDA, never edited instruction bytes.
#include <cuda_runtime.h>
extern "C" __global__ void launch_geometry(unsigned *q){
 if(!threadIdx.x){atomicAdd(q+94,1);q[128+blockIdx.x]=blockIdx.x+1;if(!blockIdx.x){q[90]=blockDim.x;q[91]=gridDim.x;q[92]=blockDim.y;q[93]=gridDim.y;}}
 if(threadIdx.x<32)q[16+threadIdx.x]=6*threadIdx.x+36;
}
