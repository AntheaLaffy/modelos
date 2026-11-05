// SPDX-License-Identifier: MIT
#include <cuda_runtime.h>
extern "C" __global__ void graph_seed(unsigned *q) {
 unsigned i=threadIdx.x;if(i<32)q[16+i]=3*i+7;
}
extern "C" __global__ void graph_bias(unsigned *q) {
 unsigned i=threadIdx.x;if(i<32)q[16+i]+=11;
}
extern "C" __global__ void graph_scale(unsigned *q) {
 unsigned i=threadIdx.x;if(i<32)q[16+i]*=2;
}
