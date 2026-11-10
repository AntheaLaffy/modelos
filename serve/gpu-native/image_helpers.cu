// SPDX-License-Identifier: MIT
// Source norm implementations with the same by-value Tensor ABI as the
// native provider. Dimensions are compiler inputs from the model Image.
#include <cuda_bf16.h>
struct Matrix {__nv_bfloat16 *data;long long rows;};
__device__ float row_sum(float value) {
    __shared__ float warps[4];
    for(unsigned delta=16;delta;delta>>=1)
        value+=__shfl_xor_sync(0xffffffff,value,delta);
    if((threadIdx.x&31)==0)warps[threadIdx.x/32]=value;
    __syncthreads();
    unsigned lane=threadIdx.x&31;
    value=lane<4?warps[lane]:0.0f;
    for(unsigned delta=16;delta;delta>>=1)
        value+=__shfl_xor_sync(0xffffffff,value,delta);
    return value;
}
extern "C" __global__ void image_rms_norm(
    Matrix input,const __nv_bfloat16 *weight,Matrix output,long long rows,float epsilon) {
    unsigned row=blockIdx.x;
    if(row>=rows)return;
    float sum=0.0f;
    for(unsigned column=threadIdx.x;column<MODEL_HIDDEN;column+=blockDim.x) {
        float value=__bfloat162float(input.data[row*MODEL_HIDDEN+column]);
        sum+=value*value;
    }
    float factor=rsqrtf(row_sum(sum)/MODEL_HIDDEN+epsilon);
    for(unsigned column=threadIdx.x;column<MODEL_HIDDEN;column+=blockDim.x)
        output.data[row*MODEL_HIDDEN+column]=__float2bfloat16_rn(
            __bfloat162float(input.data[row*MODEL_HIDDEN+column])*factor*
            __bfloat162float(weight[column]));
}
extern "C" __global__ void image_add_rms_norm(
    Matrix hidden,Matrix residual,const __nv_bfloat16 *weight,long long rows,float epsilon) {
    unsigned row=blockIdx.x;
    if(row>=rows)return;
    float values[(MODEL_HIDDEN+127)/128],sum=0.0f;
    for(unsigned i=0,column=threadIdx.x;column<MODEL_HIDDEN;column+=blockDim.x,++i) {
        float value=__bfloat162float(hidden.data[row*MODEL_HIDDEN+column])+
                    __bfloat162float(residual.data[row*MODEL_HIDDEN+column]);
        values[i]=value;sum+=value*value;
        residual.data[row*MODEL_HIDDEN+column]=__float2bfloat16_rn(value);
    }
    float factor=rsqrtf(row_sum(sum)/MODEL_HIDDEN+epsilon);
    for(unsigned i=0,column=threadIdx.x;column<MODEL_HIDDEN;column+=blockDim.x,++i)
        hidden.data[row*MODEL_HIDDEN+column]=__float2bfloat16_rn(
            values[i]*factor*__bfloat162float(weight[column]));
}
