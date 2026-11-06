// SPDX-License-Identifier: MIT
// Open grid/argument fixture. Compile on the builder; never capture its launch.
extern "C" __global__ void native_affine(unsigned* output, unsigned count,
                                        unsigned scale, unsigned bias) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) output[i] = scale * i + bias;
}
