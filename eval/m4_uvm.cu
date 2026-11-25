// Motivation M4 (docs/osdi/experiments.md, quotes 446, 447): what the driver
// keeps from a semantic policy. On Linux with the vendor stack, the same bytes
// reach the GPU three ways: (1) unified memory migrated by the driver on GPU
// page faults, (2) unified memory with the driver's prefetch hint, (3) an
// explicit copy from pinned host memory. An engine can trigger (1) and (2) but
// cannot steer where or when the driver places pages. One kernel reads every
// byte after each, so all three are timed to the same point: data on the GPU
// and read once. Prints one JSON object per size.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#define CHECK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
  fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e)); exit(1); } } while (0)

__global__ void touch(const unsigned long long *p, size_t n, unsigned long long *sum) {
  unsigned long long s = 0;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n;
       i += (size_t)gridDim.x * blockDim.x)
    s += p[i];
  atomicAdd(sum, s);
}

static float read_on_gpu(const void *p, size_t bytes, unsigned long long *sum, cudaStream_t s) {
  cudaEvent_t a, b;
  CHECK(cudaEventCreate(&a));
  CHECK(cudaEventCreate(&b));
  CHECK(cudaEventRecord(a, s));
  touch<<<1024, 256, 0, s>>>((const unsigned long long *)p, bytes / 8, sum);
  CHECK(cudaGetLastError());
  CHECK(cudaEventRecord(b, s));
  CHECK(cudaEventSynchronize(b));
  float ms = 0;
  CHECK(cudaEventElapsedTime(&ms, a, b));
  CHECK(cudaEventDestroy(a));
  CHECK(cudaEventDestroy(b));
  return ms;
}

int main(int argc, char **argv) {
  int device = 0;
  CHECK(cudaSetDevice(device));
  cudaStream_t s;
  CHECK(cudaStreamCreate(&s));
  unsigned long long *sum;
  CHECK(cudaMalloc(&sum, sizeof(*sum)));
  for (int arg = 1; arg < argc; arg++) {
    size_t bytes = (size_t)strtoull(argv[arg], nullptr, 10) << 20;  // MiB
    // (1) Unified memory, first touched on the host, migrated on GPU faults.
    void *managed;
    CHECK(cudaMallocManaged(&managed, bytes));
    memset(managed, 1, bytes);
    float fault_ms = read_on_gpu(managed, bytes, sum, s);
    // A second read with the pages already resident: the kernel alone.
    float resident_ms = read_on_gpu(managed, bytes, sum, s);
    // (2) The same, with the driver's prefetch hint before the read.
    memset(managed, 2, bytes);  // back on the host
    cudaEvent_t a, b;
    CHECK(cudaEventCreate(&a));
    CHECK(cudaEventCreate(&b));
    CHECK(cudaEventRecord(a, s));
#if CUDART_VERSION >= 13000
    // CUDA 13 names the destination as a location and takes flags.
    cudaMemLocation where = {};
    where.type = cudaMemLocationTypeDevice;
    where.id = device;
    CHECK(cudaMemPrefetchAsync(managed, bytes, where, 0, s));
#else
    CHECK(cudaMemPrefetchAsync(managed, bytes, device, s));
#endif
    touch<<<1024, 256, 0, s>>>((const unsigned long long *)managed, bytes / 8, sum);
    CHECK(cudaEventRecord(b, s));
    CHECK(cudaEventSynchronize(b));
    float prefetch_ms = 0;
    CHECK(cudaEventElapsedTime(&prefetch_ms, a, b));
    CHECK(cudaFree(managed));
    // (3) Explicit copy from pinned host memory into device memory, then read.
    void *host, *dev;
    CHECK(cudaMallocHost(&host, bytes));
    CHECK(cudaMalloc(&dev, bytes));
    memset(host, 3, bytes);
    CHECK(cudaEventRecord(a, s));
    CHECK(cudaMemcpyAsync(dev, host, bytes, cudaMemcpyHostToDevice, s));
    touch<<<1024, 256, 0, s>>>((const unsigned long long *)dev, bytes / 8, sum);
    CHECK(cudaEventRecord(b, s));
    CHECK(cudaEventSynchronize(b));
    float copy_ms = 0;
    CHECK(cudaEventElapsedTime(&copy_ms, a, b));
    CHECK(cudaFreeHost(host));
    CHECK(cudaFree(dev));
    CHECK(cudaEventDestroy(a));
    CHECK(cudaEventDestroy(b));
    printf("{\"mib\": %zu, \"fault_migrate_ms\": %.3f, \"prefetch_hint_ms\": %.3f, "
           "\"pinned_copy_ms\": %.3f, \"resident_read_ms\": %.3f}\n",
           bytes >> 20, fault_ms, prefetch_ms, copy_ms, resident_ms);
    fflush(stdout);
  }
  CHECK(cudaFree(sum));
  return 0;
}
