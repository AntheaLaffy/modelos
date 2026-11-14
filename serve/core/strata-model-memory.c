/* SPDX-License-Identifier: MIT
 * Allocation ownership, not a heap-address heuristic. Only public CUDA
 * allocation calls made by the source engine belong to model data. Driver
 * graph/program heaps remain untouched when a fresh Instance is initialized.
 */
/* The capture launcher may rename/hardlink the source executable to
 * /out/engine. File identity proves main-module ownership without relying
 * on argv, a basename whitelist, or any content fingerprint. */
#include <sys/stat.h>
static int mos_model_caller(void *address)
{
    Dl_info info;struct stat executable,module;
    int previous=inside;inside=1;
    int found=dladdr(address,&info);
    int model=found && info.dli_fname &&
        !stat("/proc/self/exe",&executable) && !stat(info.dli_fname,&module) &&
        executable.st_dev==module.st_dev && executable.st_ino==module.st_ino;
    inside=previous;return model;
}

void modelos_strata_model_range(unsigned add,unsigned host,void *pointer,uint64_t bytes)
{
    if(inside || !pointer || (add && !bytes))return;
    int previous=inside;inside=1;pthread_mutex_lock(&lock);
    event(57,next_seq(),(uintptr_t)pointer,bytes,host,add,0,NULL,0);
    pthread_mutex_unlock(&lock);inside=previous;
}
int cudaMalloc(void **pointer,size_t bytes)
{
    typedef int (*fn)(void **,size_t);fn real=(fn)dlsym(RTLD_NEXT,"cudaMalloc");if(!real)return 999;
    int model=!inside && mos_model_caller(__builtin_return_address(0));
    int result=real(pointer,bytes);
    if(!result && model)modelos_strata_model_range(1,0,*pointer,bytes);
    return result;
}
int cudaMallocAsync(void **pointer,size_t bytes,void *stream)
{
    typedef int (*fn)(void **,size_t,void *);fn real=(fn)dlsym(RTLD_NEXT,"cudaMallocAsync");if(!real)return 999;
    int model=!inside && mos_model_caller(__builtin_return_address(0));
    int result=real(pointer,bytes,stream);
    if(!result && model)modelos_strata_model_range(1,0,*pointer,bytes);
    return result;
}
int cudaFree(void *pointer)
{
    typedef int (*fn)(void *);fn real=(fn)dlsym(RTLD_NEXT,"cudaFree");if(!real)return 999;
    int result=real(pointer);if(!result)modelos_strata_model_range(0,0,pointer,0);return result;
}
int cudaFreeAsync(void *pointer,void *stream)
{
    typedef int (*fn)(void *,void *);fn real=(fn)dlsym(RTLD_NEXT,"cudaFreeAsync");if(!real)return 999;
    int result=real(pointer,stream);if(!result)modelos_strata_model_range(0,0,pointer,0);return result;
}
