/* Generated from modelos-l1-rm v1. No raw handle or CPU address. */
#define L1_CLIENT 0
#define L1_DEVICE 1
#define L1_SUB 2
#define L1_GPU_BIAS 3
#define L1_WEIGHTS_PHYS 4
#define L1_MODEL_BYTES 5
#define L1_STATE_BYTES 6
#define L1_HOST_BYTES 7
#define L1_VA 8
#define L1_VIRT 9
#define L1_GROUP 10
#define L1_CTX 11
#define L1_LOCAL 12
#define L1_HOST 13
#define L1_ERROR 14
#define L1_USERMODE 15
#define L1_DOORBELL 16
#define L1_CHANNEL 17
#define L1_COMPUTE 18
#define L1_TOKEN 19
#define L1_WEIGHTS 20
#define L1_STATE 21
#define L1_STATE_GPU 22
#define L1_STAGING 23
#define L1_RESOURCE_COUNT 24
static const NvU64 l1_defaults[L1_RESOURCE_COUNT] = {
[L1_GPU_BIAS]=0ULL,
[L1_WEIGHTS_PHYS]=4294967296ULL,
[L1_MODEL_BYTES]=1192235008ULL,
[L1_STATE_BYTES]=67108864ULL,
[L1_HOST_BYTES]=65536ULL,
[L1_STATE_GPU]=1610612736ULL,
};
static const unsigned char l1_plan_system_memory[] = {0,0,0,0,0,0,0,0,1,192,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,90,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,128,2,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
static const unsigned char l1_plan_ctxshare[] = {0,0,0,0,1,0,0,0,0,0,0,0};
static const unsigned char l1_plan_vaspace[] = {0,0,0,0,72,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,16,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
static const unsigned char l1_plan_schedule[] = {1,0,0};
static const unsigned char l1_plan_empty[] = {0};
static const unsigned char l1_plan_work_token[] = {0,0,0,0};
static const unsigned char l1_plan_doorbell[] = {1,0};
static const unsigned char l1_plan_error_memory[] = {0,0,0,0,13,0,0,0,1,192,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,58,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,16,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
static const unsigned char l1_plan_fifo[] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,4,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
static const unsigned char l1_plan_group[] = {0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
static const unsigned char l1_plan_virtual[] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
static const unsigned char l1_plan_local_memory[] = {0,0,0,0,0,0,0,0,1,193,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,24,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,32,0,0,0,0,0,0,0,32,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
static const struct l1_operation l1_operations[] = {
{.kind=L1_OP_ALLOC,.out=L1_VA,.name="va",.params=l1_plan_vaspace,.params_size=56,.parent={.slot=L1_DEVICE,.field=0,.add=0ULL},.cls=37105U,.patches=(const struct l1_relocation[]){{.offset=4,.width=4,.value={.slot=-1,.add=0ULL}},{.offset=8,.width=8,.value={.slot=-1,.add=140737488351232ULL}}},.patch_count=2},
{.kind=L1_OP_ALLOC,.out=L1_VIRT,.name="virt",.params=l1_plan_virtual,.params_size=24,.parent={.slot=L1_DEVICE,.field=0,.add=0ULL},.cls=112U,.patches=(const struct l1_relocation[]){{.offset=0,.width=8,.value={.slot=-1,.add=4096ULL}},{.offset=8,.width=8,.value={.slot=-1,.add=140737488355327ULL}},{.offset=16,.width=4,.value={.slot=L1_VA,.field=0,.add=0ULL}}},.patch_count=3},
{.kind=L1_OP_ALLOC,.out=L1_GROUP,.name="group",.params=l1_plan_group,.params_size=28,.parent={.slot=L1_DEVICE,.field=0,.add=0ULL},.cls=41068U},
{.kind=L1_OP_ALLOC,.out=L1_CTX,.name="ctx",.params=l1_plan_ctxshare,.params_size=12,.parent={.slot=L1_GROUP,.field=0,.add=0ULL},.cls=36967U,.patches=(const struct l1_relocation[]){{.offset=0,.width=4,.value={.slot=L1_VA,.field=0,.add=0ULL}}},.patch_count=1},
{.kind=L1_OP_MEMORY,.out=L1_LOCAL,.name="local",.params=l1_plan_local_memory,.params_size=128,.gpu={.slot=L1_GPU_BIAS,.field=0,.add=33554432ULL},.size={.slot=-1,.add=2097152ULL},.cls=64U,.cache=2U},
{.kind=L1_OP_MEMORY,.out=L1_HOST,.name="host",.params=l1_plan_system_memory,.params_size=128,.gpu={.slot=L1_GPU_BIAS,.field=0,.add=16777216ULL},.size={.slot=L1_HOST_BYTES,.field=0,.add=0ULL},.cls=62U,.cache=0U},
{.kind=L1_OP_MEMORY,.out=L1_ERROR,.name="error",.params=l1_plan_error_memory,.params_size=128,.gpu={.slot=L1_GPU_BIAS,.field=0,.add=17825792ULL},.size={.slot=-1,.add=4096ULL},.cls=62U,.cache=1U},
{.kind=L1_OP_ALLOC,.out=L1_USERMODE,.name="usermode",.params=l1_plan_doorbell,.params_size=2,.parent={.slot=L1_SUB,.field=0,.add=0ULL},.cls=50785U},
{.kind=L1_OP_MAP_CPU,.out=L1_DOORBELL,.name="doorbell",.object={.slot=L1_USERMODE,.field=0,.add=0ULL},.size={.slot=-1,.add=65536ULL},.flags=2U},
{.kind=L1_OP_ALLOC,.out=L1_CHANNEL,.name="channel",.params=l1_plan_fifo,.params_size=376,.parent={.slot=L1_GROUP,.field=0,.add=0ULL},.cls=51567U,.patches=(const struct l1_relocation[]){{.offset=0,.width=4,.value={.slot=L1_ERROR,.field=0,.add=0ULL}},{.offset=4,.width=4,.value={.slot=L1_LOCAL,.field=0,.add=0ULL}},{.offset=8,.width=8,.value={.slot=L1_LOCAL,.field=1,.add=0ULL}},{.offset=24,.width=4,.value={.slot=L1_CTX,.field=0,.add=0ULL}},{.offset=36,.width=4,.value={.slot=L1_LOCAL,.field=0,.add=0ULL}},{.offset=72,.width=8,.value={.slot=-1,.add=8192ULL}}},.patch_count=6},
{.kind=L1_OP_ALLOC,.out=L1_COMPUTE,.name="compute",.params=l1_plan_empty,.params_size=0,.parent={.slot=L1_CHANNEL,.field=0,.add=0ULL},.cls=52928U},
{.kind=L1_OP_CONTROL,.out=L1_GROUP,.name="group",.params=l1_plan_schedule,.params_size=3,.object={.slot=L1_GROUP,.field=0,.add=0ULL},.command=2691432705U,.capture=0U},
{.kind=L1_OP_CONTROL,.out=L1_TOKEN,.name="token",.params=l1_plan_work_token,.params_size=4,.object={.slot=L1_CHANNEL,.field=0,.add=0ULL},.command=3278831880U,.capture=1U},
{.kind=L1_OP_MEMORY,.out=L1_WEIGHTS,.name="weights",.params=l1_plan_local_memory,.params_size=128,.gpu={.slot=L1_GPU_BIAS,.field=0,.add=268435456ULL},.size={.slot=L1_MODEL_BYTES,.field=0,.add=4096ULL},.cls=64U,.cache=2U,.qwen_only=1U},
{.kind=L1_OP_MEMORY,.out=L1_STATE,.name="state",.params=l1_plan_local_memory,.params_size=128,.gpu={.slot=L1_STATE_GPU,.field=0,.add=0ULL},.size={.slot=L1_STATE_BYTES,.field=0,.add=0ULL},.cls=64U,.cache=2U,.qwen_only=1U},
{.kind=L1_OP_MEMORY,.out=L1_STAGING,.name="staging",.params=l1_plan_system_memory,.params_size=128,.gpu={.slot=L1_GPU_BIAS,.field=0,.add=67108864ULL},.size={.slot=-1,.add=4194304ULL},.cls=62U,.cache=0U,.qwen_only=1U},
};
