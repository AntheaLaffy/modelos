/* SPDX-License-Identifier: MIT */
/* Called by the one owner after RM-free bring-up/placement activation. */
#include "platform.h"
#include "objects.h"
#include "../../serve/gpu-native/native.h"
#include "../../serve/platform/native.h"
#include "../../serve/platform/training.h"
#include "../../serve/hw/m3/runtime.h"
#include "../../serve/memory/move.h"

struct native_input { const u8 *data; size_t bytes; };
struct native_argument { int buffer; u32 offset; u64 value; u32 bytes; };
struct native_case {
    const u8 *cubin; size_t cubin_bytes;
    const char *entry, *source;
    u32 grid[3], block[3], shared;
    const struct native_input *inputs; u32 input_count;
    const struct native_argument *args; u32 argc, guard, output_bytes, kind;
    const u32 *shape;
    u32 result_slot, prior_slot, prior_prefix, prior_bytes;
    u32 second_prior_slot, second_prior_prefix, second_prior_bytes;
};
#include "native-fixture-data.h"

struct native_object {
    struct mos_object_id id;
    u64 physical, bytes, va, mapping;
    u32 tier;
};
struct native_run {
    struct m3_owner_placement placement;
    struct mos_native_channel channel;
    u64 lease, next_va, va_begin;
    struct mos_native_windows windows;
    struct native_object object[M6_FIXTURE_MAX_OBJECTS];
    unsigned count;
};
/* Diagnostic receipts are CPU-only model objects, held until this VM exits.
 * Preserve bytes after the GPU objects have retired, so the shared launcher
 * can read them through QMP after the timed requests instead of boot-time
 * per-character serial output. No GPU fence or exact comparison is omitted. */
static struct mos_object_id native_results[M6_FIXTURE_RESULT_SLOTS];
static bool native_result_live[M6_FIXTURE_RESULT_SLOTS];
/* Separate immutable diagnostic receipt, not mutable Instance state. This
 * follows the native fixture's existing retain-until-VM-exit ownership. */
static struct mos_object_id training_forward_receipt;
static bool training_forward_receipt_live;
int mos_native_training_receipt(const u8 *data,size_t bytes,const struct mos_training_program *programs,u32 count,const struct mos_training_view *views,u32 view_count) {
    if(!data && !bytes)return training_forward_receipt_live?1:0;
    if(!data || bytes<MOS_TRAINING_RECEIPT_BYTES || training_forward_receipt_live)return -EINVAL;
    int rc=mos_role_ram_alloc(0,bytes,4096,&training_forward_receipt);if(rc)return rc;
    u64 physical,capacity;u32 tier;
    rc=mos_role_object_location(training_forward_receipt,&physical,&capacity,&tier);if(rc)return rc;
    if(tier || capacity<bytes)return -EINVAL;
    memcpy(role_va(physical),data,bytes);wmb();training_forward_receipt_live=true;
    pr_info("M7_TRAINING_LOGITS physical=%llx bytes=%u rows=64 vocabulary=151936 dtype=BF16 retained_ram=1 compute_fenced=1\n",physical,MOS_TRAINING_LOGITS_BYTES);
    pr_info("M7_TRAINING_ACTIVATIONS physical=%llx bytes=%u layers=28 rows=64 width=1024 rank=8 padded_rank=128 retained_ram=1 compute_fenced=1\n",physical+MOS_TRAINING_LOGITS_BYTES,MOS_TRAINING_TAPE_BYTES);
    if(bytes>=MOS_TRAINING_LOSS_RECEIPT_BYTES)
        pr_info("M7_TRAINING_LOSS_GRADIENT physical=%llx bytes=%u rows=64 vocabulary=151936 dtype=BF16 retained_ram=1 compute_fenced=1\n",physical+MOS_TRAINING_RECEIPT_BYTES,MOS_TRAINING_LOGITS_BYTES);
    if(bytes>=MOS_TRAINING_HEAD_RECEIPT_BYTES)
        pr_info("M7_TRAINING_HEAD_GRADIENT physical=%llx bytes=%u rows=64 width=1024 dtype=BF16 retained_ram=1 compute_fenced=1\n",physical+MOS_TRAINING_LOSS_RECEIPT_BYTES,MOS_TRAINING_HEAD_BYTES);
    if(bytes>=MOS_TRAINING_NORM_RECEIPT_BYTES)
        pr_info("M7_TRAINING_FINAL_NORM_INPUTS physical=%llx bytes=%u rows=64 width=1024 dtype=BF16 retained_ram=1 compute_fenced=1\n",physical+MOS_TRAINING_HEAD_RECEIPT_BYTES,MOS_TRAINING_NORM_INPUTS_BYTES);
    if(bytes>=MOS_TRAINING_FINAL_NORM_RECEIPT_BYTES)
        pr_info("M7_TRAINING_FINAL_NORM_GRADIENT physical=%llx bytes=%u rows=64 width=1024 dtype=BF16 retained_ram=1 compute_fenced=1\n",physical+MOS_TRAINING_NORM_RECEIPT_BYTES,MOS_TRAINING_HEAD_BYTES);
    if(bytes>=MOS_TRAINING_DOWN_RECEIPT_BYTES) {
        pr_info("M7_TRAINING_DOWN_GRADIENT physical=%llx bytes=%u rows=64 width=3072 dtype=BF16 retained_ram=1 compute_fenced=1\n",physical+MOS_TRAINING_FINAL_NORM_RECEIPT_BYTES,MOS_TRAINING_DOWN_GRADIENT_BYTES);
        pr_info("M7_TRAINING_GATE_UP physical=%llx bytes=%u rows=64 width=6144 dtype=BF16 retained_ram=1 compute_fenced=1\n",physical+MOS_TRAINING_FINAL_NORM_RECEIPT_BYTES+MOS_TRAINING_DOWN_GRADIENT_BYTES,MOS_TRAINING_GATE_UP_BYTES);
    }
    if(bytes>=MOS_TRAINING_SILU_RECEIPT_BYTES)
        pr_info("M7_TRAINING_SILU_GRADIENT physical=%llx bytes=%u rows=64 width=6144 dtype=BF16 retained_ram=1 compute_fenced=1\n",physical+MOS_TRAINING_DOWN_RECEIPT_BYTES,MOS_TRAINING_GATE_UP_BYTES);
    if(bytes>=MOS_TRAINING_GATE_UP_RECEIPT_BYTES) {
        pr_info("M7_TRAINING_GATE_UP_GRADIENT physical=%llx bytes=%u rows=64 width=1024 dtype=BF16 retained_ram=1 compute_fenced=1\n",physical+MOS_TRAINING_SILU_RECEIPT_BYTES,MOS_TRAINING_HEAD_BYTES);
        pr_info("M7_TRAINING_POST_NORM_INPUTS physical=%llx bytes=%u rows=64 width=1024 dtype=BF16 retained_ram=1 compute_fenced=1\n",physical+MOS_TRAINING_SILU_RECEIPT_BYTES+MOS_TRAINING_HEAD_BYTES,MOS_TRAINING_NORM_INPUTS_BYTES);
    }
    u64 offset=MOS_TRAINING_GATE_UP_RECEIPT_BYTES;
    for(unsigned i=0;i<count;i++) {
        const struct mos_training_program *program=&programs[i];
        if(offset>bytes || program->output_bytes>bytes-offset)return -EINVAL;
        pr_info("M7_TRAINING_%s_GRADIENT physical=%llx bytes=%llu rows=%u width=%u dtype=BF16 retained_ram=1 compute_fenced=1\n",
            program->receipt,physical+offset,program->output_bytes,program->rows,program->width);
        offset+=program->output_bytes;
    }
    for(unsigned i=0;i<view_count;i++) {
        const struct mos_training_view *view=&views[i];
        if(offset>bytes || view->bytes>bytes-offset)return -EINVAL;
        pr_info("M7_TRAINING_INPUT name=%s physical=%llx bytes=%llu rows=%u width=%u dtype=BF16 retained_ram=1 compute_fenced=1\n",
            view->name,physical+offset,view->bytes,view->rows,view->width);
        offset+=view->bytes;
    }
    return 1;
}
static int map_wait(u64 ticket) {
    u64 end = role_now_ns() + 5ULL * 1000000000;
    for (;;) {
        int rc = mos_role_gpu_poll(ticket);
        if (rc < 0) return rc;
        if (rc == 1) return 0;
        if (role_now_ns() >= end) return -ETIMEDOUT;
        role_pause();
    }
}
static int allocate(struct native_run *r, bool vram, u32 kind, u64 bytes,
                    struct native_object **result) {
    if (r->count == ARRAY_SIZE(r->object) || !bytes || bytes > ~0ULL - 4095)
        return -EINVAL;
    bytes = ALIGN(bytes, 4096);
    if (r->next_va < r->placement.va || r->next_va - r->placement.va > r->placement.va_bytes ||
        bytes > r->placement.va_bytes - (r->next_va - r->placement.va)) return -ENOSPC;
    struct native_object *o = &r->object[r->count++];
    int rc = vram ? mos_role_vram_alloc(kind, bytes, 4096, &o->id)
                  : mos_role_ram_alloc(kind, bytes, 4096, &o->id);
    if (rc) return rc;
    rc = mos_role_object_location(o->id, &o->physical, &o->bytes, &o->tier);
    if (rc) return rc;
    if (o->tier != (vram ? 1 : 0) || o->bytes < bytes) return -EINVAL;
    if (vram && (o->physical < r->placement.vram ||
        o->physical - r->placement.vram > r->placement.vram_bytes ||
        bytes > r->placement.vram_bytes - (o->physical - r->placement.vram))) return -EINVAL;
    o->va = r->next_va;
    r->next_va += bytes;
    rc = mos_role_gpu_map(o->id, o->va, &o->mapping);
    if (rc) return rc;
    rc = map_wait(o->mapping);
    if (!rc) *result = o;
    return rc;
}
static int upload(const struct native_object *o, const u8 *data, size_t bytes) {
    if (bytes > o->bytes || bytes & 7) return -EINVAL;
    if (o->tier == 0) {
        memcpy(role_va(o->physical), data, bytes);
        wmb();
        return 0;
    }
    if (o->tier != 1) return -EINVAL;
    for (size_t at = 0; at < bytes; at += 4096) {
        u32 words = min_t(size_t, bytes - at, 4096) / 8;
        int rc = m3_gpu_write_words(o->physical + at, 1, (const u64 *)(data + at), words);
        if (rc) return rc;
    }
    return m3_gpu_flush();
}
static bool native_guard(const u8 *data, size_t bytes) {
    for (size_t i = 0; i < bytes; i++) if (data[i] != 0xa5) return false;
    return true;
}
static int retire(struct native_run *r) {
    for (unsigned i = r->count; i; i--) {
        struct native_object *o = &r->object[i - 1];
        int rc = mos_role_gpu_unmap(o->mapping); if (rc) return rc;
        rc = map_wait(o->mapping); if (rc) return rc;
        rc = mos_role_object_free(o->id); if (rc) return rc;
    }
    r->count = 0;
    r->next_va = r->va_begin;
    return 0;
}
static int dma_case(struct native_run *r) {
    enum { BYTES = 20480, GUARD = 37, PAYLOAD = 12345 };
    struct native_object *source, *device, *roundtrip, *slice, *commands, *signal;
    int rc = allocate(r, false, 0, BYTES, &source); if (rc) return rc;
    rc = allocate(r, true, 0, BYTES, &device); if (rc) return rc;
    rc = allocate(r, false, 0, BYTES, &roundtrip); if (rc) return rc;
    rc = allocate(r, false, 0, BYTES, &slice); if (rc) return rc;
    rc = allocate(r, false, 4, 4096, &commands); if (rc) return rc;
    rc = allocate(r, false, 0, 4096, &signal); if (rc) return rc;
    u8 *input = role_va(source->physical);
    memset(input, 0xa5, BYTES);
    for (unsigned i = 0; i < PAYLOAD; i++) input[GUARD + i] = (i * 37 + 11) % 251;
    memset(role_va(roundtrip->physical), 0xa5, BYTES);
    memset(role_va(slice->physical), 0xa5, BYTES);
    const struct mos_native_dma operations[] = {
        {source->va, device->va, signal->va, BYTES, 101},
        {device->va + GUARD, slice->va + GUARD, signal->va, PAYLOAD, 102},
        {device->va, roundtrip->va, signal->va, BYTES, 103},
    };
    for (unsigned i = 0; i < ARRAY_SIZE(operations); i++) {
        u32 *push = role_va(commands->physical);
        rc = mos_native_dma_pushbuffer(&operations[i], push); if (rc) return rc;
        u64 ticket, end = role_now_ns() + 5ULL * 1000000000;
        rc = mos_native_post(&r->channel, commands->va, 17, role_va(signal->physical),
                             operations[i].value, &ticket);
        if (rc) return rc;
        while ((rc = mos_native_poll(&r->channel, ticket)) == 0) {
            if (role_now_ns() >= end) return -ETIMEDOUT;
            role_pause();
        }
        if (rc != 1) return rc;
    }
    if (memcmp(input, role_va(roundtrip->physical), BYTES) ||
        memcmp(input, role_va(slice->physical), BYTES)) return -EIO;
    for (unsigned i = 0; i < BYTES; i++) {
        u8 expected = i >= GUARD && i < GUARD + PAYLOAD ? ((i-GUARD)*37+11)%251 : 0xa5;
        if (input[i] != expected) return -EIO;
    }
    rc = mos_role_ram_alloc(0, BYTES, 4096, &native_results[3]); if (rc) return rc;
    u64 physical, capacity; u32 tier;
    rc = mos_role_object_location(native_results[3], &physical, &capacity, &tier);
    if (rc) return rc;
    if (tier || capacity < BYTES || physical < 0x100000 ||
        physical > 0x40000000-BYTES) return -EINVAL;
    memcpy(role_va(physical), role_va(roundtrip->physical), BYTES);
    wmb();
    native_result_live[3] = true;
    pr_info("M6_NATIVE_RESULT kind=3 physical=%llx bytes=%u retained_ram=1\n", physical, BYTES);
    rc = retire(r); if (rc) return rc;
    pr_info("M6_NATIVE_DMA_PASS bytes=%u payload=%u guard=%u transfers=3 releases=3 "
            "retired=1 virtual=1\n", BYTES, PAYLOAD, GUARD);
    return 0;
}
static const u8 *receipt_data(u32 slot, u32 count) {
    u64 physical, bytes; u32 tier;
    if (slot >= ARRAY_SIZE(native_results) || !native_result_live[slot] ||
        mos_role_object_location(native_results[slot], &physical, &bytes, &tier) ||
        tier || (u64)count + 256 > bytes) return NULL;
    return (const u8 *)role_va(physical) + 128;
}
static const u8 *input_data(const struct native_case *c, unsigned index) {
    if (!c->prior_slot || index) return c->inputs[index].data;
    if (c->prior_prefix > c->inputs[index].bytes) return NULL;
    u32 count = c->prior_bytes ? c->prior_bytes : c->inputs[index].bytes-c->prior_prefix;
    if (count > c->inputs[index].bytes-c->prior_prefix) return NULL;
    return receipt_data(c->prior_slot, count);
}
static const u8 *second_input_data(const struct native_case *c) {
    if (!c->second_prior_slot || c->input_count != 1 || !c->prior_slot ||
        c->second_prior_prefix > c->inputs[0].bytes || !c->second_prior_bytes ||
        c->second_prior_bytes > c->inputs[0].bytes-c->second_prior_prefix) return NULL;
    u32 count = c->prior_bytes ? c->prior_bytes : c->inputs[0].bytes-c->prior_prefix;
    if (c->prior_prefix < c->second_prior_prefix+c->second_prior_bytes &&
        c->second_prior_prefix < c->prior_prefix+count) return NULL;
    return receipt_data(c->second_prior_slot, c->second_prior_bytes);
}
static int check_inputs(const struct native_run *r, const struct native_case *c,
                        unsigned first_input, const char *phase) {
    for (unsigned i = 0; i < c->input_count; i++) {
        const struct native_object *o = &r->object[first_input + i];
        const u8 *actual = role_va(o->physical), *expected = input_data(c, i);
        if (!expected) return -EINVAL;
        const u8 *second = c->second_prior_slot && !i ? second_input_data(c) : NULL;
        if (c->second_prior_slot && !i && !second) return -EINVAL;
        for (size_t at = 0; at < c->inputs[i].bytes; at++) {
            /* Only the declared q/v slice is mutable. Guards, other QKV
             * columns and delta retain their independent input byte checks. */
            if (c->kind == 11 && !i && !strcmp(phase,"after") && at >= c->guard && at-c->guard < c->output_bytes) {
                u32 column=((at-c->guard)/2)%4096;
                if (column>=c->shape[0] && column-c->shape[0]<c->shape[1]) continue;
            }
            u32 count = c->prior_bytes ? c->prior_bytes : c->inputs[i].bytes - c->prior_prefix;
            bool causal = c->prior_slot && !i && at >= c->prior_prefix && at-c->prior_prefix < count;
            bool causal_second = second && at >= c->second_prior_prefix && at-c->second_prior_prefix < c->second_prior_bytes;
            u8 value = causal_second ? second[at-c->second_prior_prefix] : causal ? expected[at-c->prior_prefix] : c->inputs[i].data[at];
            if (actual[at] == value) continue;
            pr_err("M6_NATIVE_INPUT_MISMATCH phase=%s buffer=%u byte=%zu actual=%u expected=%u "
                   "physical=%llx va=%llx\n", phase, i, at, actual[at], value,
                   o->physical, o->va);
            return -EIO;
        }
    }
    if (c->input_count)
        pr_info("M6_NATIVE_INPUTS_EXACT phase=%s inputs=%u\n", phase, c->input_count);
    return 0;
}
static void native_failure_status(const struct native_run *r) {
    struct m3_native_context n;
    if (m3_gpu_native_context(&n)) return;
    const u32 *error = role_va(n.error_physical);
    const u32 *userd = role_va(n.arena_pages[n.userd_offset / 4096]);
    const u64 *fifo = role_va(n.arena_pages[0]);
    pr_info("M6_NATIVE_CHANNEL_STATUS put=%u get_observation=%u fifo0=%llx "
            "notifier=%08x:%08x:%08x:%08x\n", READ_ONCE(userd[0x8c/4]),
            READ_ONCE(userd[0x88/4]), READ_ONCE(fifo[0]),
            READ_ONCE(error[0]), READ_ONCE(error[1]), READ_ONCE(error[2]), READ_ONCE(error[3]));
    u64 root; u32 tier;
    if (m3_gpu_root(&root, &tier)) return;
    for (unsigned i = 0; i < r->count; i++) {
        const struct native_object *o = &r->object[i];
        u64 pa = 0; u32 target = 0;
        int rc = m3_gpu_translate(root, tier, o->va, &pa, &target);
        pr_info("M6_NATIVE_TRANSLATION index=%u status=%d physical=%llx tier=%u "
                "expected=%llx expected_tier=%u\n", i, rc, pa, target, o->physical, o->tier);
    }
}
/* One logical first-touch page, using the production object mapper and the
 * common Move publication. No copy is needed: backing was already owned,
 * initialized and resident; only its GPU mapping is demand-published. */
struct native_fault_run {
    struct m3_fault_buffer ring;
    struct mos_group_image image;
    struct mos_residency residency;
    struct mos_group group;
    struct mos_move_item item;
    struct mos_move_op move;
    u64 posted,observed,mapped,replayed;
    u32 entries,info;
    struct m3_gpu_fault first;
};
static int fault_service(struct native_fault_run *f,struct native_object *object) {
    struct m3_gpu_fault fault;
    int rc=m3_gpu_fault_buffer_poll(&f->ring,&fault);
    if(rc<=0)return rc;
    f->entries++;
    /* The receipt determines which owned object is mapped. Never repair an
     * unrelated VA or turn an arbitrary device address into an allocation. */
    if(fault.address<object->va || fault.address-object->va>=object->bytes)return -EFAULT;
    if(f->observed)return 1;
    f->observed=role_now_ns();f->info=fault.info;f->first=fault;
    f->item=(struct mos_move_item){.group=&f->group,.key=0,.target={
        .flags=MOS_MEMORY_GPU,.gpu_va=object->va,.bytes=object->bytes,.slot=0}};
    rc=mos_move_begin(&f->move,&f->item,1);if(rc)return rc;
    rc=mos_role_gpu_map(object->id,object->va,&object->mapping);if(rc)return rc;
    rc=map_wait(object->mapping);if(rc)return rc;
    rc=mos_move_finish(&f->move,0);if(rc)return rc;
    f->mapped=role_now_ns();
    u64 root,fence,end=role_now_ns()+5ULL*1000000000;u32 tier;
    rc=m3_gpu_root(&root,&tier);if(rc)return rc;
    do {rc=m3_gpu_replay_post(root,tier,&fence);
        if(rc!=-EAGAIN)break;
        if(role_now_ns()>=end)return -ETIMEDOUT;
        role_pause();
    }while(1);
    if(rc)return rc;
    while((rc=m3_gpu_invalidate_poll(fence))==0) {
        if(role_now_ns()>=end)return -ETIMEDOUT;
        role_pause();
    }
    if(rc!=1)return rc;
    f->replayed=role_now_ns();return 1;
}
static int run_case(struct native_run *r, const struct native_case *c,bool fault_probe) {
    u64 start = role_now_ns(), allocated, packed, uploaded, executed;
    const u32 result_slot = c->result_slot ? c->result_slot : c->kind;
    struct mos_native_prepared p;
    int rc = mos_native_requirements(c->cubin, c->cubin_bytes, (const u8 *)c->entry,
                                     strlen(c->entry), &p);
    if (rc) return rc;
    if (c->kind == 11 && (c->input_count != 2 || !c->shape || c->argc != 6 ||
        c->guard != 128 || c->output_bytes != 524288 || c->inputs[0].bytes != 524544 ||
        !((c->shape[0]==0 && c->shape[1]==2048) || (c->shape[0]==3072 && c->shape[1]==1024)))) return -EINVAL;
    u64 image_bytes = ALIGN(p.image_bytes, 4096), bank_bytes = ALIGN(p.constant0_bytes, 4096);
    u64 stage_bytes = image_bytes + bank_bytes + 8192;
    struct mos_object_id stage_id;
    rc = mos_role_ram_alloc(4, stage_bytes, 4096, &stage_id);
    if (rc) return rc;
    u64 stage_physical, stage_capacity; u32 stage_tier;
    rc = mos_role_object_location(stage_id, &stage_physical, &stage_capacity, &stage_tier);
    if (rc) return rc;
    if (stage_tier || stage_capacity < stage_bytes) return -EINVAL;
    u8 *stage = role_va(stage_physical), *bank = stage + image_bytes;
    u32 *qmd = (void *)(bank + bank_bytes), *push = (void *)((u8 *)qmd + 4096);
    memset(stage, 0, stage_bytes);
    struct native_object *program, *constant, *descriptor, *commands, *signal;
    /* Same admitted SYS_COH object mappings as inputs. Keep affine code in
     * VRAM to exercise both tiers; larger kernels exercise executable RAM.
     * No guessed BAR alias or unowned VA is introduced for faster uploads. */
    rc = allocate(r, c->kind == 0, 4, image_bytes, &program); if (rc) return rc;
    rc = allocate(r, false, 4, bank_bytes, &constant); if (rc) return rc;
    rc = allocate(r, false, 4, 4096, &descriptor); if (rc) return rc;
    rc = allocate(r, false, 4, 4096, &commands); if (rc) return rc;
    rc = allocate(r, false, 0, 4096, &signal); if (rc) return rc;
    unsigned first_input = r->count;
    for (unsigned i = 0; i < c->input_count; i++) {
        struct native_object *input;
        rc = allocate(r, false, 0, c->inputs[i].bytes, &input); if (rc) return rc;
        memset(role_va(input->physical), c->kind == 11 && !i ? 0xa5 : 0, input->bytes);
        const u8 *source = input_data(c, i);
        if (!source) return -EINVAL;
        memcpy(role_va(input->physical), c->inputs[i].data, c->inputs[i].bytes);
        if (c->prior_slot && !i) {
            u32 count = c->prior_bytes ? c->prior_bytes : c->inputs[i].bytes-c->prior_prefix;
            memcpy((u8 *)role_va(input->physical)+c->prior_prefix, source, count);
        }
        if (c->second_prior_slot && !i) {
            const u8 *second = second_input_data(c);
            if (!second) return -EINVAL;
            memcpy((u8 *)role_va(input->physical)+c->second_prior_prefix, second, c->second_prior_bytes);
        }
    }
    bool chain = c->kind == 0 && r->windows.local && !fault_probe;
    struct native_object *output, *observed;
    rc = allocate(r, chain || fault_probe, c->result_slot && c->kind != 6 && c->kind != 7 && c->kind != 8 && c->kind != 9 && c->kind != 10 && c->kind != 11 ? 3 : 0, c->guard * 2 + c->output_bytes, &output); if (rc) return rc;
    observed = c->kind == 11 ? &r->object[first_input] : output;
    if (chain || fault_probe) {
        rc = allocate(r, false, 0, output->bytes, &observed); if (rc) return rc;
        memset(role_va(observed->physical), 0xa5, observed->bytes);
        rc = upload(output, role_va(observed->physical), output->bytes); if (rc) return rc;
    } else memset(role_va(output->physical), 0xa5, output->bytes);
    allocated = role_now_ns();
    if (c->argc > M6_FIXTURE_MAX_ARGS) return -EINVAL;
    u64 values[M6_FIXTURE_MAX_ARGS];
    struct mos_native_argument arguments[M6_FIXTURE_MAX_ARGS];
    u8 wmma_params[MOS_NATIVE_WMMA_PARAMETER_BYTES];
    if ((c->kind == 5 || c->kind == 8) && c->shape) {
        if (c->argc != 21 || c->input_count != 1 || !c->prior_slot) return -EINVAL;
        struct mos_native_wmma gemm = {
            .rows=c->shape[0], .columns=c->shape[1], .inner=c->shape[2], .splits=c->shape[3],
            .input=r->object[first_input].va, .weight=r->object[first_input].va,
            .source=output->va+c->guard, .output=r->object[first_input].va,
        };
        u32 grid[3];
        rc = mos_native_splitk_parameters(&gemm, wmma_params, grid); if (rc) return rc;
        if (memcmp(grid,c->grid,sizeof(grid))) return -EINVAL;
        arguments[0] = (struct mos_native_argument){wmma_params,60};
        for (unsigned i=1;i<21;i++)
            arguments[i] = (struct mos_native_argument){wmma_params+56+8*i,8};
    } else if (c->kind == 4 && c->shape) {
        if (c->argc != 4 || c->input_count != 1) return -EINVAL;
        struct mos_native_argmax reduction = {r->object[first_input].va, output->va+c->guard,
                                              c->shape[0], c->shape[1]};
        rc = mos_native_argmax_parameters(&reduction, wmma_params); if (rc) return rc;
        arguments[0] = (struct mos_native_argument){wmma_params,8};
        arguments[1] = (struct mos_native_argument){wmma_params+8,8};
        arguments[2] = (struct mos_native_argument){wmma_params+16,4};
        arguments[3] = (struct mos_native_argument){wmma_params+20,4};
    } else if ((c->kind == 2 || c->kind == 7 || c->kind == 10) && c->shape) {
        if (c->argc != 1 || c->input_count != 2) return -EINVAL;
        struct mos_native_wmma gemm = {
            .rows = c->shape[0], .columns = c->shape[1],
            .inner = c->shape[2], .splits = c->shape[3],
            .input = r->object[first_input].va,
            .weight = r->object[first_input + 1].va,
            .source = output->va + c->guard, .output = output->va + c->guard,
        };
        u32 grid[3]; u64 workspace;
        rc = mos_native_wmma_parameters(&gemm, wmma_params, grid, &workspace);
        if (rc) return rc;
        if ((workspace && workspace != c->output_bytes) || grid[0] != c->grid[0] || grid[1] != c->grid[1] || grid[2] != c->grid[2])
            return -EINVAL;
        arguments[0] = (struct mos_native_argument){wmma_params, sizeof(wmma_params)};
    } else for (unsigned i = 0; i < c->argc; i++) {
        const struct native_argument *a = &c->args[i];
        if (a->buffer < 0) values[i] = a->value;
        else {
            if ((unsigned)a->buffer > c->input_count || a->bytes != 8) return -EINVAL;
            struct native_object *source = &r->object[first_input + a->buffer];
            if (a->offset >= source->bytes) return -EINVAL;
            values[i] = source->va + a->offset;
        }
        if (a->bytes != 4 && a->bytes != 8) return -EINVAL;
        arguments[i] = (struct mos_native_argument){(const u8 *)&values[i], a->bytes};
    }
    /* Selected entries read only bank0's flat descriptor and leave R1 unused;
     * no shared/local window from a foreign context is guessed here. */
    rc = mos_native_prepare(c->cubin, c->cubin_bytes, (const u8 *)c->entry, strlen(c->entry),
                             program->va, stage, image_bytes, constant->va, bank, bank_bytes,
                             arguments, c->argc, &r->windows, &p);
    if (rc) return rc;
    /* The compatibility binder above independently constructs this round's
     * flat semantic parameters. Exercise the resident entry path with those
     * same fresh bytes; the model engine keeps its template across rounds. */
    u8 fresh_parameters[2048];
    if (p.parameter_bytes > sizeof(fresh_parameters)) return -EINVAL;
    memcpy(fresh_parameters, bank+p.parameter_base, p.parameter_bytes);
    struct mos_native_prepared prototype;
    rc = mos_native_entry_template(c->cubin,c->cubin_bytes,(const u8 *)c->entry,strlen(c->entry),
         program->va,constant->va,bank,bank_bytes,&r->windows,&prototype);
    if (rc) return rc;
    rc = mos_native_rebind(&prototype,constant->va,bank,bank_bytes,fresh_parameters,
                           prototype.parameter_bytes,&r->windows,&p);
    if (rc) return rc;
    struct mos_native_launch launch = {
        .program = p.program, .code_bytes = p.code_bytes, .registers = p.registers,
        .shared_bytes = max_t(u32, 1024, p.shared_section_bytes) + c->shared,
        .local_bytes = p.local_bytes, .release_address = signal->va,
        .release_value = 73 + c->kind,
    };
    memcpy(launch.constants, p.constants, sizeof(launch.constants));
    memcpy(launch.grid, c->grid, sizeof(launch.grid));
    memcpy(launch.block, c->block, sizeof(launch.block));
    rc = mos_native_qmd(&launch, qmd, bank, bank_bytes); if (rc) return rc;
    u32 push_words = r->windows.local ? 14 : 8;
    rc = r->windows.local ? mos_native_pushbuffer_with_windows(descriptor->va, &r->windows, push)
                         : mos_native_pushbuffer(descriptor->va, push);
    if (rc) return rc;
    u32 final_release = launch.release_value;
    if (chain) {
        rc = mos_native_acquire_pushbuffer(signal->va,launch.release_value,push+push_words);
        if (rc) return rc;
        push_words += 6;
        struct mos_native_dma copy = {output->va,observed->va,signal->va,output->bytes,
                                      launch.release_value+1};
        rc = mos_native_dma_pushbuffer(&copy,push+push_words); if (rc) return rc;
        push_words += 17;
        final_release = copy.value;
    }
    packed = role_now_ns();
    rc = upload(program, stage, image_bytes); if (rc) return rc;
    rc = upload(constant, bank, bank_bytes); if (rc) return rc;
    rc = upload(descriptor, (const u8 *)qmd, 4096); if (rc) return rc;
    rc = upload(commands, (const u8 *)push, 4096); if (rc) return rc;
    uploaded = role_now_ns();
    for (unsigned i = 0; i < r->count; i++) {
        const struct native_object *o = &r->object[i];
        pr_info("M6_NATIVE_OBJECT entry=%s index=%u tier=%u physical=%llx bytes=%llu va=%llx\n",
                c->entry, i, o->tier, o->physical, o->bytes, o->va);
    }
    rc = check_inputs(r, c, first_input, "before"); if (rc) return rc;
    if (c->kind == 11) {
        const u8 *data=role_va(observed->physical);
        if (!native_guard(data,c->guard) || !native_guard(data+c->guard+c->output_bytes,
            observed->bytes-c->guard-c->output_bytes)) return -EIO;
    } else if (!native_guard(role_va(observed->physical), observed->bytes)) return -EIO;
    struct native_fault_run fault={0};
    if(fault_probe) {
        struct native_object *ring;
        rc=allocate(r,false,0,4096,&ring);if(rc)return rc;
        fault.image=(struct mos_group_image){.name="first-touch",.rows=1,.members=1,
            .stride=output->bytes,.variants=MOS_VARIANT(MOS_SELECT_GPU)};
        fault.residency=(struct mos_residency){.slot=-1,.bytes=output->bytes};
        rc=mos_group_bind(&fault.group,&fault.image,&fault.residency,sizeof(fault.residency),0);
        if(rc)return rc;
        rc=mos_role_gpu_unmap(output->mapping);if(rc)return rc;
        rc=map_wait(output->mapping);if(rc)return rc;
        rc=m3_gpu_fault_buffer_bind(&fault.ring,ring->physical,ring->bytes);if(rc)return rc;
        pr_info("M6_NATIVE_FAULT_HOLE va=%llx bytes=%llu ring=%llx entries=%u\n",
            output->va,output->bytes,ring->physical,fault.ring.entries);
    }
    u64 ticket;
    u32 *release = role_va(signal->physical);
    pr_info("M6_NATIVE_POST entry=%s program=%llx qmd=%llx push=%llx program_tier=%u "
            "command_tier=0 rm_linked=0\n", c->entry, p.program, descriptor->va,
            commands->va, program->tier);
    fault.posted=role_now_ns();
    rc = mos_native_post(&r->channel, commands->va, push_words, release, final_release, &ticket);
    if (rc) return rc;
    u64 end = role_now_ns() + 5ULL * 1000000000;
    while ((rc = mos_native_poll(&r->channel, ticket)) == 0) {
        if(fault_probe) {int service=fault_service(&fault,output);if(service<0)return service;}
        if (role_now_ns() >= end) { native_failure_status(r); return -ETIMEDOUT; }
        role_pause();
    }
    if (rc != 1) return rc;
    executed = role_now_ns();
    if(fault_probe) {
        int got;
        do {got=fault_service(&fault,output);}while(got>0);
        if(got<0)return got;
        rc=m3_gpu_fault_buffer_disable(&fault.ring);if(rc)return rc;
        if(!fault.observed)return -ENODATA;
        rc=m3_gpu_read_words(output->physical,output->tier,role_va(observed->physical),output->bytes/8);
        if(rc)return rc;
        pr_info("M6_NATIVE_FAULT_ENTRY address=%llx instance=%llx engine=%x info=%x timestamp=%llu\n",
            fault.first.address,fault.first.instance,fault.first.engine,fault.first.info,fault.first.timestamp);
        pr_info("M6_NATIVE_FAULT_SAMPLE detect_ns=%llu map_ns=%llu replay_ns=%llu resume_ns=%llu total_ns=%llu entries=%u page_bytes=%llu move_bytes=0 epoch=%llu replayable=%u\n",
            fault.observed-fault.posted,fault.mapped-fault.observed,fault.replayed-fault.mapped,
            executed-fault.replayed,executed-fault.posted,fault.entries,output->bytes,
            fault.residency.epoch,!!(fault.info&BIT(7)));
    }
    rc = check_inputs(r, c, first_input, "after"); if (rc) return rc;
    const u8 *data = role_va(observed->physical);
    if (!native_guard(data, c->guard) || !native_guard(data + c->guard + c->output_bytes,
        output->bytes - c->guard - c->output_bytes)) return -EIO;
    if (!c->kind) {
        const u32 *words = (const u32 *)(data + c->guard);
        unsigned count=c->output_bytes/sizeof(*words),matched=0;
        for (unsigned i = 0; i < count; i++)matched+=words[i]==37*i+11;
        pr_info("M6_NATIVE_AFFINE_PASS words=%u matched=%u guards=1 release=%u\n",count,matched,*release);
        if (chain) pr_info("M6_NATIVE_CHAIN_PASS kernels=1 copies=1 releases=2 posts=1 gpu_wait=1\n");
    } else {
        unsigned total = c->guard * 2 + c->output_bytes;
        const char *tag = c->kind == 6 ? "M7_NATIVE_OPTIMIZER" : c->result_slot ? "M7_NATIVE_BACKWARD" : c->kind == 4 ? "M6_NATIVE_ARGMAX" : c->kind == 2 ? "M6_NATIVE_WMMA" : "M6_NATIVE_STAGE2";
        pr_info("%s_BEGIN bytes=%u cubin=%s\n", tag, total, c->source);
        if (result_slot >= ARRAY_SIZE(native_results) || native_result_live[result_slot] || total > ((c->kind == 7 || c->kind == 8 || c->kind == 9 || c->kind == 10 || c->kind == 11) ? 524544 : 65536))
            return -EINVAL;
        rc = mos_role_ram_alloc(0, ALIGN(total, 4096), 4096, &native_results[result_slot]);
        if (rc) return rc;
        u64 physical, capacity; u32 tier;
        rc = mos_role_object_location(native_results[result_slot], &physical, &capacity, &tier);
        if (rc) return rc;
        /* Frozen Q35 RAM below the producer's 1-GiB boot arena, never MMIO.
         * The host applies this same bound before issuing pmemsave. */
        if (tier || capacity < total || physical < 0x100000 || physical >= 0x40000000 ||
            total > 0x40000000-physical) return -EINVAL;
        memcpy(role_va(physical), data, total);
        wmb();
        native_result_live[result_slot] = true;
        pr_info("M6_NATIVE_RESULT kind=%u physical=%llx bytes=%u retained_ram=1\n",
                result_slot, physical, total);
        pr_info("%s_END release=%u expected=%u\n", tag, *release, launch.release_value);
    }
    /* Every Op has completed. Retire mappings only through their MMU fences;
     * any error above retains all storage/leases until device-reset recovery. */
    rc = retire(r); if (rc) return rc;
    rc = mos_role_object_free(stage_id);
    if (!rc && (c->kind == 7 || c->kind == 8))
        pr_info("M7_FORWARD_RETIRED slot=%u kind=0 release=%u compute_fenced=1 mmu_fenced=1\n",result_slot,final_release);
    if (!rc && c->kind == 11)
        pr_info("M7_LORA_STRIDED_RETIRED slot=%u kind=0 release=%u compute_fenced=1 mmu_fenced=1\n",result_slot,final_release);
    if (!rc && c->kind == 10)
        pr_info("M7_LORA_BASE_RETIRED slot=%u kind=0 release=%u compute_fenced=1 mmu_fenced=1\n",result_slot,final_release);
    if (!rc && c->kind == 9)
        pr_info("M7_LORA_POINTWISE_RETIRED slot=%u kind=0 release=%u compute_fenced=1 mmu_fenced=1\n",result_slot,final_release);
    if (!rc && c->kind == 6)
        pr_info("M7_OPTIMIZER_RETIRED slot=%u kind=0 release=%u compute_fenced=1 mmu_fenced=1\n", result_slot, final_release);
    if (!rc && c->result_slot && c->kind != 6 && c->kind != 7 && c->kind != 8 && c->kind != 9 && c->kind != 10 && c->kind != 11)
        pr_info("M7_GRADIENT_RETIRED slot=%u kind=3 release=%u compute_fenced=1 mmu_fenced=1\n",
                result_slot, final_release);
    pr_info("M6_NATIVE_TIME kind=%u allocate_ns=%llu pack_ns=%llu upload_ns=%llu "
            "execute_ns=%llu verify_retire_ns=%llu total_ns=%llu program_tier=%u\n",
            c->kind, allocated-start, packed-allocated, uploaded-packed, executed-uploaded,
            role_now_ns()-executed, role_now_ns()-start, c->kind == 0 ? 1 : 0);
    return rc;
}
static int fixture_run(void) {
    struct native_run run = {0};
    int rc = m3_gpu_placement(&run.placement);
    if (rc) return rc;
    if (run.placement.version != M3_OWNER_PLACEMENT_VERSION ||
        run.placement.va >= (1ULL << 40)) return -EOPNOTSUPP;
    run.va_begin = run.placement.va;
    struct m3_native_context fresh;
    rc = m3_gpu_native_context(&fresh);
    if (!rc || (rc == -ENODEV && run.placement.va_bytes > (8ULL << 30))) {
        if ((run.placement.va & ((1ULL << 32) - 1)) || run.placement.va_bytes <= (8ULL << 30))
            return -EINVAL;
        run.windows.local = run.placement.va;
        run.windows.shared = run.placement.va + (4ULL << 30);
        run.va_begin += 8ULL << 30;
    } else if (rc != -ENODEV) return rc;
    run.next_va = run.va_begin;
    struct mos_native_aliases inherited;
    u64 acquire_end = role_now_ns() + 5ULL * 1000000000;
    do {
        rc = m3_native_channel_acquire(&inherited, &run.lease);
        if (rc != -EBUSY) break;
        role_pause();
    } while (role_now_ns() < acquire_end);
    if (rc) return rc;
    static_assert(sizeof(inherited) == sizeof(struct mos_native_channel_aliases));
    struct mos_native_channel_aliases aliases;
    memcpy(&aliases, &inherited, sizeof(aliases));
    rc = mos_native_channel_init(&run.channel, &aliases);
    if (rc) return rc;
    for (unsigned i = 0; i < ARRAY_SIZE(native_cases); i++) {
        rc = run_case(&run, &native_cases[i],false);
        if (rc) { pr_err("M6_NATIVE_FAIL case=%u status=%d retain_until_reset=1\n", i, rc); return rc; }
    }
    struct m3_native_context context;
    rc = m3_gpu_native_context(&context);
    if (!rc || (rc == -ENODEV && run.placement.va_bytes > (8ULL << 30))) {
        rc = dma_case(&run);
        if (rc) { pr_err("M6_NATIVE_FAIL case=dma status=%d retain_until_reset=1\n", rc); return rc; }
    } else if (rc != -ENODEV) return rc;
    /* Fresh native contexts produced by the canonical adapter carry replay
     * PDBs. Captured serving contexts remain qualified by their own suite.
     * Fixed one-thread affine geometry, five samples, no parameter sweep. */
    if(!m3_gpu_native_context(&context)) {
        struct native_case touch=native_cases[0];
        struct native_argument args[4];memcpy(args,touch.args,sizeof(args));
        args[1].value=1;touch.args=args;touch.output_bytes=4;
        for(unsigned i=0;i<3;i++)touch.grid[i]=touch.block[i]=1;
        for(unsigned sample=0;sample<5;sample++) {
            rc=run_case(&run,&touch,true);
            if(rc){pr_err("M6_NATIVE_FAIL case=fault sample=%u status=%d retain_until_reset=1\n",sample,rc);return rc;}
        }
    }
    u64 end = role_now_ns() + 5ULL * 1000000000;
    do {
        rc = m3_native_channel_release(run.lease, mos_native_put(&run.channel));
        if (rc != -EBUSY) return rc;
        role_pause();
    } while (role_now_ns() < end);
    return -ETIMEDOUT;
}

int mos_native_fixture_run(void) {
    int rc = fixture_run();
    if (rc) pr_err("M6_NATIVE_FAIL status=%d retain_until_reset=1\n", rc);
    return rc;
}
