/* SPDX-License-Identifier: MIT */
#include "platform.h"
#include "../../serve/hw/m3/runtime.h"
#include "objects.h"
#include "training.h"
#include "../../serve/offload/program-image.h"
#include "../../serve/offload/data-image.h"
#include "../../serve/offload/mailbox.h"
#include "../../serve/offload/window.h"
#include "../../serve/offload/graph.h"
#include "../../serve/offload/expert-input.h"
#include "../../serve/offload/expert-set.h"
#include "../../serve/offload/ple-input.h"
#include "../../serve/core/strata-ple.h"
/* Immutable CPU export of an explicitly requested training step. The
 * production owner retains it through guest exit for the job collector. */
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
        if(!program->output_bytes)continue;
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
/* Ring-zero programs use these public core entrypoints. Preserve their
 * references in the final Image as well as in the partial Rust archive. */
static const void *const instance_api[] __attribute__((used,retain)) = {
    (const void *)mos_ack_for,
    (const void *)mos_activate_for,
    (const void *)mos_admit_for,
    (const void *)mos_advance_for,
    (const void *)mos_cancel_for,
    (const void *)mos_in_flight_for,
    (const void *)mos_instance_create,
    (const void *)mos_instance_default,
    (const void *)mos_instance_destroy,
    (const void *)mos_instance_next,
    (const void *)mos_park_for,
    (const void *)mos_placement_poll_for,
    (const void *)mos_poll_for,
    (const void *)mos_quiesce_for,
    (const void *)mos_reload_for,
    (const void *)mos_stats_for,
    (const void *)mos_stop_for,
    (const void *)mos_submit_for,
    (const void *)mos_offload_coordinator_post,
    (const void *)mos_offload_coordinator_poll,
    (const void *)mos_strata_window_start,
    (const void *)mos_strata_window_poll,
    (const void *)mos_strata_window_retire,
    (const void *)mos_strata_tier_slots,
    (const void *)mos_strata_graph_start,
    (const void *)mos_strata_graph_poll,
    (const void *)mos_strata_graph_retire,
    (const void *)mos_strata_graph_qmds,
    (const void *)mos_strata_graph_push,
    (const void *)mos_strata_graph_tail,
    (const void *)mos_strata_frame_prepare,
    (const void *)mos_strata_frame_prepare_counters,
    (const void *)mos_strata_tokens_stage,
    (const void *)mos_strata_rows_stage,
    (const void *)mos_strata_commit_stage,
    (const void *)mos_role_gpu_va_acquire_at,
    (const void *)mos_data_input_start,
    (const void *)mos_data_input_poll,
    (const void *)mos_data_input_retire,
    (const void *)mos_data_image_start,
    (const void *)mos_data_image_poll,
    (const void *)mos_data_image_view,
    (const void *)mos_data_image_retire,
    (const void *)mos_program_image_start,
    (const void *)mos_program_image_poll,
    (const void *)mos_program_image_retire,
    (const void *)mos_expert_input_start,
    (const void *)mos_expert_input_poll,
    (const void *)mos_expert_input_retire,
    (const void *)mos_expert_set_bind,
    (const void *)mos_expert_set_post,
    (const void *)mos_expert_set_poll,
    (const void *)mos_expert_set_acquire,
    (const void *)mos_expert_set_get,
    (const void *)mos_expert_set_put,
    (const void *)mos_expert_set_clear,
    (const void *)mos_ple_input_start,
    (const void *)mos_ple_input_poll,
    (const void *)mos_ple_input_retire,
};
int modelos_serve_prepare(void);
int modelos_serve_worker(unsigned);
bool role_has_gpu;
/* The suite selects a spin control in the same Image through QEMU fw_cfg.
 * It works with either firmware or direct boot; no production boot option. */
static void test_select(u16 key) { asm volatile("outw %0,%1"::"a"(key),"Nd"((u16)0x510)); }
static u32 test_read(unsigned bytes) {
    u32 value=0;
    while(bytes--)value=(value<<8)|role_in(0x511);
    return value;
}
static void idle_test_control(void) {
    test_select(0);
    if(test_read(4)!=0x51454d55)return; /* QEMU */
    test_select(0x19);
    u32 files=test_read(4);
    if(files>256)return;
    for(unsigned i=0;i<files;i++){
        u32 bytes=test_read(4);
        u16 key=test_read(2);
        test_read(2);
        char name[56];
        for(unsigned j=0;j<sizeof(name);j++)name[j]=role_in(0x511);
        if(memcmp(name,"opt/modelos/idle-test",sizeof("opt/modelos/idle-test")))continue;
        test_select(key);
        unsigned mode=test_read(1);
        if(bytes!=1||(mode!='1'&&mode!='2'))role_panic("ROLE_IDLE_TEST_INVALID\n");
        extern bool role_idle_test,role_idle_test_spin;
        role_idle_test=true;role_idle_test_spin=mode=='2';
        pr_info("ROLE_IDLE_MODE spin=%u vector=0xf1\n",role_idle_test_spin);
        return;
    }
}
void __noreturn role_service(void) {
    idle_test_control();
    u64 start = role_now_ns(), stage = start, end;
    for (u32 bdf = 0; bdf < 65536; bdf++)
        if (role_cfg_read(bdf, 0) == 0x2b8510deU) {
            role_has_gpu = true;
            break;
        }
    role_memory_init();
    int rc = role_gpu_image_load();
    if (rc)
        role_panic("ROLE_GPU_IMAGE_ERROR %d\n", rc);
    end = role_now_ns();
    pr_info("ROLE_STARTUP phase=image_metadata elapsed_ns=%llu total_ns=%llu\n", end-stage, end-start);
    stage = end;
    rc = role_has_gpu ? m3_role_boot() : 0;
    if (rc)
        role_panic("ROLE_GPU_BOOT_ERROR %d\n", rc);
    end = role_now_ns();
    pr_info("ROLE_STARTUP phase=gpu_boot_restore elapsed_ns=%llu total_ns=%llu\n", end-stage, end-start);
    stage = end;
    if ((rc = role_offload_source_prepare()))
        role_panic("ROLE_OFFLOAD_SOURCE_ERROR %d\n", rc);
    struct m3_native_context native;
    if (role_has_gpu && !m3_gpu_native_context(&native)) {
        /* Component-only inputs must never enter serving. The canonical Image
         * contains semantic inputs for the source-defined whole-model engine. */
        pr_info("ROLE_NATIVE_COMPONENTS_READY full_step=0\n");
        int present=mos_native_model_input_present();
        if(present<0)role_panic("ROLE_NATIVE_MODEL_INPUT_ERROR %d\n",present);
        if(!present)role_panic("ROLE_NATIVE_MODEL_ENGINE_REQUIRED\n");
    }
    end = role_now_ns();
    pr_info("ROLE_STARTUP phase=native_acceptance elapsed_ns=%llu total_ns=%llu\n", end-stage, end-start);
    stage = end;
    rc = modelos_serve_prepare();
    if (rc)
        role_panic("ROLE_GPU_OWNER_ERROR %d\n", rc);
    end = role_now_ns();
    pr_info("ROLE_STARTUP phase=text_owner elapsed_ns=%llu total_ns=%llu\n", end-stage, end-start);
    modelos_serve_worker(0);
    role_panic("ROLE_GPU_OWNER_RETURN\n");
}
/* MSI-X only wakes the owner. Protocol/completion handling remains polled. */
int role_gpu_msix(struct pci_dev *p) {
    unsigned cap = pci_find_capability(p, 17);
    if (!cap)
        return -ENOTSUPP;
    u32 control = role_cfg_read(p->bdf, cap), table = role_cfg_read(p->bdf, cap + 4),
        n = ((control >> 16) & 2047) + 1;
    if (n > 32)
        return -EINVAL;
    volatile u32 *entries = role_pci_iomap_range(p, table & 7, table & ~7U, n * 16);
    if (!entries)
        return -EINVAL;
    u32 address = 0xfee00000 | ((*(volatile u32 *)role_va(0xfee00020) >> 24) << 12);
    for (unsigned i = 0; i < n; i++) {
        volatile u32 *e = entries + 4 * i;
        e[3] = 1;
        e[0] = address;
        e[1] = 0;
        e[2] = 0xf1;
        e[3] = 0;
    }
    asm volatile("mfence" ::: "memory");
    role_cfg_write(p->bdf, cap, (control | 0x80000000U) & ~0x40000000U);
    pci_intx(p, 0);
    pr_info("ROLE_GPU_MSIX vectors=%u wake_only=1\n", n);
    return 0;
}
