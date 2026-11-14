#!/usr/bin/env bash
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
out=${1:?runtime output directory}
repo=$(cd "$src/../.." && pwd)
source "$repo/tools/paths.sh"
toolchain=$(mos_path toolchain)
mkdir -p "$out"
export CARGO_TARGET_DIR="$out/target" RUSTC_BOOTSTRAP=1
export RUSTFLAGS='-Zunstable-options -Zplt=yes -Cforce-unwind-tables=no -Cpanic=immediate-abort -Crelocation-model=static -Ccode-model=kernel -Cno-redzone=yes -Cjump-tables=no -Cforce-frame-pointers=yes'
cargo build --release --target=x86_64-unknown-none -Zbuild-std=core --manifest-path="$src/Cargo.toml"
roots=(mos_role_sort_u32 mos_role_high_ram_probe mos_role_dma_alloc mos_role_dma_free mos_role_enable_fpu
       mos_role_memory_add_ram mos_role_memory_import mos_role_memory_free_bytes mos_role_memory_free_vram_bytes mos_role_memory_aligned_ram_bytes mos_role_memory_largest_ram_bytes mos_role_memory_largest_vram_bytes
       mos_role_move_begin mos_role_move_finish mos_role_memory_add_vram
       mos_role_gpu_va_acquire mos_role_gpu_va_acquire_at mos_role_gpu_image_domain mos_role_gpu_va_release
       mos_role_gpu_init mos_role_vram_alloc mos_role_ram_alloc mos_role_object_free mos_role_gpu_map
       mos_offload_capacity mos_offload_bind mos_offload_workers mos_offload_tasks
       mos_offload_stop mos_offload_stopped
       mos_offload_coordinator_post mos_offload_coordinator_poll
       mos_offload_rows_post mos_offload_rows_poll
       mos_offload_image_bind mos_offload_image_bind_view mos_offload_image_reserve mos_offload_image_reserve_typed mos_offload_image_reserve_into mos_offload_image_load
       mos_offload_image_load_cpu mos_offload_image_target mos_offload_image_location mos_offload_image_release mos_offload_image_unbind mos_offload_image_unbind_view
       mos_offload_image_post mos_offload_image_post_cpu mos_offload_image_poll mos_offload_image_acquire mos_offload_image_put
       mos_role_gpu_unmap mos_role_gpu_poll mos_role_gpu_mapping_granule mos_role_memory_contains mos_role_object_location mos_role_object_stats
       mos_role_gpu_move_post mos_role_gpu_move_copy mos_role_gpu_move_commit
       mos_role_wait_word)
roots+=(mos_role_training_bind mos_role_training_release)
roots+=(mos_ce_linear_start mos_ce_linear_poll mos_ce_linear_cancel mos_ce_transfer_acquire mos_ce_transfer_start mos_ce_transfer_poll mos_ce_transfer_cancel mos_ce_transfer_release)
roots+=(mos_strata_window_start mos_strata_window_poll mos_strata_window_retire
        mos_strata_graph_start mos_strata_graph_poll mos_strata_graph_retire)
roots+=(mos_commit_initialize mos_commit_clone mos_commit_batch)
roots+=(mos_checkpoint_running_plan mos_checkpoint_q8_plan mos_checkpoint_state_plan
        mos_checkpoint_copy_start mos_checkpoint_copy_poll mos_checkpoint_copy_cancel
        mos_checkpoint_image_copy_start mos_checkpoint_image_copy_poll mos_checkpoint_image_copy_cancel)
roots+=(mos_native_requirements mos_native_prepare mos_native_qmd mos_native_pushbuffer
        mos_native_vllm8b_arena_bytes_v1 mos_native_vllm8b_arena_align_v1 mos_native_vllm8b_compose_step_v2
        mos_native_vllm8b_prepare_metadata_v1 mos_native_vllm8b_bind_metadata_v1
        mos_native_vllm8b_resolve_call_v2
        mos_native_module_bytes mos_native_function_offset mos_native_load mos_native_bind
        mos_native_entry_template mos_native_rebind mos_native_model_forward_image mos_native_model_lora_forward_image mos_native_model_lora_tape_forward_image mos_native_training_loss_gradient mos_native_training_head_gradient mos_native_training_norm_gradient mos_native_training_down_gradient mos_native_training_silu_gradient mos_native_training_gate_up_gradient
        mos_native_channel_init mos_native_post mos_native_poll mos_native_put mos_native_release_word
        mos_native_wmma_parameters mos_native_splitk_parameters mos_native_helper_parameters
        mos_native_attention_parameters mos_native_metadata_parameters mos_native_tensor_parameters
        mos_native_copy_parameters mos_native_dma_pushbuffer mos_native_dma_batch_pushbuffer mos_native_dma_batch_pipelined_pushbuffer mos_native_pushbuffer_with_windows
        mos_native_argmax_parameters mos_native_acquire_pushbuffer mos_native_acquire_external_pushbuffer
        mos_native_timestamp_pushbuffer mos_native_secondary_release mos_native_program_append mos_native_program_root mos_native_wait_chain_ranked
        mos_native_qmd_with_local mos_native_local_requirements mos_native_local_pushbuffer mos_native_chain_qmd mos_native_qmd_reuse)
flags=()
for root in "${roots[@]}"; do flags+=(-u "$root"); done
${LD_LLD:-$toolchain/usr/lib/llvm-19/bin/ld.lld} -r --gc-sections "${flags[@]}" "$out/target/x86_64-unknown-none/release/libmodelos_role_runtime.a" -o "$out/role-runtime.o"
# Rust implementation symbols are private to this partial link. In particular,
# independently linked core/net archives may retain the same compiler-builtins
# helper. Keep the default-visibility C ABI global without exporting helpers.
${LLVM_OBJCOPY:-$toolchain/usr/bin/llvm-objcopy-19} --localize-hidden "$out/role-runtime.o"
