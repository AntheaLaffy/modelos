// SPDX-License-Identifier: MIT
// Host-only ABI observation over the installed CUTLASS type definitions.
// The type choices follow FlashInfer's fp4_gemm_template_sm120.h. There is
// no device function, kernel body, CUDA initialization or launch in this tool.
#include <cstdio>
#include <cstdint>
#include <type_traits>
#include <cutlass/cutlass.h>
#include <cutlass/epilogue/collective/collective_builder.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>
#include <cutlass/gemm/kernel/gemm_universal.hpp>
#include <cutlass/gemm/kernel/tile_scheduler.hpp>

using Tile = cute::Shape<cute::_128,cute::_128,cute::_256>;
using Cluster = cute::Shape<cute::_1,cute::_1,cute::_1>;
using Output = cutlass::bfloat16_t;
using Epilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
    cutlass::arch::Sm120, cutlass::arch::OpClassTensorOp, Tile, Cluster,
    cutlass::epilogue::collective::EpilogueTileAuto, float, float,
    void, cutlass::layout::ColumnMajor, 8, Output, cutlass::layout::ColumnMajor, 8,
    cutlass::epilogue::TmaWarpSpecialized,
    cutlass::epilogue::fusion::LinearCombination<Output,float,void,float>>::CollectiveOp;
using Input = cutlass::nv_float4_t<cutlass::float_e2m1_t>;
using Mainloop = typename cutlass::gemm::collective::CollectiveBuilder<
    cutlass::arch::Sm120, cutlass::arch::OpClassBlockScaledTensorOp,
    Input, cutlass::layout::RowMajor, 32, Input, cutlass::layout::ColumnMajor, 32,
    float, Tile, Cluster,
    cutlass::gemm::collective::StageCountAutoCarveout<sizeof(typename Epilogue::SharedStorage)>,
    cutlass::gemm::KernelTmaWarpSpecializedCooperative>::CollectiveOp;
using Kernel = cutlass::gemm::kernel::GemmUniversal<cute::Shape<int,int,int,int>,
    Mainloop,Epilogue,cutlass::gemm::StaticPersistentScheduler>;
using Params = typename Kernel::Params;

int main() {
    Params params{};
    auto field = [&](char const* name, void const* address, size_t bytes) {
        auto offset = static_cast<unsigned char const*>(address)-reinterpret_cast<unsigned char const*>(&params);
        std::printf(",\"%s\":{\"offset\":%zu,\"bytes\":%zu}",name,size_t(offset),bytes);
    };
    std::printf("{\"format\":\"modelos-blockscaled-layout-v1\",\"parameter_bytes\":%zu,\"alignment\":%zu,\"shared_bytes\":%d",
                sizeof(params),alignof(Params),Kernel::SharedStorageSize);
#define FIELD(member) field(#member,&params.member,sizeof(params.member))
    FIELD(mode); FIELD(problem_shape); FIELD(mainloop); FIELD(epilogue); FIELD(hw_info); FIELD(scheduler); FIELD(workspace);
    FIELD(mainloop.tma_load_a); FIELD(mainloop.tma_load_b);
    FIELD(mainloop.tma_load_sfa); FIELD(mainloop.tma_load_sfb);
    FIELD(mainloop.layout_SFA); FIELD(mainloop.layout_SFB);
    FIELD(mainloop.tma_transaction_bytes); FIELD(mainloop.tma_transaction_bytes_mk); FIELD(mainloop.tma_transaction_bytes_nk);
    FIELD(epilogue.thread.op_0.scalars); FIELD(epilogue.thread.op_0.scalar_ptrs); FIELD(epilogue.thread.op_0.dScalar);
    FIELD(epilogue.thread.op_2.op_0.scalars); FIELD(epilogue.thread.op_2.op_0.scalar_ptrs); FIELD(epilogue.thread.op_2.op_0.dScalar);
    FIELD(epilogue.thread); FIELD(epilogue.tma_load_c); FIELD(epilogue.tma_store_d); FIELD(epilogue.tma_transaction_bytes);
#undef FIELD
    field("problem_m",&cute::get<0>(params.problem_shape),sizeof(cute::get<0>(params.problem_shape)));
    field("problem_n",&cute::get<1>(params.problem_shape),sizeof(cute::get<1>(params.problem_shape)));
    field("problem_k",&cute::get<2>(params.problem_shape),sizeof(cute::get<2>(params.problem_shape)));
    field("problem_l",&cute::get<3>(params.problem_shape),sizeof(cute::get<3>(params.problem_shape)));
    field("descriptor_a",params.mainloop.tma_load_a.get_tma_descriptor(),sizeof(*params.mainloop.tma_load_a.get_tma_descriptor()));
    field("descriptor_b",params.mainloop.tma_load_b.get_tma_descriptor(),sizeof(*params.mainloop.tma_load_b.get_tma_descriptor()));
    field("descriptor_sfa",params.mainloop.tma_load_sfa.get_tma_descriptor(),sizeof(*params.mainloop.tma_load_sfa.get_tma_descriptor()));
    field("descriptor_sfb",params.mainloop.tma_load_sfb.get_tma_descriptor(),sizeof(*params.mainloop.tma_load_sfb.get_tma_descriptor()));
    field("descriptor_d",params.epilogue.tma_store_d.get_tma_descriptor(),sizeof(*params.epilogue.tma_store_d.get_tma_descriptor()));
    std::puts("}");
}
