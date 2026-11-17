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

template<int M,int N,int K,bool SwapAB> struct Original {
using Tile = cute::Shape<cute::Int<M>,cute::Int<N>,cute::Int<K>>;
using OutputLayout = std::conditional_t<SwapAB,cutlass::layout::ColumnMajor,cutlass::layout::RowMajor>;
using Cluster = cute::Shape<cute::_1,cute::_1,cute::_1>;
using Output = cutlass::bfloat16_t;
using Epilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
    cutlass::arch::Sm120, cutlass::arch::OpClassTensorOp, Tile, Cluster,
    cutlass::epilogue::collective::EpilogueTileAuto, float, float,
    void, OutputLayout, 8, Output, OutputLayout, 8,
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
};

template<class T,class Sink> void leaves(T const& value,Sink& emit) {
    if constexpr(cute::is_static<T>::value) {return;}
    else if constexpr(std::is_arithmetic_v<T> || std::is_enum_v<T>) {emit(&value,sizeof(value));}
    else if constexpr(cute::is_scaled_basis<T>::value) {leaves(value.value(),emit);}
    else if constexpr(cute::is_tuple<T>::value) {
        cute::for_each(cute::make_seq<cute::tuple_size<T>::value>{},[&](auto i){leaves(cute::get<decltype(i)::value>(value),emit);});
    } else {static_assert(sizeof(T)==0,"Unhandled original dynamic CUTE field");}
}

template<int M,int N,int K,bool SwapAB> void observe() {
    using Kernel = typename Original<M,N,K,SwapAB>::Kernel;
    using Params = typename Kernel::Params;
    Params params{};
    auto field = [&](char const* name, void const* address, size_t bytes) {
        auto offset = static_cast<unsigned char const*>(address)-reinterpret_cast<unsigned char const*>(&params);
        std::printf(",\"%s\":{\"offset\":%zu,\"bytes\":%zu}",name,size_t(offset),bytes);
    };
    std::printf("{\"tile\":[%d,%d,%d],\"swap_ab\":%s,\"parameter_bytes\":%zu,\"alignment\":%zu,\"shared_bytes\":%d,\"stages\":%d",
                M,N,K,SwapAB?"true":"false",sizeof(params),alignof(Params),Kernel::SharedStorageSize,Kernel::DispatchPolicy::Stages);
#define FIELD(member) field(#member,&params.member,sizeof(params.member))
    FIELD(mode); FIELD(problem_shape); FIELD(mainloop); FIELD(epilogue); FIELD(hw_info); FIELD(scheduler); FIELD(workspace);
    FIELD(mainloop.tma_load_a); FIELD(mainloop.tma_load_b);
    FIELD(mainloop.tma_load_sfa); FIELD(mainloop.tma_load_sfb);
    FIELD(mainloop.layout_SFA); FIELD(mainloop.layout_SFB);
    FIELD(mainloop.tma_transaction_bytes); FIELD(mainloop.tma_transaction_bytes_mk); FIELD(mainloop.tma_transaction_bytes_nk);
    FIELD(epilogue.thread.op_0.scalars); FIELD(epilogue.thread.op_0.scalar_ptrs); FIELD(epilogue.thread.op_0.dScalar);
    FIELD(epilogue.thread.op_2.op_0.scalars); FIELD(epilogue.thread.op_2.op_0.scalar_ptrs); FIELD(epilogue.thread.op_2.op_0.dScalar);
    FIELD(scheduler.divmod_cluster_shape_major_.divisor); FIELD(scheduler.divmod_cluster_shape_major_.shift_right);
    FIELD(scheduler.divmod_cluster_shape_minor_.divisor); FIELD(scheduler.divmod_cluster_shape_minor_.shift_right);
    FIELD(scheduler.divmod_batch_.divisor); FIELD(scheduler.divmod_batch_.multiplier); FIELD(scheduler.divmod_batch_.shift_right); FIELD(scheduler.divmod_batch_.round_up);
    FIELD(scheduler.divmod_cluster_blk_major_.divisor); FIELD(scheduler.divmod_cluster_blk_major_.multiplier); FIELD(scheduler.divmod_cluster_blk_major_.shift_right); FIELD(scheduler.divmod_cluster_blk_major_.round_up);
    FIELD(scheduler.blocks_per_problem_); FIELD(scheduler.log_swizzle_size_); FIELD(scheduler.raster_order_);
    FIELD(scheduler.problem_tiles_m_); FIELD(scheduler.problem_tiles_n_); FIELD(scheduler.problem_tiles_l_); FIELD(scheduler.cluster_shape_m_); FIELD(scheduler.cluster_shape_n_);
    FIELD(hw_info.device_id); FIELD(hw_info.sm_count); FIELD(hw_info.max_active_clusters);
    FIELD(hw_info.cluster_shape.x); FIELD(hw_info.cluster_shape.y); FIELD(hw_info.cluster_shape.z);
    FIELD(hw_info.cluster_shape_fallback.x); FIELD(hw_info.cluster_shape_fallback.y); FIELD(hw_info.cluster_shape_fallback.z);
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
    std::printf(",\"dynamic_fields\":[");
    int count=0;
    auto leaf=[&](void const* address,size_t bytes){
        auto offset=static_cast<unsigned char const*>(address)-reinterpret_cast<unsigned char const*>(&params);
        std::printf("%s{\"offset\":%zu,\"bytes\":%zu}",count++?",":"",size_t(offset),bytes);
    };
    leaves(params.mainloop.tma_load_a.aux_params_.g_stride_,leaf);
    leaves(params.mainloop.tma_load_b.aux_params_.g_stride_,leaf);
    leaves(params.mainloop.tma_load_sfa.aux_params_.g_stride_,leaf);
    leaves(params.mainloop.tma_load_sfb.aux_params_.g_stride_,leaf);
    leaves(params.epilogue.tma_store_d.aux_params_.g_stride_,leaf);
    leaves(params.mainloop.layout_SFA.shape(),leaf);leaves(params.mainloop.layout_SFA.stride(),leaf);
    leaves(params.mainloop.layout_SFB.shape(),leaf);leaves(params.mainloop.layout_SFB.stride(),leaf);
    std::printf("]}");
}
int main() {
    std::printf("{\"format\":\"modelos-blockscaled-layouts-v1\",\"layouts\":[");
    observe<128,32,128,true>();std::printf(",");
    observe<128,32,256,true>();std::printf(",");
    observe<128,128,256,false>();std::puts("]}");
}
