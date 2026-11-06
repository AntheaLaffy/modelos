// SPDX-License-Identifier: MIT
// Deterministic BF16 row argmax: first index wins ties; first NaN wins.
// No calls, local storage, device runtime, captured parameters or reset counters.
.version 8.8
.target sm_120
.address_size 64

#define CHOOSE(v, i, b, j) { \
    .reg .pred %c<7>; \
    setp.nan.f32 %c0, v, v; \
    setp.nan.f32 %c1, b, b; \
    setp.lt.u32 %c2, i, j; \
    and.pred %c3, %c0, %c1; \
    and.pred %c3, %c3, %c2; \
    not.pred %c4, %c1; \
    and.pred %c4, %c4, %c0; \
    or.pred %c3, %c3, %c4; \
    not.pred %c4, %c0; \
    not.pred %c5, %c1; \
    and.pred %c4, %c4, %c5; \
    setp.gt.f32 %c5, v, b; \
    setp.eq.f32 %c6, v, b; \
    and.pred %c6, %c6, %c2; \
    or.pred %c5, %c5, %c6; \
    and.pred %c4, %c4, %c5; \
    or.pred %c3, %c3, %c4; \
    @%c3 mov.f32 b, v; \
    @%c3 mov.b32 j, i; \
}

.visible .entry modelos_argmax_bf16(
    .param .u64 input,
    .param .u64 output,
    .param .u32 rows,
    .param .u32 columns
)
.reqntid 256, 1, 1
{
    .reg .pred %p<4>;
    .reg .b32 %r<24>;
    .reg .b64 %rd<10>;
    .reg .f32 %f<4>;
    // Final ptxas linking places this after the CUDA ABI's reserved prefix.
    .shared .align 8 .b8 warp_best[64];
    mov.u32 %r0, %ctaid.x;
    ld.param.u32 %r1, [rows];
    setp.ge.u32 %p0, %r0, %r1;
    @%p0 ret;
    ld.param.u64 %rd0, [input];
    ld.param.u64 %rd1, [output];
    ld.param.u32 %r2, [columns];
    mov.u32 %r3, %tid.x;
    mul.wide.u32 %rd2, %r0, %r2;
    shl.b64 %rd2, %rd2, 1;
    add.u64 %rd0, %rd0, %rd2;
    mov.u32 %r4, %r3;
    mov.b32 %r5, 0xffffffff;
    mov.f32 %f0, 0fFF800000;
loop:
    setp.ge.u32 %p0, %r4, %r2;
    @%p0 bra reduced;
    mul.wide.u32 %rd3, %r4, 2;
    add.u64 %rd3, %rd0, %rd3;
    ld.global.u16 %r6, [%rd3];
    shl.b32 %r6, %r6, 16;
    mov.b32 %f1, %r6;
    CHOOSE(%f1, %r4, %f0, %r5)
    add.u32 %r4, %r4, 256;
    bra loop;
reduced:
    mov.u32 %r7, 16;
warp_loop:
    mov.b32 %r6, %f0;
    shfl.sync.bfly.b32 %r8, %r6, %r7, 31, 0xffffffff;
    shfl.sync.bfly.b32 %r9, %r5, %r7, 31, 0xffffffff;
    mov.b32 %f1, %r8;
    CHOOSE(%f1, %r9, %f0, %r5)
    shr.u32 %r7, %r7, 1;
    setp.ne.u32 %p0, %r7, 0;
    @%p0 bra warp_loop;
    and.b32 %r10, %r3, 31;
    shr.u32 %r11, %r3, 5;
    mov.u32 %r12, warp_best;
    shl.b32 %r13, %r11, 3;
    add.u32 %r13, %r12, %r13;
    mov.b32 %r6, %f0;
    setp.eq.u32 %p0, %r10, 0;
    @%p0 st.shared.v2.b32 [%r13], {%r6, %r5};
    bar.sync 0;
    setp.ne.u32 %p0, %r11, 0;
    @%p0 ret;
    mov.f32 %f0, 0fFF800000;
    mov.b32 %r5, 0xffffffff;
    shl.b32 %r13, %r10, 3;
    add.u32 %r13, %r12, %r13;
    setp.lt.u32 %p0, %r10, 8;
    @%p0 ld.shared.v2.b32 {%r6, %r5}, [%r13];
    @%p0 mov.b32 %f0, %r6;
    mov.u32 %r7, 16;
block_loop:
    mov.b32 %r6, %f0;
    shfl.sync.bfly.b32 %r8, %r6, %r7, 31, 0xffffffff;
    shfl.sync.bfly.b32 %r9, %r5, %r7, 31, 0xffffffff;
    mov.b32 %f1, %r8;
    CHOOSE(%f1, %r9, %f0, %r5)
    shr.u32 %r7, %r7, 1;
    setp.ne.u32 %p0, %r7, 0;
    @%p0 bra block_loop;
    setp.ne.u32 %p0, %r10, 0;
    @%p0 ret;
    cvt.u64.u32 %rd4, %r5;
    mul.wide.u32 %rd5, %r0, 8;
    add.u64 %rd5, %rd1, %rd5;
    st.global.u64 [%rd5], %rd4;
    ret;
}
