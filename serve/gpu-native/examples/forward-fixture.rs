// SPDX-License-Identifier: MIT
//! Host fixture binding of the production forward builder. No CUDA/runtime
//! implementation is linked: the existing stock guest executes emitted Ops.
use core::ffi::c_void;
use modelos_gpu_native::{ffi::ModelOp, model::ForwardImage};

/// # Safety
/// Same borrowed-input/unpublished-callback contract as the production ABI.
#[no_mangle]
pub unsafe extern "C" fn modelos_fixture_forward(
    forward: *const ForwardImage,
    last: *const u32,
    count: usize,
    context: *mut c_void,
    emit: Option<unsafe extern "C" fn(*mut c_void, *const ModelOp) -> i32>,
) -> i32 {
    unsafe {
        modelos_gpu_native::ffi::mos_native_model_forward_image(forward, last, count, context, emit)
    }
}

/// Isolated original attention component for the numerical diagnostic. It
/// reuses the actual factories and does not provide a second serving forward.
/// # Safety
/// Same borrowed/unpublished callback contract as modelos_fixture_forward.
#[no_mangle]
pub unsafe extern "C" fn modelos_fixture_triton_attention(
    forward: *const ForwardImage,
    layer: u32,
    maximum: u32,
    context: *mut c_void,
    callback: Option<unsafe extern "C" fn(*mut c_void, *const ModelOp) -> i32>,
) -> i32 {
    use modelos_gpu_native::{
        attention::{DecodeAttention, Metadata},
        extend::ExtendAttention,
        model::Role,
        Error,
    };
    if forward.is_null() || callback.is_none() || layer >= unsafe { (*forward).config.layer_count } || maximum == 0 || maximum > 8 {
        return -22;
    }
    let f = match unsafe { (&*forward).view() } {Ok(f)=>f,Err(_)=>return -22};
    let l = &f.layers[layer as usize];
    let emit = |role: Role, parameters: &[u8], grid, block, shared| -> Result<(), Error> {
        let mut record = ModelOp {
            kind: 0,
            role: role as u32,
            grid,
            block,
            shared,
            parameter_bytes: parameters.len() as u32,
            source: 0,
            destination: 0,
            copy_bytes: 0,
            reserved: 0,
            parameters: [0; 1064],
        };
        if parameters.len() > record.parameters.len() {
            return Err(Error::Bounds);
        }
        record.parameters[..parameters.len()].copy_from_slice(parameters);
        if unsafe { callback.unwrap()(context, &record) } != 0 {
            return Err(Error::Busy);
        }
        Ok(())
    };
    let result = (|| {
        if f.phase == 0 {
            let p = ExtendAttention {
                rows: f.rows,
                requests: f.outputs,
                max_extend: f.max_extend,
                new_kv_stride: (f.query_heads+2*f.kv_heads)*f.head_dim,
                query_heads:f.query_heads,kv_heads:f.kv_heads,head_dim:f.head_dim,
                q: f.qkv,
                new_k: f.qkv.checked_add(f.query_heads as u64*f.head_dim as u64*2).ok_or(Error::Bounds)?,
                new_v: f.qkv.checked_add((f.query_heads+f.kv_heads) as u64*f.head_dim as u64*2).ok_or(Error::Bounds)?,
                output: f.attention,
                k: l.k,
                v: l.v,
                qo: f.qo,
                indptr: f.indptr,
                indices: f.indices,
            }
            .build()?;
            emit(Role::Prefill, &p.parameters, p.grid, [256, 1, 1], 65536)?;
        } else if f.phase == 1 {
            let p = Metadata {
                rows: f.rows,
                max_sequences: f.max_sequences,
                device_cores: f.device_cores,
                reserved: 0,
                splits: f.splits,
                lengths: f.lengths,
                uneven: f.uneven,
                query_heads:f.query_heads,kv_heads:f.kv_heads,
            }
            .parameters_with_maximum(maximum)?;
            emit(
                Role::Metadata,
                &p,
                [1, 1, 1],
                [128, 1, 1],
                f.metadata_shared,
            )?;
            let a = DecodeAttention {
                rows: f.rows,
                reserved: 0,
                query_heads:f.query_heads,kv_heads:f.kv_heads,head_dim:f.head_dim,
                qkv: f.qkv,
                k: l.k,
                v: l.v,
                indptr: f.indptr,
                indices: f.indices,
                mid: f.mid,
                lse: f.lse,
                splits: f.splits,
                uneven: f.uneven,
                output: f.attention,
            };
            for (stage, role) in [(1, Role::Attention1), (2, Role::Attention2)] {
                let p = a.build(stage)?;
                let n = p.ranges[..p.count as usize]
                    .iter()
                    .map(|r| (r[0] + r[1]) as usize)
                    .max()
                    .ok_or(Error::Arguments)?;
                emit(role, &p.data[..n], p.grid, p.block, p.dynamic_shared)?;
            }
        } else {
            return Err(Error::Invalid);
        }
        Ok(())
    })();
    match result {
        Ok(()) => 0,
        Err(Error::Busy) => -16,
        Err(_) => -22,
    }
}

/// Isolated matrix alternatives from the production parameter factories.
/// This diagnostic ABI is linked only into the host example, never serving.
/// # Safety
/// Matrix addresses are borrowed live CUDA objects through every callback.
#[no_mangle]
pub unsafe extern "C" fn modelos_fixture_matrix(
    matrix: *const modelos_gpu_native::gemm::WmmaGemm,
    role: u32,
    context: *mut c_void,
    callback: Option<unsafe extern "C" fn(*mut c_void, *const ModelOp) -> i32>,
) -> i32 {
    use modelos_gpu_native::{gemm::WmmaVariant, tensor_gemm::{TensorMatrix, Variant}, Error};
    if matrix.is_null() || callback.is_none() { return -22; }
    let g = unsafe { &*matrix };
    let emit = |role, parameters: &[u8], grid, block, shared| -> Result<(), Error> {
        if parameters.len() > 1064 { return Err(Error::Bounds); }
        let mut op = ModelOp { kind: 0, role, grid, block, shared,
            parameter_bytes: parameters.len() as u32, source: 0, destination: 0,
            copy_bytes: 0, reserved: 0, parameters: [0; 1064] };
        op.parameters[..parameters.len()].copy_from_slice(parameters);
        if unsafe { callback.unwrap()(context, &op) } != 0 { return Err(Error::Busy); }
        Ok(())
    };
    let result = (|| {
        let wmma = match role {
            2 => Some(WmmaVariant::Tile16K128TwoStage),
            20 => Some(WmmaVariant::Tile32K128TwoStage),
            21 => Some(WmmaVariant::Tile32K64TwoStage),
            22 => Some(WmmaVariant::Tile16K128OneStage),
            _ => None,
        };
        if let Some(v) = wmma {
            let p = g.build_variant(v)?;
            emit(role, &p.parameters, p.grid, p.block, p.dynamic_shared)?;
        } else {
            let variant = match role {
                15 => Variant::Tile128x128K32FourStage,
                17 => Variant::Tile256x128K32ThreeStage,
                25 => Variant::Tile128x64K32SixStage,
                26 => Variant::Tile64x128K64ThreeStage,
                27 => Variant::Tile128x256K32ThreeStage,
                30 => Variant::Tile64x256K32FourStage,
                16 => Variant::Tile64x64K32TenStage,
                18 => Variant::Tile64x64K64SixStage,
                23 => Variant::Tile64x64K32SixStage,
                24 => Variant::Tile128x64K64ThreeStage,
                _ => return Err(Error::Unsupported),
            };
            let p = TensorMatrix { variant, rows: g.rows, columns: g.columns,
                inner: g.inner, splits: g.splits, input: g.input, weight: g.weight,
                source: g.source, output: g.output, semaphore: 0 }.build()?;
            emit(role, &p.parameters, p.grid, p.block, p.dynamic_shared)?;
        }
        if g.splits > 1 {
            let p = g.reduction()?;
            emit(10, &p.parameters, p.grid, [32,16,1], 0)?;
        }
        Ok(())
    })();
    match result { Ok(()) => 0, Err(Error::Busy) => -16, Err(_) => -22 }
}

/// Original helper factory for the isolated fused-QKV component comparison.
/// # Safety
/// Borrowed helper/CPU callback data only, matching the other host fixtures.
#[no_mangle]
pub unsafe extern "C" fn modelos_fixture_helper(
    helper: *const modelos_gpu_native::helpers::Helper,
    context: *mut c_void,
    callback: Option<unsafe extern "C" fn(*mut c_void,*const ModelOp)->i32>,
) -> i32 {
    if helper.is_null() || callback.is_none() {return -22;}
    let h=unsafe {&*helper};
    let role=match h.kind {2=>3,3=>4,4=>5,_=>return -22};
    let l=match h.build() {Ok(l)=>l,Err(_)=>return -22};
    let n=l.ranges[..l.count as usize].iter().map(|r|(r[0]+r[1]) as usize).max().unwrap_or(0);
    let mut op=ModelOp {kind:0,role,grid:l.grid,block:l.block,shared:l.dynamic_shared,
        parameter_bytes:n as u32,source:0,destination:0,copy_bytes:0,reserved:0,parameters:[0;1064]};
    op.parameters[..n].copy_from_slice(&l.data[..n]);
    if unsafe {callback.unwrap()(context,&op)}==0 {0} else {-16}
}
