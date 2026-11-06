// SPDX-License-Identifier: MIT
//! Host fixture binding of the production forward builder. No CUDA/runtime
//! implementation is linked: the existing stock guest executes emitted Ops.
use core::ffi::c_void;
use modelos_gpu_native::{ffi::ModelOp, model::Forward};

/// # Safety
/// Same borrowed-input/unpublished-callback contract as the production ABI.
#[no_mangle]
pub unsafe extern "C" fn modelos_fixture_forward(
    forward: *const Forward,
    last: *const u32,
    count: usize,
    context: *mut c_void,
    emit: Option<unsafe extern "C" fn(*mut c_void, *const ModelOp) -> i32>,
) -> i32 {
    unsafe {
        modelos_gpu_native::ffi::mos_native_model_forward(forward, last, count, context, emit)
    }
}

/// Isolated original attention component for the numerical diagnostic. It
/// reuses the actual factories and does not provide a second serving forward.
/// # Safety
/// Same borrowed/unpublished callback contract as modelos_fixture_forward.
#[no_mangle]
pub unsafe extern "C" fn modelos_fixture_triton_attention(
    forward: *const Forward,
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
    if forward.is_null() || callback.is_none() || layer >= 28 || maximum == 0 || maximum > 8 {
        return -22;
    }
    let f = unsafe { &*forward };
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
                new_kv_stride: 4096,
                q: f.qkv,
                new_k: f.qkv.checked_add(4096).ok_or(Error::Bounds)?,
                new_v: f.qkv.checked_add(6144).ok_or(Error::Bounds)?,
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
