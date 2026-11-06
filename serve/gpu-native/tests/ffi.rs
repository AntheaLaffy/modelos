// SPDX-License-Identifier: MIT
use modelos_gpu_native::{
    ffi::{
        mos_native_prepare, mos_native_pushbuffer, mos_native_qmd, Argument, DriverWindows,
        Prepared,
    },
    launch::Launch,
    Cubin,
};
use std::mem::MaybeUninit;
#[test]
fn c_owner_bridge_uses_compiler_offsets_and_channel_windows() {
    let blob = std::fs::read("tests/open.cubin").unwrap();
    let mut image = vec![0; Cubin::parse(&blob).unwrap().image_bytes().unwrap()];
    let mut cb = [0u8; 4096];
    let mut prepared = MaybeUninit::<Prepared>::uninit();
    let ptr = 0x4000000u64.to_le_bytes();
    let count = 1739u32.to_le_bytes();
    let scale = 37u32.to_le_bytes();
    let bias = 11u32.to_le_bytes();
    let args: Vec<_> = [
        ptr.as_slice(),
        count.as_slice(),
        scale.as_slice(),
        bias.as_slice(),
    ]
    .into_iter()
    .map(|v| Argument {
        data: v.as_ptr(),
        bytes: v.len(),
    })
    .collect();
    let windows = DriverWindows {
        shared: 0x729400000000,
        local: 0x729300000000,
    };
    let name = b"native_affine";
    let status = unsafe {
        mos_native_prepare(
            blob.as_ptr(),
            blob.len(),
            name.as_ptr(),
            name.len(),
            0x5000000,
            image.as_mut_ptr(),
            image.len(),
            0x6000000,
            cb.as_mut_ptr(),
            cb.len(),
            args.as_ptr(),
            args.len(),
            &windows,
            prepared.as_mut_ptr(),
        )
    };
    assert_eq!(status, 0);
    let p = unsafe { prepared.assume_init() };
    assert_eq!(&cb[0x380..0x388], &ptr);
    assert_eq!(&cb[0x388..0x38c], &count);
    assert_eq!(&cb[0x38c..0x390], &scale);
    assert_eq!(&cb[0x390..0x394], &bias);
    assert_eq!(&cb[0x2f0..0x2f8], &windows.shared.to_le_bytes());
    assert_eq!(&cb[0x2f8..0x300], &windows.local.to_le_bytes());
    assert_eq!(p.constants[0].address, 0x6000000);
    assert_eq!(p.parameter_base, 0x380);
    let mut q = [0u32; 96];
    let mut push = [0u32; 8];
    let config = Launch {
        program: p.program,
        code_bytes: p.code_bytes,
        registers: p.registers,
        shared_bytes: p.shared_section_bytes,
        local_bytes: p.local_bytes,
        grid: [19, 1, 1],
        block: [96, 1, 1],
        constants: p.constants,
        release_address: 0x7000000,
        release_value: 73,
    };
    assert_eq!(
        unsafe { mos_native_qmd(&config, q.as_mut_ptr(), cb.as_mut_ptr(), cb.len()) },
        0
    );
    assert_eq!(
        unsafe { mos_native_pushbuffer(0x6100000, push.as_mut_ptr()) },
        0
    );
    assert_eq!(push[5], 0x61000);
    assert_eq!(unsafe { mos_native_pushbuffer(7, push.as_mut_ptr()) }, -22);
    assert_eq!(&cb[0x348..0x350], &0x6000380u64.to_le_bytes());
    assert_eq!(&cb[0x350..0x358], &0x6000394u64.to_le_bytes());
    assert_eq!(&cb[0x358..0x360], &[0; 8]);
    assert_eq!(&cb[0x360..0x364], &96u32.to_le_bytes());
    assert_eq!(&cb[0x370..0x374], &19u32.to_le_bytes());
}

#[test]
fn c_header_layout_matches_rust_abi() {
    use std::{
        io::Write,
        process::{Command, Stdio},
    };
    let source=format!("#include <stdint.h>\n#include <stddef.h>\ntypedef uint8_t u8; typedef uint32_t u32; typedef uint64_t u64;\n#include \"native.h\"\n_Static_assert(sizeof(struct mos_native_prepared)=={},\"prepared\");\n_Static_assert(sizeof(struct mos_native_launch)=={},\"launch\");\n_Static_assert(offsetof(struct mos_native_prepared,constants)=={},\"banks\");\n_Static_assert(offsetof(struct mos_native_launch,release_address)=={},\"release\");\n",std::mem::size_of::<Prepared>(),std::mem::size_of::<Launch>(),std::mem::offset_of!(Prepared,constants),std::mem::offset_of!(Launch,release_address));
    let source = source + &format!("_Static_assert(sizeof(struct mos_native_channel_aliases)=={},\"aliases\");\n_Static_assert(sizeof(struct mos_native_channel)=={},\"channel\");\n",std::mem::size_of::<modelos_gpu_native::channel::Aliases>(),std::mem::size_of::<modelos_gpu_native::channel::Channel>());
    let source = source
        + &format!(
            "_Static_assert(sizeof(struct mos_native_wmma)=={},\"wmma\");\n",
            std::mem::size_of::<modelos_gpu_native::gemm::WmmaGemm>()
        );
    let source = source + &format!(
        "_Static_assert(sizeof(struct mos_native_helper)=={},\"helper\");\n_Static_assert(sizeof(struct mos_native_helper_launch)=={},\"helper_launch\");\n_Static_assert(offsetof(struct mos_native_helper_launch,grid)=={},\"helper_grid\");\n",
        std::mem::size_of::<modelos_gpu_native::helpers::Helper>(),
        std::mem::size_of::<modelos_gpu_native::helpers::HelperLaunch>(),
        std::mem::offset_of!(modelos_gpu_native::helpers::HelperLaunch,grid));
    let source = source + &format!(
        "_Static_assert(sizeof(struct mos_native_attention)=={},\"attention\");\n_Static_assert(sizeof(struct mos_native_attention_launch)=={},\"attention_launch\");\n_Static_assert(sizeof(struct mos_native_metadata)=={},\"metadata\");\n",
        std::mem::size_of::<modelos_gpu_native::attention::DecodeAttention>(),
        std::mem::size_of::<modelos_gpu_native::attention::AttentionLaunch>(),
        std::mem::size_of::<modelos_gpu_native::attention::Metadata>());
    let source=source+&format!(
        "_Static_assert(sizeof(struct mos_native_tensor)=={},\"tensor\");\n_Static_assert(sizeof(struct mos_native_tensor_launch)=={},\"tensor_launch\");\n",
        std::mem::size_of::<modelos_gpu_native::tensor::TensorKernel>(),
        std::mem::size_of::<modelos_gpu_native::tensor::TensorLaunch>());
    let source=source+&format!(
        "_Static_assert(sizeof(struct mos_native_copy)=={},\"copy\");\n_Static_assert(sizeof(struct mos_native_copy_launch)=={},\"copy_launch\");\n_Static_assert(offsetof(struct mos_native_copy_launch,bytes)=={},\"copy_extent\");\n",
        std::mem::size_of::<modelos_gpu_native::copy::CounterCopy>(),
        std::mem::size_of::<modelos_gpu_native::copy::CopyLaunch>(),
        std::mem::offset_of!(modelos_gpu_native::copy::CopyLaunch,bytes));
    let mut child = Command::new("cc")
        .args([
            "-std=c11",
            "-fsyntax-only",
            "-x",
            "c",
            "-I",
            env!("CARGO_MANIFEST_DIR"),
            "-",
        ])
        .stdin(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(source.as_bytes())
        .unwrap();
    assert!(child.wait().unwrap().success());
}

#[test]
fn c_channel_exports_use_the_same_completion_state() {
    use modelos_gpu_native::{
        channel::{Aliases, Channel},
        ffi::{
            mos_native_channel_init, mos_native_poll, mos_native_post, mos_native_put,
            mos_native_requirements,
        },
    };
    let blob = std::fs::read("tests/open.cubin").unwrap();
    let name = b"native_affine";
    let mut meta = MaybeUninit::<Prepared>::uninit();
    assert_eq!(
        unsafe {
            mos_native_requirements(
                blob.as_ptr(),
                blob.len(),
                name.as_ptr(),
                name.len(),
                meta.as_mut_ptr(),
            )
        },
        0
    );
    assert_eq!(
        unsafe { meta.assume_init() }.image_bytes,
        Cubin::parse(&blob).unwrap().image_bytes().unwrap()
    );
    let (mut fifo, mut userd, mut doorbell) = ([0u64; 8], [0u32; 64], [0u32; 64]);
    let aliases = Aliases {
        fifo: fifo.as_mut_ptr(),
        entries: 8,
        userd: userd.as_mut_ptr(),
        userd_bytes: 256,
        doorbell: doorbell.as_mut_ptr(),
        doorbell_bytes: 256,
        token: 5,
    };
    let mut state = MaybeUninit::<Channel>::uninit();
    assert_eq!(
        unsafe { mos_native_channel_init(state.as_mut_ptr(), &aliases) },
        0
    );
    let mut state = unsafe { state.assume_init() };
    let mut release = 0;
    let mut ticket = 0;
    assert_eq!(
        unsafe { mos_native_post(&mut state, 0x4008000, 8, &mut release, 73, &mut ticket) },
        0
    );
    assert_eq!(unsafe { mos_native_poll(&mut state, ticket) }, 0);
    assert_eq!(unsafe { mos_native_put(&state) }, 1);
    release = 73;
    std::hint::black_box(&mut release);
    assert_eq!(unsafe { mos_native_poll(&mut state, ticket) }, 1);
    assert_eq!(unsafe { mos_native_poll(&mut state, ticket) }, -22);
}
