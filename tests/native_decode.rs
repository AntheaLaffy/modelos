// SPDX-License-Identifier: MIT
//! Header/directory-only host decoder of the sole public Image implementation.
use modelos_core::image::NativeHeader;
use modelos_models::qwen3;
use std::{
    fs::File,
    io::{Read, Seek, SeekFrom},
};
fn decode() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let path = args.next().ok_or("missing Image")?;
    let mut f = File::open(path)?;
    let size = f.metadata()?.len();
    let mut page = [0; 4096];
    f.read_exact(&mut page)?;
    let header = NativeHeader::parse(&page, size).map_err(|_| "invalid header")?;
    let span = header.directory();
    let mut data = vec![0; span.bytes as usize];
    f.seek(SeekFrom::Start(span.offset))?;
    f.read_exact(&mut data)?;
    let directory = header.bind(&data).map_err(|_| "invalid directory")?;
    if args.next().as_deref() == Some("--qwen") {
        qwen3::validate(&directory).map_err(|_| "invalid Qwen tensors")?;
    }
    let h = directory.metadata();
    println!(
        "{} {} {} {} {}",
        h.family, h.layers, h.hidden, h.batch, h.tensor_count
    );
    Ok(())
}
fn main() {
    if let Err(e) = decode() {
        eprintln!("{e}");
        std::process::exit(2);
    }
}
