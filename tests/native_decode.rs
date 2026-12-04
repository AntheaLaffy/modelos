// SPDX-License-Identifier: MIT
//! Header/directory-only host decoder of the sole public Image implementation.
use modelos_core::image::Directory;
use std::{
    fs::File,
    io::{Read, Seek, SeekFrom},
};
fn decode() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let path = args.next().ok_or("missing Image")?;
    let mut f = File::open(path)?;
    let size = f.metadata()?.len();
    f.seek(SeekFrom::End(-512))?;
    let mut tail = [0; 512];
    f.read_exact(&mut tail)?;
    let span = Directory::directory_range(&tail, size)?;
    let mut data = vec![0; span.bytes as usize];
    f.seek(SeekFrom::Start(span.offset))?;
    f.read_exact(&mut data)?;
    let outer = Directory::from_suffix(&data, size)?;
    let directory = outer.native.ok_or("missing Qwen schema")?;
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
