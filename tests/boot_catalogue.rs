// SPDX-License-Identifier: MIT
//! Decode the real producer header via the sole Rust runtime API. CPU only.
use modelos_core::image::{BootCatalogue, ModelSource};
use std::{fs::File, io::Read};
fn run() -> Result<(), Box<dyn std::error::Error>> {
    let p = std::env::args().nth(1).ok_or("path")?;
    let mut f = File::open(p)?;
    let capacity = f.metadata()?.len();
    let mut prefix = [0; 32];
    f.read_exact(&mut prefix)?;
    let bytes = u32::from_le_bytes(prefix[24..28].try_into()?);
    if bytes < 32 || u64::from(bytes) > capacity {
        return Err("invalid header extent".into());
    }
    let mut data = vec![0; bytes as usize];
    data[..32].copy_from_slice(&prefix);
    f.read_exact(&mut data[32..])?;
    let c = BootCatalogue::parse(&data, capacity).map_err(|_| "invalid catalogue")?;
    let mut models = Vec::new();
    for i in 0..c.model_count() {
        models.push(match c.model(i).unwrap() {
            ModelSource::Native { image } => format!("[6,{},0]", image.device),
            ModelSource::Graph {
                programs,
                initializer,
                source_device,
            } => {
                assert_eq!(programs.device, initializer.device);
                format!("[8,{},{}]", initializer.device, source_device)
            }
        });
    }
    assert!(c.model(c.model_count()).is_err());
    assert!(c.arena(c.arena_count()).is_err());
    println!(
        "{{\"models\":[{}],\"arenas\":{},\"segments\":{}}}",
        models.join(","),
        c.arena_count(),
        c.segment_count()
    );
    Ok(())
}
fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        std::process::exit(1);
    }
}
