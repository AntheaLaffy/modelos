// SPDX-License-Identifier: MIT
//! Consume original graph ABI witnesses with the sole native CUBIN reader.
//! Prints named refusals together; no CUDA API or executable GPU work.
use modelos_core::gpu::{
    entry::{self, DriverWindows},
    Cubin, Error,
};
use std::{collections::BTreeMap, fs};
fn main() {
    let plan = std::env::args_os().nth(1).expect("original entry plan TSV");
    let plan = fs::read_to_string(plan).expect("read entry plan");
    let mut modules = BTreeMap::new();
    for line in plan.lines() {
        let module = line.split('\t').next().unwrap();
        if !modules.contains_key(module) {
            modules.insert(
                module.to_owned(),
                fs::read(module).expect("original module"),
            );
        }
    }
    let mut errors = 0;
    let mut mismatches = 0;
    let mut entries = 0;
    let mut parameter_bytes = 0;
    println!("status\tmodule\tentry\tparameter_base\tparameter_bytes\tregisters\tlocal_bytes\tshared_section_bytes\tconstant0_bytes\timage_bytes\tabi_mismatches");
    for line in plan.lines() {
        let v: Vec<_> = line.split('\t').collect();
        assert_eq!(v.len(), 4);
        let (module, name) = (v[0], v[1]);
        let result = (|| {
            let expected: u16 = v[2].parse().map_err(|_| Error::Invalid)?;
            let c = Cubin::parse(&modules[module])?;
            let k = c.kernel(name)?;
            let mut actual: Vec<_> = k.parameters().collect::<Result<Vec<_>, _>>()?;
            actual.sort_unstable_by_key(|p| p.ordinal);
            let layout = actual
                .iter()
                .map(|p| format!("{},{},{}", p.ordinal, p.offset, p.bytes))
                .collect::<Vec<_>>()
                .join(";");
            let diff = usize::from(expected != k.parameter_bytes) + usize::from(layout != v[3]);
            let r = entry::requirements(c, name)?;
            let mut bank = vec![0; r.constant0_bytes];
            // Diagnostic aligned aliases exercise original common preparation;
            // they grant no Mapping, charged allocation or submission authority.
            let r = entry::template(
                c,
                name,
                0x400000000,
                0x500000000,
                &mut bank,
                &DriverWindows {
                    shared: 0x700000000,
                    local: 0x800000000,
                },
            )?;
            if bank[0x358..0x360] != [0; 8] || bank[0x37c..0x380] != 0xfffdc0u32.to_le_bytes() {
                return Err(Error::Invalid);
            }
            Ok((r, diff))
        })();
        entries += 1;
        match result {
            Ok((r, diff)) => {
                mismatches += diff;
                parameter_bytes += r.parameter_bytes;
                println!(
                    "OK\t{module}\t{name}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{diff}",
                    r.parameter_base,
                    r.parameter_bytes,
                    r.registers,
                    r.local_bytes,
                    r.shared_section_bytes,
                    r.constant0_bytes,
                    r.image_bytes
                );
            }
            Err(error) => {
                errors += 1;
                println!("ERROR:{error:?}\t{module}\t{name}\t0\t0\t0\t0\t0\t0\t0\t0");
            }
        }
    }
    eprintln!("original_entries={entries} modules={} native_refusals={errors} abi_mismatches={mismatches} declared_parameter_bytes={parameter_bytes}; host resource/template preparation only, no link/GPU/inference",modules.len());
    // Numerical ABI differences stay numbers. Missing/unsupported resources
    // identify an actual preparation failure and print every affected entry.
    if errors != 0 {
        std::process::exit(1);
    }
}
