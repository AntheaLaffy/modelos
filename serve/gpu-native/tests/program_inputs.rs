// SPDX-License-Identifier: MIT
//! Input serialization and runtime ELF admission are separate checked stages.
#[test]
fn native_program_pack_is_transactional_and_has_no_device_layout() {
    let code = r#"
from pathlib import Path
from unittest.mock import patch
import tempfile, json
from serve.image.native_programs import pack
with tempfile.TemporaryDirectory() as t:
 root=Path(t);source=Path('serve/gpu-native/tests/open.cubin')
 entries=[dict(role='one',entry='native_affine',path=source),
          dict(role='two',entry='native_affine',path=source)]
 m=pack(entries,root/'valid')
 data=(root/'valid/programs.bin').read_bytes()
 for r in m['programs']:
  assert r['offset']%4096==0 and data[r['offset']:r['offset']+r['bytes']]==source.read_bytes()
  assert 'path' not in r and 'va' not in r and 'qmd' not in r
 assert m['programs'][0]['offset']==m['programs'][1]['offset']
 assert len(data)==source.stat().st_size
 assert len(m['programs']) == 2
 for i,bad in enumerate([[], [entries[0], entries[0]], [dict(entries[0], entry='bad\x00name')], [dict(entries[0],path=root/'missing.cubin')]]):
  out=root/('bad'+str(i))
  try:pack(bad,out)
  except (ValueError,FileNotFoundError):pass
  else:raise AssertionError('invalid input admitted')
  assert not out.exists()
"#;
    let repo = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    assert!(std::process::Command::new("python3")
        .args(["-c", code])
        .current_dir(repo)
        .status()
        .unwrap()
        .success());
}

#[test]
fn native_catalogue_entries_load_with_only_the_real_assertion_import() {
    let Ok(root) = std::env::var("MODELOS_NATIVE_PROGRAMS") else {
        return;
    };
    let source="import json,sys; x=json.load(open(sys.argv[1]+'/programs.json')); print(x['payload']['file']); [print(r['role'],r['offset'],r['bytes'],r['entry'],sep='\\t') for r in x['programs']]";
    let output = std::process::Command::new("python3")
        .args(["-c", source, &root])
        .output()
        .unwrap();
    assert!(output.status.success());
    let text = String::from_utf8(output.stdout).unwrap();
    let mut lines = text.lines();
    let payload = std::fs::read(std::path::Path::new(&root).join(lines.next().unwrap())).unwrap();
    let mut count = 0;
    for line in lines {
        let fields: Vec<_> = line.split('\t').collect();
        let offset = fields[1].parse::<usize>().unwrap();
        let bytes = fields[2].parse::<usize>().unwrap();
        let c = modelos_gpu_native::Cubin::parse(&payload[offset..offset + bytes]).unwrap();
        if fields[0] == "assertfail" {
            c.function_offset(fields[3]).unwrap();
        } else {
            let k = c.kernel(fields[3]).unwrap();
            assert_eq!(
                k.local_bytes,
                if fields[0] == "prefill_attention" {
                    32
                } else {
                    0
                },
                "local storage in {}",
                fields[0]
            );
            assert!(k.parameters().collect::<Result<Vec<_>, _>>().is_ok());
        }
        let mut image = vec![0; c.image_bytes().unwrap()];
        c.load_with(&mut image, 0x4200000000, |name| {
            assert_eq!(name, "__assertfail");
            Some(0x4300000000) // mock binding, not a GPU ownership assertion
        })
        .unwrap();
        count += 1;
    }
    assert!(count == 29 || count == 30 || count == 32 || count == 34 || count == 35);
}
