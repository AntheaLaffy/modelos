// SPDX-License-Identifier: MIT
extern crate std;
use super::Tensor;
use std::vec::Vec;

fn encoded(draft: bool) -> (Vec<u8>, Vec<u8>) {
    let output = std::process::Command::new("python3")
        .current_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/.."))
        .arg("-c")
        .arg(
            r#"
import json,sys
from models.flash.weights import encode,GEOMETRY,ROLES,GLOBALS
draft=bool(int(sys.argv[1]));n,hc,lr,hd=256,2,8,32
g=dict.fromkeys((name for name,_ in GEOMETRY),1)
g.update(layers=1,n=n,hc=hc,lr=lr,head_dim=hd,rope_dims=16)
global_rows=[(0x10000,0,n,512,30),(0x11000,0,n*hc,1,0),
             (0x12000,0,n*hc,lr,30),(0x13000,0,lr,n*hc,30)]
if draft:
 shapes=[(n,1,0),(n,n,8),(n*hc,1,0),(n,n,8),(n*hc,1,0),
         (n*hc,lr,30),(lr,n*hc,30),(n,hd,8),(n,hd,8),(hd,1,0)]
 global_rows += [(0 if k==8 else 0x100000+i*4096,
                  0x100000+i*4096 if k==8 else 0,ni,no,k)
                 for i,(ni,no,k) in enumerate(shapes)]
state=dict(rotary=dict(theta_scale=0x3f800000,freq_scale=0x3f800000,
 corr_low=0,corr_high=0,ext_factor=0,attn_factor=0x3f800000,max_pos=1024,
 mrope=0,cos=0x400000,sin=0x500000),gdn_conv_offset=1024,ple_conv=0x600000)
args=dict(eps=1e-6,rope_base=1e6,ple_scale=0x3d000000,attn_scale=0x3d3504f3,
 blocks=[(14,256,210)],execution=state,draft_flags=3 if draft else None,aliases=[(0x10000,1<<24)])
t=[[None]*len(ROLES)]
heads=[(0,0x700000,n,512,14),(0,0x800000,n,64,14),(0x900000,0,64,1,26)]
print(json.dumps([list(encode(t,global_rows,[],g,**args)),
                  list(encode(t,global_rows,[],g,heads=heads,**args))]))
"#,
        )
        .arg(if draft { "1" } else { "0" })
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        std::string::String::from_utf8_lossy(&output.stderr)
    );
    let rows: Vec<Vec<u8>> = serde_json::from_slice(&output.stdout).unwrap();
    (rows[0].clone(), rows[1].clone())
}

#[test]
fn optional_head_suffix_preserves_base_and_e9_roles() {
    for draft in [false, true] {
        let (base, extended) = encoded(draft);
        let old = crate::flash::weights::parse(&base).unwrap();
        let new = crate::flash::weights::parse(&extended).unwrap();
        let (_weight_owner, maps) = crate::flash::runtime::tests::mapped_aliases([(0x10000, 1 << 24)]);
        let refs: Vec<_> = maps.iter().collect();
        unsafe { new.bind(&refs) }.unwrap();
        unsafe { old.bind(&refs) }.unwrap();
        assert_eq!(old.globals(), if draft { 14 } else { 4 });
        assert_eq!(new.globals(), old.globals() + 3);
        for role in 0..old.globals() {
            let a = old.global(role).unwrap();
            let b = new.global(role).unwrap();
            assert_eq!(
                (a.data, a.native, a.ne0, a.ne1, a.kind),
                (b.data, b.native, b.ne0, b.ne1, b.kind)
            );
        }
        for role in [Tensor::Full, Tensor::Draft, Tensor::Vocabulary] {
            assert!(old.head_global(role).is_err());
            assert!(old.head_tensor(role).is_err());
            assert_eq!(new.head_global(role).unwrap(), old.globals() + role as u32);
        }
        let full = new.head_tensor(Tensor::Full).unwrap();
        let subset = new.head_tensor(Tensor::Draft).unwrap();
        let ids = new.head_tensor(Tensor::Vocabulary).unwrap();
        assert_eq!(
            (full.native, full.ne0, full.ne1, full.kind),
            (0x700000, 256, 512, 14)
        );
        assert_eq!(
            (subset.native, subset.ne0, subset.ne1, subset.kind),
            (0x800000, 256, 64, 14)
        );
        assert_eq!(
            (ids.data, ids.ne0, ids.ne1, ids.kind),
            (0x900000, 64, 1, 26)
        );
        assert_eq!(new.draft_options().is_some(), draft);
        if draft {
            let options = new.draft_options().unwrap();
            assert!(options.hidden_per_stream && options.rotate_cache);
            for role in 0..10 {
                assert_eq!(
                    new.draft_tensor(role).unwrap().data,
                    old.draft_tensor(role).unwrap().data
                );
            }
        }
    }
}

#[test]
fn head_views_validate_original_shapes_only_when_selected() {
    let (_, data) = encoded(true);
    let original = crate::flash::weights::parse(&data).unwrap();
    let at = |role| {
        let index = original.head_global(role).unwrap();
        let start = unsafe { modelos_core::image::record::<u32>(&data, 56) }.unwrap();
        start as usize + index as usize * 32
    };
    let full = at(Tensor::Full);
    let draft = at(Tensor::Draft);
    let map = at(Tensor::Vocabulary);
    for (offset, bytes) in [
        (full + 16, 128u32.to_le_bytes().to_vec()),
        (full + 20, 511u32.to_le_bytes().to_vec()),
        (draft + 24, 8u32.to_le_bytes().to_vec()),
        (map + 16, 63u32.to_le_bytes().to_vec()),
        (map + 24, 0u32.to_le_bytes().to_vec()),
        (draft + 28, 0u32.to_le_bytes().to_vec()),
    ] {
        let mut changed = data.clone();
        changed[offset..offset + bytes.len()].copy_from_slice(&bytes);
        // Existing readers can still consume their original roles. Validation
        // belongs to selecting the optional head, not a new Image-wide gate.
        let w = crate::flash::weights::parse(&changed).unwrap();
        for role in 0..10 {
            w.draft_tensor(role).unwrap();
        }
        assert!([Tensor::Full, Tensor::Draft, Tensor::Vocabulary]
            .iter()
            .any(|&r| w.head_tensor(r).is_err()));
    }
}
