// SPDX-License-Identifier: MIT
extern crate std;
use super::*;
use core::cell::RefCell;
use modelos_core::model::graph::{self, Places, Resolved, MAX_BUFFERS};
use std::vec::Vec;
#[path = "../../../tests/support/flash_catalogue.rs"]
mod catalogue;

struct Ports;
impl Places for Ports {
    fn weight(&self, _: u32, role: u32) -> Result<(u64, u64)> {
        Ok((0xf000000000 + u64::from(role) * (64 << 20), 64 << 20))
    }
    fn state(&self, _: u32) -> Result<(u64, u64)> {
        Err(Error::Invalid)
    }
    fn live(&self, _: u32, role: u32) -> Result<(u64, u64)> {
        match role {
            V::MTP_NEXT_TOKENS
            | V::MTP_RESIDUAL
            | V::MTP_BOUNDS
            | V::MTP_MMQ_FIXUP
            | V::NATIVE_WINDOW_STEPS
            | V::NATIVE_WINDOW_POSITIONS
            | V::NATIVE_MTP_IDS
            | V::NATIVE_MTP_ROW
            | V::NATIVE_MTP_NEXT_RESIDUAL
            | V::NATIVE_MTP_NEXT_TOKEN
            | V::NATIVE_MTP_OUTPUT
            | V::NATIVE_MTP_PROBABILITY => {
                Ok((0xe000000000 + u64::from(role) * (64 << 20), 64 << 20))
            }
            _ => Err(Error::Invalid),
        }
    }
}
#[derive(Default)]
struct Trace(RefCell<Vec<(std::string::String, Vec<Resolved>)>>);
impl Trace {
    fn emit(&self, op: &str, _: u32, rows: u32, o: &[Resolved]) -> Result<()> {
        assert_eq!(rows, 1);
        self.0.borrow_mut().push((op.into(), o.to_vec()));
        Ok(())
    }
}

#[test]
fn native_front_and_rest_share_workspace_but_preserve_injection_and_cache_order() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            let data = crate::flash::runtime::tests::physical_parts().unwrap();
            let mut model = Model::parse(&data).unwrap();
            model.prompt = crate::flash::Prompt::parse(catalogue::load()).unwrap();
            for full in [false, true] {
                let mut bytes = std::vec![0;GRAPH_BYTES];
                let (n, front, tail) = if full {
                    let (n, p) = draft_forward(&model, 80, 8192, 3, &mut bytes).unwrap();
                    (n, p.front, Some(p))
                } else {
                    let (n, p) = draft_front(&model, 80, &mut bytes).unwrap();
                    (n, p, None)
                };
                let graph = Graph::parse(&bytes[..n]).unwrap();
                assert_eq!(
                    (graph.buffers(), graph.stages()),
                    if full { (49, 37) } else { (17, 15) }
                );
                let arena = 0xd000000000;
                let mut offsets = [0; MAX_BUFFERS];
                graph.layout(1, &mut offsets).unwrap();
                let address = |id: u32| arena + offsets[id as usize];
                let trace = Trace::default();
                graph::compose(
                    &graph,
                    &Ports,
                    0..1,
                    u32::MAX,
                    1,
                    arena,
                    core::convert::identity,
                    |op, layer, rows, operands| trace.emit(op, layer, rows, operands),
                ).unwrap();
                let calls = trace.0.borrow();
                assert_eq!(calls[8].0, "mtp_add");
                let hc = &calls[9].1;
                assert_eq!(calls[9].0, "native_mtp_hc");
                assert_eq!((hc[0].value, hc[1].value), (0, 0));
                assert_eq!(hc[2].value, calls[8].1[2].value);
                assert_eq!(hc[2].value, address(front.residual));
                assert_eq!(hc[5].value, address(front.injection));
                assert_eq!(calls[10].0, "native_quantize");
                assert_eq!(calls[10].1[0].value, hc[6].value);
                assert_eq!(calls[10].1[1].value, address(front.quantized));
                let w = model.prompt().weights();
                for (index, role, out) in [(11, W::KEY, front.key), (12, W::VALUE, front.value)] {
                    let p = &calls[index];
                    assert_eq!(p.0, "native_mmvq");
                    assert_eq!(p.1[0].value, address(front.quantized));
                    assert_eq!(p.1[2].value, address(out));
                    assert_eq!(p.1[3].value, u64::from(w.draft_global(role).unwrap()));
                    assert_eq!(p.1[4].value, 1);
                }
                assert_eq!(calls[13].0, "mtp_rms");
                assert_eq!(calls[13].1[0].value, address(front.key));
                assert_eq!(
                    calls[13].1[1].value,
                    Ports.weight(0, W::KEY_NORM).unwrap().0
                );
                assert_eq!(
                    (
                        calls[13].1[2].value,
                        calls[13].1[3].value,
                        calls[13].1[4].value
                    ),
                    (256, 2, 1)
                );
                assert_eq!(calls[14].0, "mtp_cache");
                assert_eq!(calls[14].1[0].value, address(front.key));
                assert_eq!(calls[14].1[1].value, address(front.value));
                if let Some(tail) = tail {
                    assert_eq!(calls[15].0, "native_mmvq");
                    assert_eq!(calls[15].1[0].value, address(front.quantized));
                    assert_eq!(
                        calls[15].1[3].value,
                        u64::from(w.draft_global(W::QUERY).unwrap())
                    );
                    let hcs: Vec<_> = calls.iter().filter(|c| c.0 == "native_mtp_hc").collect();
                    assert_eq!(hcs.len(), 3);
                    let ffn = &hcs[1].1;
                    let mixer = &hcs[2].1;
                    assert_eq!(ffn[9].value, address(front.injection));
                    assert_ne!(ffn[5].value, ffn[9].value);
                    for read in [ffn, mixer] {
                        assert_eq!(read[2].value, address(front.residual));
                        for i in [3, 4, 6, 7] {
                            assert_eq!(read[i].value, hc[i].value);
                        }
                    }
                    let post = &calls.iter().find(|c| c.0 == "native_hc_write").unwrap().1;
                    assert_eq!(post[0].value, address(front.residual));
                    assert_eq!(post[1].value, address(tail.combined));
                    assert_eq!(post[2].value, ffn[5].value);
                    let select = &calls.last().unwrap().1;
                    assert_eq!(calls.last().unwrap().0, "native_mtp_head_tail");
                    assert_eq!(select[5].value, address(front.residual));
                    assert_eq!(select[4].value, address(tail.top_scratch));
                    assert_eq!(select[4].bytes, 144);
                }
                assert_eq!(calls.iter().filter(|c| c.0 == "mtp_cache").count(), 1);
                assert!(!calls.iter().any(|c| c.0 == "mtp_hc"));
            }
        })
        .unwrap()
        .join()
        .unwrap();
}
