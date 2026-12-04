// SPDX-License-Identifier: MIT
extern crate std;
use super::*;
use super::{mtp::tensor as W, vocabulary as V};
use core::cell::RefCell;
use modelos_core::model::graph::{self, Graph, Places, Resolved, MAX_BUFFERS};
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
                let graph = Graph::parse(model.architecture(11 + 2 * model.prompt().weights().geometry().layers + u32::from(full)).unwrap()).unwrap();
                let [counter, combined, residual, injection, quantized, _low, _scales, _mixed, _scratch, key, val] = core::array::from_fn::<_, 11, _>(|i| graph.fact(4 + i as u32).unwrap());
                let facts = [80u32, 8192, 128 * model.prompt().weights().geometry().heads * (model.prompt().weights().geometry().head_dim + 2) + 64, 3].map(u32::to_le_bytes);
                let graph = graph.with_facts(&facts);
                assert_eq!(
                    (graph.buffers(), graph.stages()),
                    if full { (49, 36) } else { (17, 14) }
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
                    (arena, &offsets),
                    core::convert::identity,
                    |op, layer, rows, operands| trace.emit(op, layer, rows, operands),
                ).unwrap();
                let calls = trace.0.borrow();
                assert_eq!(calls[8].0, "mtp_add");
                let hc = &calls[9].1;
                assert_eq!(calls[9].0, "native_mtp_hc");
                assert_eq!((hc[0].value, hc[1].value), (0, 0));
                assert_eq!(hc[2].value, calls[8].1[2].value);
                assert_eq!(hc[2].value, address(residual));
                assert_eq!(hc[5].value, address(injection));
                assert_eq!(calls[10].0, "native_quantize");
                assert_eq!(calls[10].1[0].value, hc[6].value);
                assert_eq!(calls[10].1[1].value, address(quantized));
                let w = model.prompt().weights();
                for (index, role, out) in [(11, W::KEY, key), (12, W::VALUE, val)] {
                    let p = &calls[index];
                    assert_eq!(p.0, "native_mmvq");
                    assert_eq!(p.1[0].value, address(quantized));
                    assert_eq!(p.1[2].value, address(out));
                    assert_eq!(p.1[3].value, u64::from(w.draft_global(role).unwrap()));
                    assert_eq!(p.1[4].value, 1);
                }
                assert_eq!(calls[13].0, "native_mtp_cache");
                assert_eq!(calls[13].1[0].value, address(key));
                assert_eq!(calls[13].1[1].value, address(val));
                assert_eq!(calls[13].1[2].value, Ports.live(0, V::NATIVE_WINDOW_POSITIONS).unwrap().0);
                assert_eq!(calls[13].1[3].value, Ports.live(0, V::NATIVE_WINDOW_STEPS).unwrap().0);
                if full {
                    assert_eq!(calls[14].0, "native_mmvq");
                    assert_eq!(calls[14].1[0].value, address(quantized));
                    assert_eq!(
                        calls[14].1[3].value,
                        u64::from(w.draft_global(W::QUERY).unwrap())
                    );
                    let hcs: Vec<_> = calls.iter().filter(|c| c.0 == "native_mtp_hc").collect();
                    assert_eq!(hcs.len(), 3);
                    let ffn = &hcs[1].1;
                    let mixer = &hcs[2].1;
                    assert_eq!(ffn[9].value, address(injection));
                    assert_ne!(ffn[5].value, ffn[9].value);
                    for read in [ffn, mixer] {
                        assert_eq!(read[2].value, address(residual));
                        for i in [3, 4, 6, 7] {
                            assert_eq!(read[i].value, hc[i].value);
                        }
                    }
                    let post = &calls.iter().find(|c| c.0 == "native_hc_write").unwrap().1;
                    assert_eq!(post[0].value, address(residual));
                    assert_eq!(post[1].value, address(combined));
                    assert_eq!(post[2].value, ffn[5].value);
                    let select = &calls.last().unwrap().1;
                    assert_eq!(calls.last().unwrap().0, "native_mtp_head_tail");
                    assert_eq!(select[5].value, address(residual));
                    assert_eq!(select[4].value, address(counter));
                    assert_eq!(select[4].bytes, 144);
                }
                assert_eq!(calls.iter().filter(|c| c.0 == "native_mtp_cache").count(), 1);
                assert!(!calls.iter().any(|c| c.0 == "mtp_hc"));
            }
        })
        .unwrap()
        .join()
        .unwrap();
}
