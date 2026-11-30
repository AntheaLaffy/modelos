// SPDX-License-Identifier: MIT
extern crate std;
use super::*;
use crate::flash::vocabulary as V;
use modelos_core::{
    memory::{Kind, Range, Tier},
    model::graph::{self, Resolved},
};
use std::{
    alloc::{alloc, dealloc},
    cell::RefCell,
    vec::Vec,
};

#[path = "../../../../tests/support/gpu_program.rs"]
mod support;

#[test]
fn native_layout_charges_graph_commit_inputs_and_typed_host_buffers() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            let data = crate::flash::runtime::tests::physical_parts().unwrap();
            let model = Model::parse(&data).unwrap();
            for layer in 0..model.experts().layers() {
                for capacity in [1, 3, 8] {
                    let l = NativeLayerLayout::new(&model, layer, capacity).unwrap();
                    assert_eq!(l.arena.offset, 0);
                    assert!(l.hidden.offset >= l.arena.bytes);
                    assert!(l.hits.offset >= l.hidden.offset + l.hidden.bytes);
                    assert_eq!(l.hidden.bytes, u64::from(capacity) * 10 * 20 * 36);
                    assert_eq!(l.hits.bytes, u64::from(capacity) * 10 * 2560 * 4);
                    assert_eq!(
                        l.host(NativeHost::RouteIds).bytes,
                        u64::from(capacity) * 10 * 4
                    );
                    assert_eq!(
                        l.host(NativeHost::Input).bytes,
                        u64::from(capacity) * 2560 * 4
                    );
                    assert_eq!(l.host(NativeHost::Routed).bytes, l.hits.bytes);
                    assert_eq!(
                        l.host(NativeHost::Pointers).bytes,
                        u64::from(capacity) * 10 * 8
                    );
                    assert_eq!(
                        l.host(NativeHost::Starts).bytes,
                        (u64::from(capacity) * 10 + 1) * 4
                    );
                    let mut end = l.graph.offset + l.graph.bytes;
                    for span in l.fields {
                        assert_eq!(span.offset % 256, 0);
                        assert!(span.offset >= end);
                        end = span.offset + span.bytes;
                    }
                    assert!(end <= l.host.size() as u64);

                }
            }
        })
        .unwrap()
        .join()
        .unwrap();
}
#[derive(Default)]
struct Trace(RefCell<Vec<(std::string::String, Vec<Resolved>)>>);
impl Trace {
    fn emit(&self, op: &str, _: u32, _: u32, o: &[Resolved]) -> Result<()> {
        self.0.borrow_mut().push((op.into(), o.to_vec()));
        Ok(())
    }
}
struct Base;
impl Places for Base {
    fn weight(&self, l: u32, r: u32) -> Result<(u64, u64)> {
        Ok((u64::from(l) * 4096 + u64::from(r) * 16, 16))
    }
    fn state(&self, g: u32) -> Result<(u64, u64)> {
        Ok((u64::from(g) * 4096, 4096))
    }
    fn live(&self, _: u32, r: u32) -> Result<(u64, u64)> {
        Ok((0xfc00000000 + u64::from(r) * 4096, 4096))
    }
}
