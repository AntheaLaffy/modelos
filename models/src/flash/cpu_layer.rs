// SPDX-License-Identifier: MIT
//! CPU half of a Flash MoE layer, after the original router's fence.
//!
//! Original IDs and weights retain token/rank order. Placement chooses which
//! pairs run on CPU; the owner registers exclusive per-Expert output/scratch
//! with ProductionKernels and retains all original Object leases through exact
//! completion. This module neither recomputes routing nor combines arithmetic.
use modelos_core::{engine::cpu::Kernel,step::{Node, Op, Producer, Release, Rows},Error,Result};

/// Actual admitted execution placement for an Expert, indexed by original ID.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Placement {
    Cpu,
    Gpu,
}
/// One original Expert and its index in the owner's ProductionKernels table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Binding {
    pub expert: u32,
    pub argument: u64,
}
/// One routed pair, retaining the coordinates of the original combine input.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Route {
    pub token: u32,
    pub rank: u32,
    pub expert: u32,
    pub weight: f32,
    pub argument: u64,
}
impl Route {
    /// Join the same owner-issued Step as the GPU and disk Ops.
    pub fn node(&self, device: usize) -> Node<'static> {
        Node { device, op: self.op(), after: &[] }
    }
    /// Exactly one token row in the registered Expert's full-window buffers.
    /// The owner has already observed the routing/input producer fence.
    pub fn op(&self) -> Op<'static> {
        Op::Cpu {
            kernel: Kernel::Expert as u64,
            args: self.argument,
            rows: Rows {
                first: self.token,
                count: 1,
            },
            producer: Producer::NONE,
            release: Release::NONE,
        }
    }
}
/// Borrowed original routing tables and owner registration for one layer.
/// No allocation, arithmetic kernel or independent worker mechanism lives here.
pub struct Layer<'a> {
    rows: u32,
    top_k: u32,
    ids: &'a [u32],
    weights: &'a [f32],
    placements: &'a [Placement],
    bindings: &'a [Binding],
}
impl<'a> Layer<'a> {
    /// Admit exact spans before any Op is posted. The caller supplies stable
    /// CPU-readable tables after the original producer's exact fence and keeps
    /// the corresponding Object leases until all returned Ops retire.
    pub fn new(
        rows: u32,
        top_k: u32,
        ids: &'a [u32],
        weights: &'a [f32],
        placements: &'a [Placement],
        bindings: &'a [Binding],
    ) -> Result<Self> {
        let count = (rows as usize)
            .checked_mul(top_k as usize)
            .ok_or(Error::Capacity)?;
        if rows == 0
            || top_k == 0
            || top_k as usize > placements.len()
            || ids.len() != count
            || weights.len() != count
        {
            return Err(Error::Invalid);
        }
        for (i, binding) in bindings.iter().enumerate() {
            if binding.expert as usize >= placements.len()
                || placements[binding.expert as usize] != Placement::Cpu
                || bindings[..i]
                    .iter()
                    .any(|b| b.expert == binding.expert || b.argument == binding.argument)
            {
                return Err(Error::Invalid);
            }
        }
        for (i, &expert) in ids.iter().enumerate() {
            if expert as usize >= placements.len() || !weights[i].is_finite() || weights[i] < 0. {
                return Err(Error::Invalid);
            }
            let row = i / top_k as usize * top_k as usize;
            if ids[row..i].contains(&expert) {
                return Err(Error::Invalid);
            }
            if placements[expert as usize] == Placement::Cpu
                && !bindings.iter().any(|b| b.expert == expert)
            {
                return Err(Error::Invalid);
            }
        }
        Ok(Self {
            rows,
            top_k,
            ids,
            weights,
            placements,
            bindings,
        })
    }
    pub fn rows(&self) -> u32 {
        self.rows
    }
    pub fn top_k(&self) -> u32 {
        self.top_k
    }
    pub fn pairs(&self) -> usize {
        self.ids.len()
    }
    /// Original group cardinality for registration, independent of Op splitting.
    /// A GPU Expert has no CPU group and cannot be registered here.
    pub fn routed_tokens(&self, expert: u32) -> Result<usize> {
        if self.placements.get(expert as usize) != Some(&Placement::Cpu) {
            return Err(Error::Invalid);
        }
        Ok(self.ids.iter().filter(|&&id| id == expert).count())
    }
    /// Prepare each registered table before publishing it to a worker core.
    /// Different workers use separate mutable scratch/output for these same
    /// immutable weights/input; Ops retain the original token coordinates.
    pub fn prepare(&self, experts: &mut [modelos_core::engine::cpu::Expert<'_>]) -> Result<()> {
        // Validate every registration before the first accepted Op.
        for binding in self.bindings {
            let expert = experts.get_mut(usize::try_from(binding.argument).map_err(|_| Error::Invalid)?)
                .ok_or(Error::Invalid)?;
            let count = self.routed_tokens(binding.expert)?;
            if count != 0 {
                if expert.tokens() < self.rows as usize { return Err(Error::Invalid); }
                expert.set_routed_tokens(count)?;
            }
        }
        Ok(())
    }
    /// Dispatch through the existing unified CPU port over provisioned APs.
    /// Tables must have been prepared before publication. This bounded owner
    /// form drains each accepted ticket before advancing; it makes no timing
    /// or overlap claim, and computes no kernel on the owner core.
    /// Every CPU pair on the worker cores, kept in flight: post while a ring
    /// has capacity, drain one completion when none does.
    ///
    /// One pair per core at a time is the ring depth, so this is as wide as
    /// the cores the caller provisioned and no wider. Each completion is
    /// checked against the ticket it belongs to, so a ring that reports
    /// another pair's work is a stale completion rather than a silent pass.
    pub fn run_workers(&self, devices: &mut [modelos_core::engine::worker::CpuDevice<'_, 1>]) -> Result<()> {
        use modelos_core::engine::worker::CpuPool;
        use modelos_core::step::{Device, Posted, Ticket};
        let mut port = CpuPool::new(devices)?;
        let mut next = 0usize;
        let mut outstanding = 0usize;
        while next < self.pairs() || outstanding != 0 {
            // Fill: each accepted post is one pair in flight on some ring.
            let mut posted = false;
            while next < self.pairs() {
                let Some(route) = self.route(next)? else {
                    next += 1;
                    continue;
                };
                let ticket = Ticket { step: 1, op: 0 };
                match port.post(ticket, &route.op(), &[])? {
                    Posted::Accepted => {
                        next += 1;
                        outstanding += 1;
                        posted = true;
                    }
                    Posted::Busy => break,
                }
            }
            if outstanding == 0 {
                if !posted && next >= self.pairs() {
                    break;
                }
                continue;
            }
            // Drain one, then try to refill the ring it freed.
            let completed = loop {
                if let Some(completed) = port.poll()? {
                    break completed;
                }
                core::hint::spin_loop();
            };
            if completed.ticket != (Ticket { step: 1, op: 0 }) {
                return Err(Error::Stale);
            }
            completed.result?;
            outstanding -= 1;
        }
        Ok(())
    }
    /// Serial owner form, for a core that retains this layer's registered
    /// storage itself. Uses the same queue and backend as a provisioned worker;
    /// callers needing overlap instead post `Route::node` in their owner Step.
    /// All input/routing producers must already have fenced, as for `new`.
    pub fn run(&self, experts: &mut [modelos_core::engine::cpu::Expert<'_>]) -> Result<()> {
        use modelos_core::engine::{cpu::ProductionKernels, CpuQueue};
        use modelos_core::step::Ticket;
        self.prepare(experts)?;
        let mut queue = CpuQueue::<1>::new();
        let mut kernels = ProductionKernels::new(experts);
        for index in 0..self.pairs() {
            let Some(route) = self.route(index)? else { continue; };
            // Each call drains its sole slot before the next post, so the same
            // ticket cannot coexist with an older accepted publication.
            let ticket = Ticket { step: 1, op: 0 };
            let completed = queue.run_once(&mut kernels, ticket, &route.op(), &[])?;
            if completed.ticket != ticket { return Err(Error::Stale); }
            completed.result?;
        }
        Ok(())
    }
    /// GPU pairs remain in their original slots and yield no CPU Op. Repeated
    /// Expert IDs in different token rows share a registered read-only blob,
    /// while each Op addresses a distinct token's output/scratch row.
    pub fn route(&self, index: usize) -> Result<Option<Route>> {
        let &expert = self.ids.get(index).ok_or(Error::Invalid)?;
        if self.placements[expert as usize] == Placement::Gpu {
            return Ok(None);
        }
        let binding = self
            .bindings
            .iter()
            .find(|b| b.expert == expert)
            .ok_or(Error::Invalid)?;
        Ok(Some(Route {
            token: (index / self.top_k as usize) as u32,
            rank: (index % self.top_k as usize) as u32,
            expert,
            weight: self.weights[index],
            argument: binding.argument,
        }))
    }
}

impl super::Model<'_> {
    /// CPU geometry belongs to this Image. The backend must agree on every
    /// packed span before a source blob can be registered with its queue.
    pub fn cpu_format(&self, layer: u32) -> Result<modelos_core::engine::cpu::Format> {
        let f = self.experts().format(layer).map_err(|_| Error::Invalid)?;
        let format = modelos_core::engine::cpu::Format {
            input: f.n as usize, hidden: f.ff as usize,
            gate_up: f.gu_type, down: f.down_type,
        };
        let layout = format.layout()?;
        if f.hadamard != 0 { return Err(Error::Engine); }
        if f.gu_row != layout.gate_up_row_bytes as u64
            || f.down_row != layout.down_row_bytes as u64
            || f.bytes != layout.blob_bytes as u64
            || f.act != layout.activation_bytes as u64
            || f.hidden != layout.hidden_bytes as u64 {
            return Err(Error::Invalid);
        }
        Ok(format)
    }
    /// Bind fenced routing to this Image's top-k and Expert count. Placement
    /// is the owner's current table, not the Image's initial residency.
    pub fn cpu_layer<'a>(&self, layer: u32, rows: u32, ids: &'a [u32], weights: &'a [f32],
        placements: &'a [Placement], bindings: &'a [Binding]) -> Result<Layer<'a>> {
        self.cpu_format(layer)?;
        let geometry = self.prompt().weights().geometry().map_err(|_| Error::Invalid)?;
        if placements.len() != self.experts().experts() as usize { return Err(Error::Invalid); }
        Layer::new(rows, geometry.top_k, ids, weights, placements, bindings)
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use modelos_core::{engine::worker::{CpuKernels, CpuQueue},step::{Device, Posted, Ticket}};
    struct Recorder {
        calls: std::vec::Vec<(u64, u32)>,
    }
    impl CpuKernels for Recorder {
        fn run(&mut self, kernel: u64, args: u64, rows: Rows) -> Result<()> {
            assert_eq!(kernel, Kernel::Expert as u64);
            assert_eq!(rows.count, 1);
            self.calls.push((args, rows.first));
            Ok(())
        }
    }
    #[test]
    fn original_route_coordinates_drive_only_cpu_pairs_through_existing_queue() {
        let placement = [Placement::Cpu, Placement::Gpu, Placement::Cpu];
        let bindings = [
            Binding {
                expert: 2,
                argument: 0,
            },
            Binding {
                expert: 0,
                argument: 1,
            },
        ];
        let ids = [2, 1, 0, 2];
        let weights = [0.75, 0.25, 0.4, 0.6];
        let layer = Layer::new(2, 2, &ids, &weights, &placement, &bindings).unwrap();
        assert_eq!((layer.rows(), layer.top_k(), layer.pairs()), (2, 2, 4));
        assert_eq!(layer.routed_tokens(2).unwrap(), 2);
        assert_eq!(layer.routed_tokens(0).unwrap(), 1);
        assert!(layer.routed_tokens(1).is_err());
        let mut queue = CpuQueue::<2>::new();
        let (mut owner, mut worker) = queue.split().unwrap();
        let mut record = Recorder {
            calls: std::vec::Vec::new(),
        };
        let mut saved = std::vec::Vec::new();
        for i in 0..layer.pairs() {
            let Some(route) = layer.route(i).unwrap() else {
                continue;
            };
            let ticket = Ticket {
                step: 71,
                op: i as u16,
            };
            assert_eq!(
                owner.post(ticket, &route.op(), &[]).unwrap(),
                Posted::Accepted
            );
            assert!(owner.poll().unwrap().is_none());
            assert!(worker.run_one(&mut record));
            let done = owner.poll().unwrap().unwrap();
            assert_eq!(done.ticket, ticket);
            done.result.unwrap();
            assert!(owner.poll().unwrap().is_none());
            saved.push((route.token, route.rank, route.expert, route.weight));
        }
        assert_eq!(record.calls, [(0, 0), (1, 1), (0, 1)]);
        assert_eq!(saved, [(0, 0, 2, 0.75), (1, 0, 0, 0.4), (1, 1, 2, 0.6)]);
        assert!(layer.route(4).is_err());
    }
    #[test]
    fn two_workers_hold_two_pairs_at_once() {
        // Two CPU pairs and two rings: the pool must keep both in flight, so
        // both are accepted before either worker has run. Posting one pair
        // and waiting for it would accept only the first.
        let placement = [Placement::Cpu, Placement::Cpu];
        let bindings = [
            Binding {
                expert: 0,
                argument: 0,
            },
            Binding {
                expert: 1,
                argument: 1,
            },
        ];
        let ids = [0, 1];
        let weights = [1.0, 1.0];
        let layer = Layer::new(1, 2, &ids, &weights, &placement, &bindings).unwrap();
        assert_eq!(layer.pairs(), 2);
        let mut first = CpuQueue::<1>::new();
        let mut second = CpuQueue::<1>::new();
        let (a_device, mut a_worker) = first.split().unwrap();
        let (b_device, mut b_worker) = second.split().unwrap();
        let mut devices = [a_device, b_device];
        let mut port = modelos_core::engine::worker::CpuPool::new(&mut devices).unwrap();
        use modelos_core::step::Device;
        let first_route = layer.route(0).unwrap().unwrap();
        let second_route = layer.route(1).unwrap().unwrap();
        let ticket = Ticket { step: 1, op: 0 };
        assert_eq!(
            port.post(ticket, &first_route.op(), &[]).unwrap(),
            Posted::Accepted
        );
        // The second pair goes to the other ring while the first is still
        // posted: this is what makes the cores work at once, and a third
        // post finds both occupied.
        assert_eq!(
            port.post(ticket, &second_route.op(), &[]).unwrap(),
            Posted::Accepted
        );
        assert_eq!(
            port.post(ticket, &first_route.op(), &[]).unwrap(),
            Posted::Busy
        );
        // Each ring holds one pair, so both run and both complete.
        let mut a = Recorder {
            calls: std::vec::Vec::new(),
        };
        let mut b = Recorder {
            calls: std::vec::Vec::new(),
        };
        assert!(a_worker.run_one(&mut a));
        assert!(b_worker.run_one(&mut b));
        assert_eq!(a.calls.len() + b.calls.len(), 2, "one pair on each core");
        let mut done = 0;
        while done != 2 {
            let completed = port.poll().unwrap().expect("a posted pair completes");
            completed.result.unwrap();
            done += 1;
        }
    }
    #[test]
    fn missing_or_aliased_cpu_bindings_are_refused_before_post() {
        let p = [Placement::Cpu, Placement::Cpu];
        assert!(Layer::new(1, 1, &[1], &[1.], &p, &[]).is_err());
        for bindings in [
            [
                Binding {
                    expert: 0,
                    argument: 0,
                },
                Binding {
                    expert: 1,
                    argument: 0,
                },
            ],
            [
                Binding {
                    expert: 0,
                    argument: 0,
                },
                Binding {
                    expert: 0,
                    argument: 1,
                },
            ],
        ] {
            assert!(Layer::new(1, 1, &[0], &[1.], &p, &bindings).is_err());
        }
        assert!(Layer::new(
            1,
            1,
            &[0],
            &[1.],
            &[Placement::Gpu],
            &[Binding {
                expert: 0,
                argument: 0
            }]
        )
        .is_err());
    }
    #[test]
    fn malformed_original_spans_ids_weights_and_duplicate_row_ids_are_refused() {
        let p = [Placement::Gpu, Placement::Gpu];
        for (rows, k, ids, w) in [
            (0, 1, &[0][..], &[1.][..]),
            (1, 0, &[0][..], &[1.][..]),
            (1, 2, &[0][..], &[1.][..]),
            (1, 1, &[2][..], &[1.][..]),
            (1, 1, &[0][..], &[f32::NAN][..]),
            (1, 1, &[0][..], &[-1.][..]),
            (1, 2, &[0, 0][..], &[0.5, 0.5][..]),
        ] {
            assert!(Layer::new(rows, k, ids, w, &p, &[]).is_err());
        }
    }
    #[test]
    fn all_gpu_layer_needs_no_cpu_registration_or_arithmetic() {
        let layer = Layer::new(2, 1, &[0, 0], &[1., 1.], &[Placement::Gpu], &[]).unwrap();
        assert!(layer.route(0).unwrap().is_none());
        assert!(layer.route(1).unwrap().is_none());
    }
}
