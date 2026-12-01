// SPDX-License-Identifier: MIT
//! The policy every Instance loads when it is registered: Strata's run-time
//! rules as one policy object (design.md: "A policy is loaded into a running
//! Instance and attached to its hooks; it runs between Steps and only writes
//! tables"). `os/build.rs` builds this crate the way any policy is built
//! (`#![no_std]`, `-nostartfiles`, `panic = "abort"`) and the OS loads the
//! result through `policy::loaded`, the same loader a control-port policy
//! goes through; a control-port `attach` replaces it.
//!
//! - placement: `PcieAuto` refines the one-Request PCIe share from the CPU
//!   pool's rate (`pcie`, `docs/algorithms.md` F4), and every `adapt::EVERY`
//!   decode windows the adaptive tier writes its swaps (`adapt`, F2);
//! - draft: the lookup-or-MTP choice for a lone Request's window (`draft`, F6);
//! - route: the cheapest measured tier.
//!
//! The plan and the Join bank stay the mechanism's own: the object does not
//! serve those hooks (`mos_policy_hooks`).
//!
//! What it learns lives in this object's own `.bss`. The loader maps one copy
//! per Instance and maps it again when a new model binds, so every Instance
//! starts from nothing and keeps its own counts.

#![no_std]

pub mod adapt;
pub mod draft;
pub mod pcie;

use core::cell::UnsafeCell;
use modelos_policy_abi::{
    Context, Counters, Drafts, Placement, Swaps, Tier, HOOK_DRAFT, HOOK_PLACEMENT, HOOK_ROUTE,
    HOOK_TIER, OK, SWAPS,
};

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    loop {}
}

/// The ABI this object was built against.
#[no_mangle]
pub static mos_policy_version: u32 = modelos_policy_abi::VERSION;

/// The hooks this object serves. It leaves the Join bank and the plan to
/// the mechanism, so a round fills neither.
#[no_mangle]
pub static mos_policy_hooks: u32 = HOOK_PLACEMENT | HOOK_TIER | HOOK_DRAFT | HOOK_ROUTE;

/// What the object keeps between rounds: `PcieAuto` and the windows it has
/// read, the decode windows the adaptive tier has counted, and the draft
/// policy's learned costs.
struct State {
    pcie: pcie::PcieAuto,
    pcie_started: bool,
    alone: u64,
    decode: u64,
    draft: draft::DraftPolicy,
}

/// One Instance's state: the owner core runs one round at a time.
struct Shared(UnsafeCell<State>);
unsafe impl Sync for Shared {}

static STATE: Shared = Shared(UnsafeCell::new(State {
    pcie: pcie::PcieAuto::new(),
    pcie_started: false,
    alone: 0,
    decode: 0,
    draft: draft::DraftPolicy::new(draft::MAX_T),
}));

#[no_mangle]
pub extern "C" fn mos_policy(context: *mut Context) -> i32 {
    // Safety: the loader hands a live context for the call's duration, and
    // the owner core runs one round at a time.
    let (context, state) = unsafe { (&mut *context, &mut *STATE.0.get()) };
    if context.hooks & HOOK_PLACEMENT != 0 {
        let swaps = if context.hooks & HOOK_TIER != 0 {
            unsafe { context.swaps.as_mut() }
        } else {
            None
        };
        context.placement_out =
            state.place(context.placement, context.counters, context.link, swaps);
    }
    if context.hooks & HOOK_DRAFT != 0 {
        if let Some(drafts) = unsafe { context.drafts.as_mut() } {
            state.draft(drafts);
        }
    }
    if context.hooks & HOOK_ROUTE != 0 {
        if let Some(tier) = unsafe { context.tier.as_mut() } {
            route(tier);
        }
    }
    OK
}

impl State {
    /// After a Step fenced: what the mechanism counted and the link's
    /// measured rate (bytes a second, 0 while unmeasured). Returns the table
    /// the mechanism reads next.
    fn place(
        &mut self,
        mut table: Placement,
        seen: Counters,
        link: u64,
        swaps: Option<&mut Swaps>,
    ) -> Placement {
        // `PcieAuto`, unless the table fixes the share: it starts at a
        // one-Request window once the link is measured and reads every
        // window after.
        if table.share().is_none() {
            for _ in self.alone..seen.alone_windows {
                if !self.pcie_started {
                    if link == 0 || seen.blob_bytes == 0 {
                        break;
                    }
                    self.pcie.start(
                        link as f64 / 1e9,
                        seen.blob_bytes as f64,
                        seen.pool_ns,
                        seen.pool_jobs,
                    );
                    self.pcie_started = true;
                } else {
                    let current = table.automatic().map_or(seen.pcie_image, u32::from);
                    if let Some(share) =
                        self.pcie
                            .window(seen.pool_ns, seen.pool_jobs, pcie::twentieths(current))
                    {
                        table.pcie_auto = pcie::pcie_num(share) as i32;
                    }
                }
            }
        }
        self.alone = seen.alone_windows;
        if let Some(swaps) = swaps {
            let every = u64::from(adapt::EVERY);
            for window in self.decode..seen.decode_windows {
                if (window + 1) % every == 0 {
                    adapt_round(swaps, ((window + 1) / every) as u32);
                }
            }
        }
        self.decode = seen.decode_windows;
        table
    }

    /// Learn from the last window, then propose the next window's lookup
    /// from the Request's history; where the MTP's own first guess agrees
    /// (or the window has no MTP drafts) and the lookup is expected to give
    /// more tokens a millisecond, write the lookup's drafts.
    fn draft(&mut self, drafts: &mut Drafts) {
        let o = drafts.outcome;
        // A window always has rows; none means there was no window.
        if o.rows != 0 {
            self.draft.observe(
                o.lookup(),
                o.rows as usize,
                o.accepted as usize,
                o.matched as usize,
                o.ms,
            );
        }
        if drafts.history.is_null() {
            return;
        }
        // Safety: the loader hands the window's history for this call.
        let history =
            unsafe { core::slice::from_raw_parts(drafts.history, drafts.history_len as usize) };
        let mtp = &drafts.mtp[..(drafts.mtp_len as usize).min(drafts.mtp.len())];
        let mut proposal = [0u32; draft::MAX_T];
        let (k, matched) = draft::propose_with(
            history,
            (drafts.widest as usize).min(draft::MAX_T - 1),
            draft::MIN_MATCH,
            draft::MAX_MATCH,
            &mut proposal,
        );
        if k == 0 || mtp.first().is_some_and(|&first| first != proposal[0]) {
            return;
        }
        let pick = self.draft.choose(1 + mtp.len(), k, matched);
        if pick.lookup {
            let len = pick.t - 1;
            drafts.lookup[..len].copy_from_slice(&proposal[..len]);
            drafts.lookup_len = len as u32;
            drafts.matched = matched as u32;
        }
    }
}

/// One round of the adaptive tier: an entry waiting eight rounds is
/// dropped, a pending swap's Experts are left alone, the best swaps fill
/// the free entries (`adapt::choose`), then every count decays.
fn adapt_round(t: &mut Swaps, round: u32) {
    let (layers, experts) = (t.layers, t.experts);
    if experts == 0 || experts as usize > adapt::MAX_EXPERTS {
        return;
    }
    // Keys a pending swap holds: its incoming and outgoing Experts.
    let key =
        |layer: u32, expert: u32| (layer as usize % 64) * adapt::MAX_EXPERTS + expert as usize;
    let mut busy = [0u64; 64 * adapt::MAX_EXPERTS / 64];
    let mut free = 0usize;
    for i in 0..SWAPS {
        if t.rounds[i] == 0 {
            free += 1;
        } else if round.saturating_sub(t.rounds[i]) >= 8 {
            t.rounds[i] = 0;
            free += 1;
        } else {
            let swap = t.entries[i];
            for e in [swap.incoming, swap.outgoing] {
                let k = key(swap.layer, e);
                busy[k / 64] |= 1 << (k % 64);
            }
        }
    }
    let held = |layer: u32, expert: u32| {
        let k = key(layer, expert);
        busy[k / 64] & (1 << (k % 64)) != 0
    };
    let count = (layers.min(64) * experts) as usize;
    let mut out = [adapt::Swap::default(); SWAPS];
    let chosen = adapt::choose(
        &t.usage[..count],
        layers,
        experts,
        |l, e| !held(l, e) && Swaps::bit(&t.resident, key(l, e)),
        |l, e| !held(l, e) && Swaps::bit(&t.at_hand, key(l, e)),
        &mut out[..free],
    );
    let mut next = 0usize;
    for swap in &out[..chosen] {
        while t.rounds[next] != 0 {
            next += 1;
        }
        t.entries[next] = *swap;
        t.rounds[next] = round;
    }
    adapt::decay(&mut t.usage[..count]);
}

/// The cheapest tier whose cost is measured. A zero latency is unknown, not
/// free, so an unmeasured tier is never chosen; a tie keeps the GPU, because
/// the member is already there and a move costs a copy. Nothing measured
/// leaves the mechanism's own choice.
fn route(tier: &mut Tier) {
    let mut best = -1i32;
    let mut best_ns = 0u64;
    for at in 1..tier.latency_ns.len() {
        let ns = tier.latency_ns[at];
        if ns != 0 && (best < 0 || ns < best_ns) {
            best = at as i32;
            best_ns = ns;
        }
    }
    tier.choice = best;
}
