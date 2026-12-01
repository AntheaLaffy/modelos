use super::*;
/// Instance-private engine. Engines publish once, then poll the fence.
/// Failed reserve/load must roll back or quarantine inside the engine; uncertain
/// execution/release causes core to retain the reservation and stop admission.
pub trait TestEngine {
    /// Dynamic providers select model-proved committed prefixes from actual
    /// available byte budget, without a fixed captured token length.
    fn dynamic_prefix(&self) -> bool {
        false
    }
    /// Read-only model preference for a new cache split; existing Snapshot
    /// validity and restore support are independent of this scheduling hint.
    fn preferred_prefix_tokens(&self, _position: u32, maximum: u32) -> Result<Option<u32>> {
        Ok(Some(maximum))
    }
    /// The placement table the Instance's policy writes; a mechanism that
    /// owns a cache reads it between Steps, one that does not ignores it.
    fn set_placement(&mut self, _table: crate::engine::policy::Placement) {}
    /// Borrowed Image-declared dictionaries for the between-Step policy hook.
    fn join_policy(&self) -> Option<crate::model::join::Bank<'_>> {
        None
    }
    fn join_source(&self, _layer: u32, _key: u32) -> Result<crate::model::join::Eligibility> {
        Err(Error::Invalid)
    }
    fn access_view(
        &self,
        _address: u64,
        _bytes: u64,
    ) -> Result<Option<crate::memory::access::StateView<'_>>> {
        Ok(None)
    }
    /// Borrowed per-view counter inputs for a between-Step policy hook.
    /// The model retains the charged rows; an observation grants no source
    /// ownership or current placement, and keeps its Object/version/epoch.
    fn state_counts(&self) -> Option<crate::memory::access::StateCounters<'_>> {
        None
    }
    /// What the model's placement mechanism counted, read by the placement
    /// policy between Steps (`policy::PlacementState::observe`).
    fn placement_counters(&self) -> Option<crate::engine::policy::Counters> {
        None
    }
    /// The adaptive tier's swap table the placement policy writes.
    fn swap_table(&self) -> Option<&dyn crate::engine::policy::SwapTable> {
        None
    }
    /// The draft table the draft policy reads and writes between Steps.
    fn draft_table(&mut self) -> Option<&mut dyn crate::engine::policy::DraftTable> {
        None
    }
    /// Actual/reserved provider host storage, included in admission accounting.
    fn prefix_host_bytes(&self) -> u64 {
        0
    }
    /// Total storage headroom after ordinary live Request/weight charges.
    fn set_prefix_budget(&mut self, _bytes: u64) {}
    /// Cancel publication, then poll its original transfer through drainage.
    fn cancel_prefix_publish(&mut self, _ticket: u64) -> Result<()> {
        Ok(())
    }
    /// # Safety
    /// Private initialized Work storage, retained through every accepted Task,
    /// including quarantine. The adapter owns its writes until that Task fences.
    unsafe fn bind_batch_storage(&mut self, _storage: *mut Work, _capacity: usize) {}
    /// Load the Image's weights and initial state. The Instance is not ready
    /// until an activation Step fences.
    fn load(&mut self, image: &Image) -> Result<()>;
    /// Own one Request's prompt and output budget. A failure must leave no
    /// engine state behind.
    fn reserve(&mut self, work: Work, prompt: &[u32], output: u32) -> Result<()>;
    /// Prompt tokens a just reserved Request's model already holds, from a
    /// conversation it kept (Flash's turn checkpoint): the Request starts
    /// past them, as after a prefix restore. 0 for none.
    fn resumed(&self, work: Work) -> u32 {
        let _ = work;
        0
    }
    /// Metadata-only planning, before submission. Return a supported nonzero
    /// quantum at most requested. Fixed-quantum engines reject a different
    /// request; engines that support chunking implement replanning.
    fn prefill_quantum(&mut self, requested: u32, initial: u32, _work: &[Work]) -> Result<u32> {
        if requested != initial {
            return Err(Error::Invalid);
        }
        Ok(initial)
    }
    /// Freeze a selected prefix of Work/ready before posting. Original Work
    /// keeps Request prompt-count semantics; ready holds its exact progress.
    /// Return the selected count and whether its output is already complete.
    fn submit_batch(
        &mut self,
        _instance: u64,
        _live: u32,
        _phase: Phase,
        _work: &mut [Work],
        _output: &mut [u32],
        _ready: &mut [crate::engine::policy::batch::ReadyRequest],
    ) -> Result<(usize, bool)>;
    /// A Prefill Step may also carry decode-ready Requests, one row each,
    /// whose Work has position >= count and the last emitted token. Decode rows
    /// precede prompt rows, and both share the Image batch bound. Engines
    /// without this keep separate, alternating prefill and decode Steps.
    fn mixed_steps(&self) -> bool {
        false
    }
    /// The device channel this engine's Steps run on, or -1 when its Step may
    /// take the captured path. The owner ranks posts by it.
    fn channel(&self) -> i32 {
        -1
    }
    /// Nanoseconds the device reported it was busy with the last Op it fenced.
    /// 0 means it reported none, which is not the same as idle.
    fn device_busy_ns(&self) -> u64 {
        0
    }
    /// Poll a posted Step; `Ok(false)` while it runs. The default has no posted
    /// Step, so it fails.
    fn poll_batch(&mut self, _output: &mut [u32]) -> Result<bool> {
        Err(Error::State)
    }
    /// Read the next token for one already committed input (count = 1).
    /// This posts no work and creates no new completion or state publication.
    fn committed_output(&self, _work: Work) -> Result<Option<u32>> {
        Ok(None)
    }
    /// Retire a Request's reservation; only after every output was acknowledged.
    fn release(&mut self, work: Work) -> Result<()>;
    /// Abandon the current Step and placement after a device failure.
    fn discard_step(&mut self) {}
    /// Drop the Image's weights and channel; the caller has released every
    /// Request.
    fn unload(&mut self) -> Result<()>;
    /// Owner-issued empty-batch placement Step. Accepted moves remain owned
    /// until poll reports every copy and mapping fence, even on failure.
    fn post_placement(&mut self, _resident: bool) -> Result<u64> {
        Err(Error::State)
    }
    /// Poll the ticket `post_placement` returned; `Ok(false)` while copies and
    /// mappings are outstanding.
    fn poll_placement(&mut self, _ticket: u64) -> Result<bool> {
        Err(Error::State)
    }

    /// Reserve already owns the prompt. A provider retaining a key must use
    /// that owned copy or independent budgeted storage, never this call's slice.
    /// Pending tickets own the Image generation, destination and source lease.
    /// Miss guarantees a valid version-zero destination. Errors are uncertain
    /// and retain the Request; they never mean a cache miss.
    fn start_prefix_restore(
        &mut self,
        _work: Work,
        _prompt: &[u32],
        _scope: u64,
    ) -> Result<PrefixRestore> {
        Ok(PrefixRestore::Miss)
    }
    /// Pending must echo the exact nonzero ticket. Terminal receipts retire
    /// every data and mapping borrow before Core can dispatch this Request.
    /// A provider restoring its exclusive session bank also holds that bank's
    /// Step writer. Providers with independent destination banks leave this false.
    fn prefix_restore_serializes_steps(&self) -> bool {
        false
    }
    fn poll_prefix_restore(&mut self, _ticket: u64) -> Result<PrefixRestore> {
        Err(Error::State)
    }
    /// Cancellation requests retirement, not completion. Core keeps polling
    /// and retains every Request reservation until a terminal receipt.
    fn cancel_prefix_restore(&mut self, _ticket: u64) -> Result<()> {
        Err(Error::State)
    }

    /// Hide matching keys without releasing backing borrowed by old readers.
    fn invalidate_prefix(&mut self) -> Result<()> {
        Ok(())
    }

    /// Called once after the producing Step fenced. Pending retains the full
    /// Step, output and Request reservations until the exact terminal receipt.
    /// Skipped leaves any old key/backing intact. Errors retain and quarantine.
    fn start_prefix_publish(&mut self, _work: Work, _scope: u64) -> Result<PrefixPublish> {
        Ok(PrefixPublish::Skipped)
    }
    /// Echo the exact nonzero ticket while pending. Only Published/Skipped
    /// retire all source-bank, snapshot, data and mapping borrows. Cancellation
    /// drains this publication before the Request can be acknowledged.
    fn poll_prefix_publish(&mut self, _ticket: u64) -> Result<PrefixPublish> {
        Err(Error::State)
    }
}
