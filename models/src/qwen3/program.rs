// SPDX-License-Identifier: MIT
//! Original Qwen calls -> private CB/QMD chain -> one Engine GPU Op.
//! No allocator, device submission, alternate owner loop or new GPU arithmetic.
use super::{
    native,
    Model,
};
use modelos_core::{engine::{Node, Op, Step},gpu::{
        self,
        execution::{Key, Submission},
        page_tables::Mapping,
    },image::modules::Registry,Work};
mod native_program;
mod staging;
type Result<T> = gpu::Result<T>;

// Qwen and Flash borrow the same device staging owner.
pub(crate) use modelos_core::gpu::program::overlap;
pub use modelos_core::gpu::program::Storage;
/// A continuation chunk produces hidden state, while the final greedy plan
/// produces token addresses. Neither represents CPU readback or KV Commit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Product {
    Hidden(u64),
    Tokens(u64),
}
/// Retains the admitted Image, all code/template entries and staging borrows.
/// It describes a complete Program, not a chain of per-layer host submissions.
pub struct Compiled<'a, 'image> {
    encoding: Encoding<'a, 'image>,
    storage: Storage<'a>,
    key: Key,
    batch: &'a [Work],
    reused: bool,
}
// The encoded command shape contains no Work, Version, KV assignment or
// borrowed mutable Forward/last-row record. It is never an executable Step.
struct Encoding<'a, 'image> {
    _model: &'a Model<'image>,
    registry: Registry<'a>,
    signature: Option<native::model::ForwardConfig>,
    root: u64,
    used: usize,
    words: usize,
    kernels: u32,
    product: Product,
    operands: &'a [&'a Mapping],
    roots: u32,
    copies: u32,
    input: Option<modelos_core::gpu::program::CopySlot>,
    timing: Option<u64>,
}
/// Current metadata publication, borrowed from the original input owners.
/// It is neither a tier Move nor an Op completion; the enclosing GPU Program
/// initializes this separate operand before any kernel consumes it.
pub(crate) struct InputUpload<'a> {
    pub source: modelos_core::gpu::checkpoint::MappedRange<'a>,
    pub destination: modelos_core::gpu::checkpoint::MappedRange<'a>,
    pub bytes: u32,
}
impl InputUpload<'_> {
    fn validate(&self, storage: &Storage<'_>, operands: &[&Mapping]) -> Result<()> {
        if self.bytes == 0 || u64::from(self.bytes) > self.source.bytes()
            || u64::from(self.bytes) > self.destination.bytes()
            || overlap(self.source, self.destination)
        { return Err(gpu::Error::Invalid); }
        for data in [self.source, self.destination] {
            if !operands.iter().any(|m| core::ptr::eq(*m, data.mapping()))
                || [storage.descriptors, storage.push, storage.signal].into_iter()
                    .chain(storage.descriptor_source).chain(storage.timing.map(|t|t.range())).any(|private| overlap(data, private))
            { return Err(gpu::Error::Invalid); }
        }
        Ok(())
    }
}
/// The same compiler's drained source/command storage and its optional last
/// decode encoding. They move together, so an encoding cannot acquire another
/// arena or retain an old Work. Only private owner code may unpack this value.
pub(crate) struct Idle<'a, 'image> {
    pub(crate) storage: Storage<'a>,
    encoding: Option<Encoding<'a, 'image>>,
}
impl<'a, 'image> Idle<'a, 'image> {
    pub(crate) fn new(storage: Storage<'a>) -> Self {
        Self { storage, encoding: None }
    }
}
impl<'a, 'image> Compiled<'a, 'image> {
    /// # Safety
    /// Every accepted reader is fenced, the owning Step drained and the
    /// Device's prepared Submission cleared. Only then may staging be reused.
    pub(crate) unsafe fn into_idle(self) -> Idle<'a, 'image> {
        Idle {
            storage: self.storage,
            encoding: if self.encoding.signature.is_some() { Some(self.encoding) } else { None },
        }
    }
    /// Whether this round reuses its same compiler's drained decode encoding.
    /// The original descriptor upload and final completion still run.
    pub fn encoding_reused(&self) -> bool { self.reused }
    pub fn root(&self) -> u64 {
        self.encoding.root
    }
    pub fn kernel_count(&self) -> u32 {
        self.encoding.kernels
    }
    pub fn product(&self) -> Product {
        self.encoding.product
    }
    pub fn root_count(&self) -> u32 {
        self.encoding.roots
    }
    pub fn copy_count(&self) -> u32 {
        self.encoding.copies
    }
    pub fn tokens_address(&self) -> Option<u64> {
        if let Product::Tokens(address) = self.encoding.product {
            Some(address)
        } else {
            None
        }
    }
    /// Used descriptor bytes transferred from the retained CPU source by this
    /// same Program; zero when descriptors already have coherent CPU aliases.
    pub fn descriptor_upload_bytes(&self) -> usize {
        if self.storage.descriptor_source.is_some() { self.encoding.used } else { 0 }
    }
    pub fn descriptor_bytes(&self) -> &[u8] {
        &self.storage.descriptor_bytes[..self.encoding.used]
    }
    pub fn push_words(&self) -> &[u32] {
        &self.storage.push_words[..self.encoding.words]
    }
    pub(crate) fn work(&self) -> &[Work] {
        self.batch
    }
    pub fn key(&self) -> Key {
        self.key
    }
    /// Program construction has completed. Engine still owns transfer-before-
    /// compute dependencies, cancellation, output readback and KV Commit.
    pub fn step(&self, id: u64, device: usize) -> modelos_core::Result<Step<'a, 1>> {
        Step::new(
            id,
            &[Node {
                device,
                op: Op::Gpu {
                    program: self.key.program,
                    segment: self.key.segment,
                    bindings: self.key.bindings,
                },
                after: &[],
            }],
            self.batch,
        )
    }
    /// # Safety
    /// The owner has published push bytes and producer sources at their exact
    /// coherent aliases. Descriptors/operands are initialized before their
    /// first reader, by an existing fence or this Program's explicit CE/acquire.
    /// signal_cpu is this signal's actual coherent CPU alias. All input/output,
    /// local pool and metadata objects stay mapped/initialized through release.
    /// No writer or teardown may run until the owning Step drains or actual
    /// reset recovery proves ownership ended; a timeout supplies no fence.
    pub unsafe fn submission<'b>(
        &'b self,
        mappings: &'b [&'b Mapping],
    ) -> modelos_core::Result<Submission<'b>> {
        self.submission_view(mappings)
    }
    /// The one Engine owner keeps this Compiled in its current round until
    /// the real GPU fence, and clears the Device's prepared view BEFORE reuse.
    /// External mappings/aliases are stable, so moving Compiled itself does
    /// not require a self-referential Submission or a second registry.
    pub(crate) unsafe fn owner_submission(
        &self,
        mappings: &'a [&'a Mapping],
    ) -> modelos_core::Result<Submission<'a>> {
        self.submission_view(mappings)
    }
    unsafe fn submission_view<'b>(
        &self,
        mappings: &'b [&'b Mapping],
    ) -> modelos_core::Result<Submission<'b>>
    where
        'a: 'b,
    {
        for required in [
            self.storage.descriptors.mapping(),
            self.storage.push.mapping(),
            self.storage.signal.mapping(),
        ]
        .into_iter()
        .chain(self.storage.descriptor_source.map(|source| source.mapping()))
        .chain(self.storage.timing.map(|t|t.range().mapping()))
        .chain(self.encoding.registry.entries.iter().map(|entry| entry.code()))
        .chain(self.encoding.registry.functions.iter().map(|function| function.code()))
        .chain(self.encoding.operands.iter().copied())
        {
            if !mappings.iter().any(|m| core::ptr::eq(*m, required)) {
                return Err(modelos_core::Error::Invalid);
            }
        }
        let submission=Submission::new(
            self.key,self.storage.push.address(),self.encoding.words as u32,
            self.storage.signal_cpu,self.storage.value,mappings)?;
        match self.storage.timing {Some(timing)=>submission.with_timing(timing),None=>Ok(submission)}
    }
}
impl Model<'_> {
    pub(crate) fn validate_registry(&self, registry: Registry<'_>) -> Result<()> {
        // An uploaded kernel can call any callable-only module admitted by
        // this Image. Retain the entire immutable function dependency set;
        // omitting one must not shorten the lifetime of linked call targets.
        for source in self.programs() {
            let source = source.map_err(|_| gpu::Error::Invalid)?;
            if source.function_only
                && registry
                    .functions
                    .iter()
                    .filter(|f| f.source() == source)
                    .count()
                    != 1
            {
                return Err(gpu::Error::Missing);
            }
        }
        for function in registry.functions {
            if self
                .program(function.source().role)
                .map_err(|_| gpu::Error::Missing)?
                != function.source()
            {
                return Err(gpu::Error::Invalid);
            }
            if registry.functions.iter().any(|other| {
                other.source().entry == function.source().entry && other.address() != function.address()
            }) {
                return Err(gpu::Error::Invalid);
            }
        }
        for entry in registry.entries {
            if self
                .program(entry.source().role)
                .map_err(|_| gpu::Error::Missing)?
                != entry.source()
            {
                return Err(gpu::Error::Invalid);
            }
        }
        Ok(())
    }
}
