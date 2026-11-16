# Image activation

`Activation::open` owns the selected Image reader and metadata. Body, Upload,
Code, Resources and Acceptance retain that Image and Instance through the
original DiskDevice/Move, MMU and GPU Steps. Failures retain their exact owners;
no timeout grants release or reset.

The public handoff is `bind_image_activation`. Engine publishes its registered
Instance Ready only after acceptance and initialization fences. The executable
supplies one `model::activation::Factory`; model-private contexts and arguments
stay in the model crate. Resources charges their declared extents without
naming an architecture.

Dependencies are Memory, Space/page tables, Channels, Step, immutable Image
views and OS model traits. ModelDisk binds all negotiated virtio queues and
DMAs directly into final pinned RAM. Body splits weights at hardware leaf-table
boundaries. Upload copies their complete coverage into the original VRAM target;
Body-to-Upload overlap is still unfinished.

One `disk_io_complete` record follows all Body read fences. It contains logical
transfer bytes (including caller sector padding), first accepted and last fenced
owner-clock instants, their interval and the sum of read-Step intervals. The
window includes owner scheduling and preparation between reads, excludes earlier
tokenizer parsing and later ELF validation/upload, and is never a gate.

Parking drains the idle runtime and retires GPU allocations in dependency order.
Body retains its charged pinned RAM within budget; reactivation validates the
same Object generations and rebuilds GPU state. Only actual allocation pressure
reclaims a drained parked Body and returns its original reader for disk reload.
RAM reactivation emits no new disk-read record. Failed or uncertain users block
release through their original Step ownership.

Test scoped Image/Program CPU cases and the freestanding role target; fixtures
emulate device completions. Existing guest records qualify Native disk and RAM
park cycles and both Qwen sizes on their recorded artifacts. New MQ and operand
publication need their own physical first use. Flash binding and pressure
fallback remain unqualified; CPU cases do not establish device DMA.
