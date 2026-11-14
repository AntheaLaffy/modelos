# Disk object moves

DiskDevice executes the existing Step Move through one Rust BlockQueue.
ObjectMove retains the non-Copy ObjectMemory plan; data and queued flush must
finish before it publishes the destination. Unknown completion retains all
backings and DMA metadata. ExtentQueue remains the read-only source projection;
CacheQueue grants only an explicit exclusive writable namespace.

`nvme.rs` owns each controller queue's SQ/CQ, phase, CID and PRP-list geometry.
Queues borrow charged Object-backed DMA storage with independent CPU and bus
addresses. Their depth comes from that storage; no model or fixed request table
is compiled into the transport. Doorbell failures or foreign completions retain
ownership. Namespace data comes from Identify and an explicit selected NSID;
write permission is never inferred from unused sectors.

`NvmeBlockQueue` binds this queue into the same DiskDevice and ObjectMove path.
It supports aligned read, write and ordered queued flush. Unaligned Image
headers need an explicit owned RAM staging plan; peer bus addresses must come
from a proved BAR mapping, never from a GPU physical offset. The deleted C
role queue and opaque global cache wrappers are not compatibility paths.

Controller bring-up, byte-read staging and actual NVMe/BAR first use remain
unfinished. CPU queue fixtures cannot establish physical DMA or serving output.
