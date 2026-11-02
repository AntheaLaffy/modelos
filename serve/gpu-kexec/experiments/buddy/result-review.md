# Result self-review

The preflight and complete admitted five-cell matrix are real VFIO/KVM runs.
All 17,920 token comparisons match the same oracle; 8,960 execute after kexec.
Three reclaim cells each hold/check/free 8 GiB while serving. Policy-off denies
capacity; corrupted source metadata is rejected with zero pages released and
also denies capacity. Original snapshot checksums/counts/queue-bit exclusions are
independently verified from archived bytes. Config/image/cubin hashes match
across cells. The first successful preflight is included; no executed GPU sample
is dropped. Canceled pre-GPU waiters and preparation failures are described.

This supports reclaiming source buddy-free pages, reducing the conservative RAM
reservation from 14.994 to median 2.182 GiB in this fixed instance. It does not
establish minimal GPU ownership, safe release of old GPU allocations, RM adoption,
full Request lifecycle, best-system throughput or service C2 acceptance. Warm
throughput remains effectively unchanged. Fill/scan costs are reported separately
and the slower arena-filled first-request pause is not hidden. No significance or
tail claim follows from N=3. Source DMA lifetime correctness is an assumption;
the bounded 8 GiB overwrite is evidence, not a universal proof. The next step
must address lifecycle or a real service boundary rather than repeat this matrix.

User forbids other agents, so this is explicitly self-review. Lane ownership
prevents editing global design/evaluation docs; any claims there should be updated
by the owning lane using this bounded result. Forwardported integrated Linux tree
is clearly separated from the exact measured source pins and not called tested.
