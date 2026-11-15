# System Image resources

`System::open` reads GPT and the MOSGPU01 catalogue from the actual retained
system namespace. All table/header/Slot storage is charged and pinned in the
same global ObjectMemory. Original boot RAM gets original Scope leases.
Failure returns the partial System, including its actual disk and DMA owners;
no Drop frees potentially active bytes.

`take_parts` transfers that same transport into the existing ExtentQueue and
DiskDevice, borrowing the same Scope/source pin. Payloads use Scope::payload
and the original Step fence; this factory does not bulk-read payloads, poll a
second loop or grant Ready. Metadata reads precede any transfer to the Step.
Depends on checked GPT, BootCatalogue, original RAM/direct-map setup and the
one platform disk queue. Run image_partition/boot_memory CPU checks plus the
kernel-feature check. Actual DMA, GPU restore and binding require guest first
use; kernel type/symbol checks alone do not qualify those boundaries.

`entry::ImageMetadata` now calls this actual loader and prints the original
System catalogue after its small metadata reads. It does not reinterpret the
NVMe MBR as MOSNAT01 or publish a model binding from a name. The original
System remains held for subsequent bootstrap and model activation.

`Initialize::poll` now runs from each existing entry owner pass. Its exact
charged Load/RAM-view frame follows actual payload/arena counts. Each original
Move has a real Step; only its whole completion permits bounded logical CRC.
Immutable Program/tokenizer payloads stay out of writable bootstrap RAM ports.
After all checks, Program parsing and arena views borrow these same owners.
The remaining GPU and Native stages are not logged as completed placeholders.

`Initialize::finish` seals only actual completed payloads; Initialized retains
the same source/Scope/frame and exports the unique Program plus arena views
to `platform::gpu::Restore`. Entry now calls Restore from those same owner
passes. No-GPU/preparation errors leave the control plane running while
retaining resources; they do not publish a model or NativeAcceptance success.
