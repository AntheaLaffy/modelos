# System Image activation

## What it is

`System::open` begins GPT and MOSGPU01 catalogue reads from the retained
system namespace; `System::poll` advances their DiskDevice/StepTicket once
per existing startup owner pass and admits metadata after the same Step fence.
The reread catalogue length must fit its retained header allocation before parsing. Array/header/Slot/extent storage is charged and pinned by
the same global ObjectMemory; original boot RAM uses original Scope pins.
Failures retain the same partial disk, metadata, Step and imported owners.
`System::open` and `Initialize::new` always return that owner; preparation
errors are reported by its first `poll`, using the same retained failure state.

`take_parts` hands the original queue to existing ExtentQueue/DiskDevice.
Entry advances `Initialize::poll` once per existing owner pass: original Move
and whole Step fence first, then at most4KiB logical CRC. Sector padding stays
retained but is not checksummed. `finish` seals only complete verified data.
`Initialized` retains every original owner and supplies the unique Program
and original arena aliases to `gpu::device::Restore`; immutable payloads
never enter its writable RAM ports. No second transport/owner loop or implicit
Drop reset/free exists. Header parse alone never publishes model Ready.

## Public interface

`System::{open, poll}`, `take_parts`, `Initialize::{poll, finish}`, `Initialized::tokenizer`.

## Depends on

Dependencies: actual read-only namespace, checked GPT/BootCatalogue, canonical
Memory/direct-map/CPU visibility, original disk and Engine Step. Test the touched
boot_memory/image_partition CPU subset plus kernel-feature build in the sole
canonical target. Actual import, NVMe DMA/aliases, GPU restore and native model
activation require guest first-use, not type checking or ELF symbol presence.

## Test

The sealed `Initialized::tokenizer` view uses the catalogue's original physical
destination and Scope pin, as the bootstrap Program does. It excludes sector padding and is
passed to the selected default Native Image, without another disk read.
The metadata handoff test also drives payload DMA and CRC through Initialize,
then checks the sealed tokenizer bytes for both 512-byte and 4KiB namespaces.

Small GPT/catalogue metadata reads share controller startup's existing
five-second elapsed-time cancellation policy. There is no poll-count limit.
An accepted command that expires retains its queue, Step, namespace pin and
original destination; failure records offset, bytes and elapsed time and cannot
grant initialized data. DMA writes directly to the retained array/catalogue
buffers; the small prefix reads reuse one block beside the Move cell. Payload
handoff takes the same queue only after metadata fencing and admission.
