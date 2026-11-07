# Retired Linux experiment branches

The six historical Linux branches are retained at their exact tips under `archive/` tags in `yunwei37/linux`. Only `modelos/v6.18.57` carries kernel development. This retirement does not change the kernel pin, canonical Image, or either GPU serving path.

| Former branch | Archive tag | Tip | Disposition |
|---|---|---|---|
| `bare/nic` | [`archive/bare/nic`](https://github.com/yunwei37/linux/tree/archive/bare/nic) | `93d7dcd773100c1aed2e92c5627912756c823da3` | Already an ancestor of the kernel mainline. |
| `modelos/l2-dma-v6.18.57` | [`archive/modelos/l2-dma-v6.18.57`](https://github.com/yunwei37/linux/tree/archive/modelos/l2-dma-v6.18.57) | `d4b5060d62cdf472faa0c687c661828461904b31` | Historical RM experiment only; see the port audit below. |
| `modelos/l2-mmio-v6.18.57` | [`archive/modelos/l2-mmio-v6.18.57`](https://github.com/yunwei37/linux/tree/archive/modelos/l2-mmio-v6.18.57) | `ef14f305a8edabbd1757eb576d9bda681db891e7` | Historical RM experiment only; see the port audit below. |
| `modelos/l2-native-v6.18.57` | [`archive/modelos/l2-native-v6.18.57`](https://github.com/yunwei37/linux/tree/archive/modelos/l2-native-v6.18.57) | `6a108415b0178979ecf77b337cbe02581a78d65b` | Already an ancestor of the kernel mainline. |
| `modelos/l2-phase-v6.18.57` | [`archive/modelos/l2-phase-v6.18.57`](https://github.com/yunwei37/linux/tree/archive/modelos/l2-phase-v6.18.57) | `87c6adf32eb18c5f9179b80552935285d85953b8` | Historical RM experiment only; see the port audit below. |
| `modelos/l2-watchdog-v6.18.57` | [`archive/modelos/l2-watchdog-v6.18.57`](https://github.com/yunwei37/linux/tree/archive/modelos/l2-watchdog-v6.18.57) | `f6c0a9435b0f20b953bb181cbccb4845d9a955d1` | Historical RM experiment only; see the port audit below. |

The remaining DMA/MMIO/phase/watchdog changes operate on the retired `init/modelos_l1` RM consumer. The audit compared every unique commit and changed path against the current kernel mainline:

- DMA owns three RM virtual mappings, adds the fixed DPS graph executor and brackets upload/request RM RPC counters. Current serving instead uses the object/PTE owner in `serve/hw/runtime`, native launch descriptors and fenced copies in `serve/gpu-native`, and the source provider in `serve/engine/native-owner.c`. Porting the old allocations or executor would restore a second engine and an RM dependency.
- MMIO replaces the C661 RM doorbell mapping with a PCI BAR mapping. The active RM-free path already discovers BARs and rings the inherited channel directly (`serve/hw/m3/boot.c` and the native channel implementation). Its mechanism is retained without the old RM resource wrapper.
- Phase adds RM-traffic witness brackets around the old fixed consumer. These counters describe that historical experiment; they do not instrument the current RM-free owner.
- Watchdog adds a call to the NVIDIA-fork `modelos_rm_watchdog_probe` before old RM resource teardown. It is a bring-up attribution experiment, not recovery after a serving fault. It cannot satisfy feature 6 and is retained as history rather than linked back into ModelOS.

No unique runtime code requires porting. The native and captured paths remain supported by the one-image implementation. The archived reproduction scripts now clone the retained Linux tags; their existing immutable commit pins are unchanged. NVIDIA capture-fork branches and pinned control artifacts are untouched.
