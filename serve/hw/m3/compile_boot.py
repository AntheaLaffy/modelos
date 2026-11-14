#!/usr/bin/env python3
"""Compile paired GPU bootstrap records for the one ModelOS consumer.

Full bring-up ends at the ready-to-submit handoff and enters the owner runtime;
there is no separate integer-cubin profile. Partial FSP output remains an
offline protocol diagnostic. Firmware stays local. Repeated status reads become
final-value polls; interrupt observations and aperture readbacks stay reads.
Secure/system timer values are never replayed as old time.
"""

import argparse
import collections

import json
import struct
from pathlib import Path

H = struct.Struct("<QQQII")
OPERATION = struct.Struct("<IIQQ")
TIMERS = {0x118F54, 0x118F58, 0x9400, 0x9410, 0xBB0080, 0xBB0084}


def observation_register(address):
    # GB100 dev_vm.h: CPU_INTR_LEAF(i) is an asynchronous pending bitmap,
    # not a completion counter. intr_cpu_tu102.c reads it to choose handlers.
    # kern_bus_gb100.c: BAR0_WINDOW is the PRAMIN aperture selector; its
    # readback orders MMIO, rather than waiting for a historical selector.
    return address == 0x10FD40 or (0xB81000 <= address < 0xB81040 and address % 4 == 0)


def records(path):
    with path.open("rb") as f:
        serial = 0
        while h := f.read(H.size):
            s, t, a, k, n = H.unpack(h)
            assert s == serial + 1
            serial = s
            d = f.read(n)
            assert len(d) == n
            yield s, t, a, k, d



def private_domain(tape, peer, identity, root):
    """Derive this private root's scope from paired successful typed RPCs.

    This is NOT the vaSize output field. At the pinned NVIDIA implementation,
    vaspaceapiConstruct passes originalVaBase+originalVaSize-1 to the factory;
    _gvaspaceGpuStateConstruct rejects an excessive limit and retains a
    nonzero explicit base/limit for indexGPU_NEW, flags0. Admit only that exact
    supported constructor, matched to the compute channel's selected PDB.
    Source: gpu/mem_mgr/vaspace_api.c and mem_mgr/gpu_vaspace.c. The owner
    takes over this root, not adjacent physical VRAM or an RM allocator.
    """
    if not peer or not identity or not root:
        return None

    def observe(path):
        allocations, roots, replies = [], [], {}
        for _, _, address, kind, data in records(path):
            if kind == 11 and data == b"ready-to-submit":
                break
            if kind == 2 and len(data) >= 32:
                function, result, private, sequence = struct.unpack_from("<4I", data, 12)
                if sequence not in {x[0] for x in allocations} | {x[0] for x in roots}:
                    continue  # asynchronous events and unrelated clients are not acknowledgements
                if sequence in replies:
                    raise ValueError("Ambiguous private-root RPC reply")
                replies[sequence] = function, result, private
            if kind != 16 or address != 0x25 or len(data) < 88:
                continue
            packet = data[24:]
            function = struct.unpack_from("<I", packet, 12)[0]
            sequence = struct.unpack_from("<I", packet, 24)[0]
            client, parent, obj, cls = struct.unpack_from("<4I", packet, 32)
            if function == 0x67 and (client, obj) == identity and cls == 0x90F1:
                allocations.append((sequence, packet[64:120]))
            if function == 0x4C and client == identity[0]:
                # A resized/replaced directory needs a new scope contract.
                if obj in (0x80180E, 0x801813, 0x801814):
                    raise ValueError("Private-root scope changes after allocation")
                if parent == identity[1] and obj == 0x90F10106:
                    params = packet[72:]
                    if len(params) < 40:
                        raise ValueError("Short private-root directory contract")
                    page, low, high = struct.unpack_from("<3Q", params, 8)
                    count = struct.unpack_from("<I", params, 32)[0]
                    if not 0 < count <= 6 or len(params) < 40 + count * 24:
                        raise ValueError("Invalid private-root directory levels")
                    entries = [struct.unpack_from("<QQIB", params, 40 + i * 24)
                               for i in range(count)]
                    tops = [(a, size, space) for a, size, space, shift in entries if shift == 56]
                    if len(tops) != 1 or tops[0][1] != 16 or tops[0][2] not in (0, 1):
                        raise ValueError("Unsupported private-root directory format")
                    a, _, space = tops[0]
                    roots.append((sequence, (a, int(space == 1)), page, low, high))
        if not allocations:
            return None
        if len(allocations) != 1 or len(allocations[0][1]) != 56 or len(roots) != 1:
            raise ValueError("Ambiguous private-root allocation/directory")
        sequence, params = allocations[0]
        index, flags, size, internal_start, internal_limit, big, base, pasid = \
            struct.unpack("<IIQQQI4xQI4x", params)
        if (index, flags, base, size, internal_start, internal_limit, big, pasid) != \
                (0, 0, 4096, (1 << 47) - 4096, 0, 0, 0, 0):
            raise ValueError("Unsupported private-root scope constructor")
        rseq, selected, page, low, high = roots[0]
        if replies.get(sequence) != (0x67, 0, 0) or replies.get(rseq) != (0x4C, 0, 0):
            raise ValueError("Private-root allocation/directory did not succeed")
        if selected != root or not page or page & (page - 1) or \
                low & (page - 1) or (high + 1) & (page - 1) or \
                not base <= low <= high < base + size:
            raise ValueError("Private-root identity/reserved region differs")
        return (1, *identity, *root, base, size, low, high + 1 - low)

    left, right = observe(tape), observe(peer)
    if left != right:
        raise ValueError("Private-root scope differs between paired captures")
    return left


def native_fault_bindings(tape, peer, contexts):
    """Optional exact channel INST ownership from the same paired producer.

    Legacy NativeContextv2 stays288B. No binding is inferred from its PDB,
    token, BAR or allocation pattern. A present record needs its actual
    replay-root readback records; copy channels explicitly have roots0.
    """
    left=[(a,d) for _,_,a,k,d in records(tape) if k==43]
    right=[(a,d) for _,_,a,k,d in records(peer) if k==43] if peer else []
    if not left and not right:return {}
    if not peer or left!=right or len(left)!=len(contexts):
        raise ValueError('Unpaired native fault channel bindings')
    channels={c['channel']:c for c in contexts};result={};seen=[]
    writes={}
    peer_writes={(k,a):struct.unpack("<Q",d)[0] for _,_,a,k,d in records(peer) if k in (34,37) and len(d)==8}
    for _,_,a,k,d in records(tape):
        if k in (34,37) and len(d)==8:writes[k,a]=struct.unpack('<Q',d)[0]
    allocations=[(a,struct.unpack('<4Q',d)[0]) for _,_,a,k,d in records(tape) if k==13 and len(d)==32]
    for address,data in left:
        if address or len(data)!=48:raise ValueError('Invalid native fault binding extent')
        version,channel,instance,size,aperture,roots,owned,reserved=struct.unpack('<4Q4I',data)
        context=channels.get(channel)
        if (version!=1 or context is None or channel in result or not instance or instance&4095
            or size<0x208 or instance+size>1<<52 or aperture not in (0,2,3) or roots>65
            or owned!=1 or reserved or bool(roots)!=bool(context['compute_class'])):
            raise ValueError('Invalid native fault channel identity')
        if any(a==aperture and instance<p+n and p<instance+size for a,p,n in seen):
            raise ValueError('Aliased native channel instances')
        seen.append((aperture,instance,size))
        if aperture and not any(p<=instance and instance+size<=p+n for p,n in allocations):
            raise ValueError('Native fault instance has no producer allocation')
        if roots:
            kind=34 if aperture==0 else 37
            observed=[]
            for offset in [0x200,*[0x2a0+16*i for i in range(64)]]:
                if offset+8>size:continue
                value=writes.get((kind,instance+offset))
                if value is not None:
                    if peer_writes.get((kind,instance+offset))!=value:raise ValueError("Unpaired replay root readback")
                    if value&0x30!=0x30 or not value&0x000ffffffffff000:
                        raise ValueError('Unpublished native replay root')
                    observed.append(value)
            if len(observed)!=roots:raise ValueError('Native replay roots lack readback ownership')
        result[channel]=dict(version=version,channel=channel,instance=instance,bytes=size,
            aperture=aperture,roots=roots,owned=owned,reserved=reserved)
    return result


def native_context(tape, peer, owners, full):
    """Admit only paired, explicitly owned idle native channel handoffs.

    The first record is the channel that owns the producer placement; a second
    is the same client's other idle channel in the same TSG and VAS, with its
    own arena, error page and token; the final two are copy-engine channels (own TSGs, no compute objects). It is returned under "channels".
    """
    contexts = [(a, d) for _, _, a, k, d in records(tape) if k == 42]
    other = [(a, d) for _, _, a, k, d in records(peer) if k == 42] if peer else []
    if not contexts:
        native_fault_bindings(tape,peer,[])
        if other:
            raise ValueError("Unpaired native context")
        return None
    if not full or not peer or contexts != other or len(contexts) not in (1, 2, 3, 4):
        raise ValueError("Native context requires one to four equal records in full paired captures")
    if len(owners) != 1:
        raise ValueError("Invalid native context/owner record")
    owner_channel = struct.unpack("<8Q", owners[0][1])[7]
    # These CPU-visible pages must actually belong to a recorder allocation,
    # not merely fall in a reserved interval or resemble a free physical hole.
    allocations = [
        (a, struct.unpack("<4Q", d)[0])
        for _, _, a, k, d in records(tape)
        if k == 13 and len(d) == 32
    ]
    mappings = [
        struct.unpack("<2Q", d) for _, _, _, k, d in records(tape) if k == 6 and len(d) == 16
    ]
    results, seen = [], set()
    for index, (address, data) in enumerate(contexts):
        if address or len(data) != 36 * 8:
            raise ValueError("Invalid native context/owner record")
        values = struct.unpack("<36Q", data)
        version, client, device, subdevice, vas, channel, compute, token = values[:8]
        arena_va, arena_bytes = values[8:10]
        pages = values[10:26]
        (
            fifo_offset,
            entries,
            userd_offset,
            error_va,
            error_bytes,
            error_pa,
            doorbell,
            doorbell_bytes,
        ) = values[26:34]
        copy_class, copy_handle = values[34:]
        first = results[0] if results else None
        if (
            version != 2
            or any(not 0 < v <= 0xFFFFFFFF for v in (client, device, subdevice, vas, channel))
            or (compute != 0xCEC0 if index < 2 else compute != 0)   # copy-engine records have no compute object
            or not 0 < token < 0xFFFFFFFF
            or any(channel == r["channel"] or token == r["token"] for r in results)
            or (channel != owner_channel if first is None else (
                channel == first["channel"]
                or token == first["token"]
                or (client, device, subdevice, vas, doorbell)
                != tuple(first[k] for k in ("client", "device", "subdevice", "vas", "doorbell_physical"))))
            or arena_bytes != 65536
            or arena_va & 4095
            or not 0 < arena_va < (1 << 40)
            or arena_va + arena_bytes > (1 << 40)
            or fifo_offset != 0
            or entries != 1024
            or userd_offset != 8192
            or error_va != arena_va + arena_bytes
            or error_bytes != 4096
            or doorbell_bytes != 65536
            or doorbell & 4095
            or not doorbell
            or copy_class != 0xCAB5
            or not 0 < copy_handle <= 0xFFFFFFFF
            or copy_handle == channel
        ):
            raise ValueError("Unsupported native channel identity or geometry")
        for page in (*pages, error_pa):
            if (
                not page
                or page & 4095
                or not any(a <= page and page + 4096 <= a + size for a, size in allocations)
            ):
                raise ValueError("Native CPU page has no producer allocation")
        if len(set((*pages, error_pa))) != 17 or seen & set((*pages, error_pa)):
            raise ValueError("Aliased native queue/error pages")
        seen |= set((*pages, error_pa))
        if pages[1] != pages[0] + 4096:
            raise ValueError("Native FIFO CPU alias is not contiguous")
        if not any(
            physical <= doorbell and doorbell + doorbell_bytes <= physical + size
            for size, physical in mappings
        ):
            raise ValueError("Native doorbell has no recorded CPU mapping")
        results.append(dict(
            version=version,
            client=client,
            device=device,
            subdevice=subdevice,
            vas=vas,
            channel=channel,
            compute_class=compute,
            token=token,
            arena_va=arena_va,
            arena_bytes=arena_bytes,
            arena_pages=list(pages),
            fifo_offset=fifo_offset,
            fifo_entries=entries,
            userd_offset=userd_offset,
            error_va=error_va,
            error_bytes=error_bytes,
            error_physical=error_pa,
            doorbell_physical=doorbell,
            doorbell_bytes=doorbell_bytes,
            copy_class=copy_class,
            copy_handle=copy_handle,
            boundary="paired offline RM allocations; idle channel, no kernel launch",
        ))
    bindings=native_fault_bindings(tape,peer,results)
    for context in results:
        if context['channel'] in bindings:context['fault_binding']=bindings[context['channel']]
    if len(results) == 1:
        return results[0]
    return dict(results[0], channels=results)


def compile(
    tape, out, full=False, peer=None, skip_3d=False, literal_reads=False, fault_capture=False
):
    out.parent.mkdir(parents=True, exist_ok=True)
    stats = collections.Counter()
    reads = {}
    ops = 0
    pages = {}
    booted = False
    transport = False
    clock = {}
    store_index = 0
    changed_stores = set()
    if peer:
        left = [(a, d) for s, t, a, k, d in records(tape) if k == 20]
        right = [(a, d) for s, t, a, k, d in records(peer) if k == 20]
        assert len(left) == len(right)
        for i, (a, b) in enumerate(zip(left, right)):
            assert a[0] == b[0] and len(a[1]) == len(b[1])
            if a != b:
                changed_stores.add(i)
        gpu_left = [(a, d) for s, t, a, k, d in records(tape) if k == 32]
        gpu_right = [(a, d) for s, t, a, k, d in records(peer) if k == 32]
        assert gpu_left == gpu_right, "Untyped varying GPU BAR bulk stores"
        surface_left = [(a, d) for s, t, a, k, d in records(tape) if k == 34]
        surface_right = [(a, d) for s, t, a, k, d in records(peer) if k == 34]
        assert surface_left == surface_right, "Untyped varying physical GPU surface writes"
        sys_left = [(a, d) for s, t, a, k, d in records(tape) if k == 37]
        sys_right = [(a, d) for s, t, a, k, d in records(peer) if k == 37]
        assert sys_left == sys_right, "Untyped varying physical SYS surface writes"
        copies_left = [(a, d) for s, t, a, k, d in records(tape) if k == 38]
        copies_right = [(a, d) for s, t, a, k, d in records(peer) if k == 38]
        assert copies_left == copies_right, "Untyped varying physical memory copy operations"
    owners = [(a, d) for s, t, a, k, d in records(tape) if k == 41]
    if owners:
        assert len(owners) == 1 and owners[0][0] == 0 and len(owners[0][1]) == 64, (
            "Invalid owner placement record"
        )
        version, physical, size, va, va_size, fb_handle, va_handle, channel = struct.unpack(
            "<8Q", owners[0][1]
        )
        assert version == 1 and fb_handle and va_handle and channel, (
            "Missing producer ownership identity"
        )
        assert (
            size
            and not (physical & 4095 or size & 4095)
            and physical < (32 << 30)
            and size <= (32 << 30) - physical
        ), "Invalid FB reservation"
        assert (
            va_size
            and not (va & 4095 or va_size & 4095)
            and va < (1 << 57)
            and va_size <= (1 << 57) - va
        ), "Invalid VA reservation"
        assert peer and owners == [(a, d) for s, t, a, k, d in records(peer) if k == 41], (
            "Owner placement differs between producer captures"
        )
    elif peer:
        assert not any(k == 41 for s, t, a, k, d in records(peer)), "Unpaired owner placement"
    native = native_context(tape, peer, owners, full)
    snapshots = [(a, d) for s, t, a, k, d in records(tape) if k == 22]
    peer_snapshots = [(a, d) for s, t, a, k, d in records(peer) if k == 22] if peer else []
    assert len(snapshots) == len(peer_snapshots)
    for left, right in zip(snapshots, peer_snapshots):
        assert left[0] == right[0] and len(left[1]) == len(right[1])
    model_start = min((a for a, d in snapshots), default=0)
    model_end = max((a + len(d) for a, d in snapshots), default=0)
    model = bytearray(model_end - model_start)
    snapshot_index = 0
    missing_input_bytes = 0
    ignored_unmap_bytes = 0
    root_peer = {a: d for s, t, a, k, d in records(peer) if k == 33} if peer else {}
    vas_roots = {}
    contexts = {}
    channels = {}
    model_root = None
    model_vas = None
    domain = None
    actual_frames = any(k == 16 for s, t, a, k, d in records(tape))
    pci_cycles = any(k == 17 for s, t, a, k, d in records(tape))
    omitted = set()
    warmup_objects = set()
    watchdog_clients = set()
    if skip_3d:
        for s, t, a, k, d in records(tape):
            if k != 16 or a != 0x25:
                continue
            p = d[24:]
            function = struct.unpack_from("<I", p, 12)[0]
            sequence = struct.unpack_from("<I", p, 24)[0]
            if function == 0x67 and struct.unpack_from("<I", p, 44)[0] == 0xCE97:
                client, obj = struct.unpack_from("<I", p, 32)[0], struct.unpack_from("<I", p, 40)[0]
                warmup_objects.add((client, obj))
                omitted.add(sequence)
            elif (
                function == 0xA
                and (struct.unpack_from("<I", p, 32)[0], struct.unpack_from("<I", p, 40)[0])
                in warmup_objects
            ):
                omitted.add(sequence)
        assert len(omitted) == 2, ("expected exactly one optional 3D alloc/free pair", omitted)
        for s, t, a, k, d in records(tape):
            if k == 16 and a == 0x25:
                p = d[24:]
                if (
                    struct.unpack_from("<I", p, 12)[0] == 0x67
                    and struct.unpack_from("<I", p, 44)[0] == 0x902D
                ):
                    assert struct.unpack_from("<I", p, 36)[0] == 0x31415900, (
                        "not the RM watchdog channel"
                    )
                    watchdog_clients.add(struct.unpack_from("<I", p, 32)[0])
        assert len(watchdog_clients) == 1, watchdog_clients
        for s, t, a, k, d in records(tape):
            if (
                k == 16
                and a == 0x25
                and struct.unpack_from("<I", d, 24 + 32)[0] in watchdog_clients
            ):
                omitted.add(struct.unpack_from("<I", d, 24 + 24)[0])
    with out.open("wb") as f:

        def op(k, a=0, v=0, d=b""):
            nonlocal ops
            f.write(OPERATION.pack(k, len(d), a, v))
            f.write(d)
            stats[str(k)] += 1
            ops += 1
            if k in (3, 13) and d and a < model_end and a + len(d) > model_start:
                begin = max(a, model_start)
                end = min(a + len(d), model_end)
                model[begin - model_start : end - model_start] = d[begin - a : end - a]

        def flush():
            for a, (v, count) in reads.items():
                if observation_register(a):
                    if not literal_reads:
                        op(17, a)
                    continue
                # RM's kbifEnableNoSnoop_GB100 uses PCI config cycles, outside the MMIO
                # hooks. NV_EP_PCFGM aliases that config here. Restore the missing typed
                # operation, then retain its observed verification; do not skip the poll.
                if full and not pci_cycles and a == 0x92068 and count > 1 and not (v & 0x800):
                    op(9)
                # Single reads often derive later literal writes rather than gate progress.
                # Queue/FSP ready loops are repeated. Do not wait for past time/counters.
                if (
                    count > 1
                    and a not in TIMERS
                    and not (full and a in {0x110C00, 0x110C04, 0x110C80, 0x110C84})
                ):
                    op(2, a, v)
            reads.clear()

        for s, t, a, k, d in records(tape):
            if k == 3:
                (v,) = struct.unpack("<I", d)
                if a in TIMERS:
                    clock[a] = v
                # FSP EMEMD is an auto-incrementing read port. Each read consumes one
                # word; it must never be treated as a retryable status register.
                if a == 0x8F2AC4:
                    flush()
                    op(7, a, v)
                    continue
                if literal_reads:
                    op(17, a)
                old = reads.get(a, (0, 0))
                reads[a] = (v, old[1] + 1)
                continue
            if k == 8:
                va, pa = struct.unpack("<QQ", d)
                pages[va] = pa
                continue
            if k == 11 and b"before-fsp" in d:
                booted = True
            if k == 11 and d == b"ready-to-submit" and full:
                flush()
                if native and model_root is None:
                    raise ValueError("Native context has no recorded model page-table root")
                if model_root is not None:
                    op(27, model_root[0], model_root[1])
                    domain = private_domain(tape, peer, model_vas, model_root)
                    if domain:
                        op(31, 0, 0, struct.pack("<9Q", *domain))
                if native:
                    # The consumer receives exactly the admitted paired record,
                    # rather than consulting a separate historical Image table.
                    for context in (d for _, _, _, k, d in records(tape) if k == 42):
                        op(30, 0, 0, context)
                    for binding in (d for _,_,_,k,d in records(tape) if k==43):
                        op(32,0,0,binding)
                op(28)
                break
            if k in (
                4,
                5,
                7,
                15,
                16,
                17,
                18,
                20,
                22,
                26,
                28,
                29,
                32,
                33,
                34,
                37,
                38,
                41,
                43,
                1,
                9,
                2,
                10,
            ):
                flush()
            if k == 4:
                (v,) = struct.unpack("<I", d)
                if full and transport and a in {0x110C00, 0x110C04, 0x110C80, 0x110C84}:
                    continue
                if a == 0x118DF8:
                    op(6)  # live wallclock minus secure GPU timer, both words
                elif a != 0x118DF4:
                    op(1, a, v)
            elif k in (5, 15):
                op(3, a, 0, d)
            elif full and k == 7 and booted:
                # Unmap is not a CPU write. Firmware may already have modified this
                # memory. Restoring its final captured bytes can overwrite fresh GSP
                # state. Initial RAM, observed CPU stores and pre-consumer invariant DMA
                # inputs carry writes; an unmap snapshot carries observation only.
                ignored_unmap_bytes += len(d)
            elif k == 16:
                assert len(d) % 4096 == 0 and struct.unpack_from("<I", d)[0] == 0x4D435450
                if a == 0x25 and struct.unpack_from("<I", d, 24 + 24)[0] in omitted:
                    continue
                if a == 0x25:
                    packet = d[24:]
                    function = struct.unpack_from("<I", packet, 12)[0]
                    client, parent, obj, cls = struct.unpack_from("<4I", packet, 32)
                    if function == 0x4C and obj == 0x90F10106:
                        params = packet[72:]
                        count = struct.unpack_from("<I", params, 32)[0]
                        for level in range(count):
                            offset = 40 + level * 24
                            if params[offset + 20] == 56:
                                address = struct.unpack_from("<Q", params, offset)[0]
                                space = struct.unpack_from("<I", params, offset + 16)[0]
                                assert space in (0, 1), "Unsupported seed PDB aperture"
                                vas_roots[client, parent] = (address, int(space == 1))
                    elif function == 0x67:
                        if cls == 0x9067:
                            contexts[client, obj] = struct.unpack_from("<I", packet, 64)[0]
                        elif cls == 0xC96F:
                            channels[client, obj] = struct.unpack_from("<I", packet, 64 + 24)[0]
                        elif cls == 0xCEC0 and (client, parent) in channels:
                            context = channels[client, parent]
                            va = contexts.get((client, context))
                            if va is not None:
                                model_vas = (client, va)
                                model_root = vas_roots.get(model_vas)
                if (
                    a == 0x25
                    and struct.unpack_from("<I", d, 24 + 12)[0] == 0x67
                    and struct.unpack_from("<I", d, 24 + 44)[0] in (0xCE97, 0x902D, 0xCEC0)
                    and model_end > model_start
                ):
                    op(16, model_start, model_end - model_start)
                if (
                    fault_capture
                    and a == 0x25
                    and struct.unpack_from("<I", d, 24 + 12)[0] == 0x67
                    and struct.unpack_from("<I", d, 24 + 44)[0] == 0xCE97
                ):
                    op(21, 0, int(fault_capture == "unbuffered"))
                op(10, a, 0, d)
                transport = True
            elif k == 17:
                bdf, width, value = struct.unpack("<3Q", d)
                op(11, a, width, struct.pack("<QQ", bdf, value))
            elif k == 41:
                if full:
                    op(29, 0, 0, d)
            elif k == 26:
                op(18, a, 0, d)
            elif k == 28:
                if len(d) == 4 and a >= 0x80000000 and a - 0x80000000 in TIMERS:
                    clock[a - 0x80000000] = struct.unpack("<I", d)[0]
                op(19, a, len(d))
            elif k == 29:
                op(20, a, 0, d)
            elif k == 32:
                op(13, a, 0, d)
            elif k == 33 and root_peer.get(a) == d:
                op(22, a, 0, d)
            elif k == 34:
                op(23, a, 0, d)
            elif k == 37:
                op(13, a, 0, d)
            elif k == 38:
                op(24, a, 0, d)
            elif k == 20:
                if store_index in changed_stores:
                    assert len(d) == 4, ("untyped varying store", store_index, len(d))
                    (value,) = struct.unpack("<I", d)
                    source = next((r for r in (0xBB0080, 0xBB0084) if clock.get(r) == value), None)
                    assert source is not None, (
                        "untyped varying store",
                        store_index,
                        hex(a),
                        hex(value),
                    )
                    op(14, a, source)
                else:
                    op(13, a, 0, d)
                store_index += 1
            elif k == 22:
                # Admit only invariant inputs not already produced by the ordered RAM
                # and CPU-write records. Never replace differing times/device outputs.
                other = peer_snapshots[snapshot_index][1]
                snapshot_index += 1
                run = None
                if d == model[a - model_start : a - model_start + len(d)]:
                    continue
                for off in range(0, len(d), 4):
                    word = d[off : off + 4]
                    invariant = word == other[off : off + 4]
                    absent = (
                        word != model[a + off - model_start : a + off - model_start + len(word)]
                    )
                    if invariant and absent:
                        if run is None:
                            run = off
                    elif run is not None:
                        op(13, a + run, 0, d[run:off])
                        missing_input_bytes += off - run
                        run = None
                if run is not None:
                    op(13, a + run, 0, d[run:])
                    missing_input_bytes += len(d) - run
            elif not actual_frames and (k == 9 or (full and k == 1)):
                op(4, a, 0, d)
                transport = True
            elif k == 2 or (full and k == 10):
                if k == 2 and struct.unpack_from("<I", d, 24)[0] in omitted:
                    continue
                op(5, a, 0, d)
                if not full:
                    break
        else:
            raise ValueError("No first GSP event")
        op(0)
    meta = dict(role='RM-free protocol diagnostic; not cubin checkpoint', full_protocol=full, omitted_optional_sequences=sorted(omitted), watchdog_clients=[hex(c) for c in sorted(watchdog_clients)], snapshot_invariant_missing_bytes=missing_input_bytes, ignored_unmap_observation_bytes=ignored_unmap_bytes, literal_mmio_reads=literal_reads, fault_capture=fault_capture, native_context=native, private_domain=domain, operations=ops, op_counts=stats, bytes=out.stat().st_size)
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tape", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    print(json.dumps(compile(a.tape, a.output)))
