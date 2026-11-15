# SPDX-License-Identifier: MIT
"""Named bring-up instructions. Capture import is offline; image builds only emit.

The private bundle separates instructions from firmware/opaque initial bytes.
Unknown contents remain explicitly counted, including known register accesses
whose values implement an as-yet undecoded memory programming sequence.
"""

from contextlib import nullcontext
import collections
import gzip
import json
import re
import struct
from pathlib import Path

OP = struct.Struct("<IIQQ")
RM_PIN = "229880ff3150f3ea897aba9bb2192a5b9fb0bc29"
RM_URL = "https://github.com/yunwei37/open-gpu-kernel-modules/blob/" + RM_PIN + "/"
RPC_SOURCE = "src/nvidia/inc/kernel/vgpu/rpc_global_enums.h"
RPC_IMPL = "src/nvidia/src/kernel/vgpu/rpc.c"
BUS_SOURCE = "src/nvidia/src/kernel/gpu/bus/arch/blackwell/kern_bus_gb100.c"
FSP_SOURCE = "src/nvidia/src/kernel/gpu/fsp/arch/blackwell/kern_fsp_gb100.c"
GSP_SOURCE = "src/nvidia/src/kernel/gpu/gsp/message_queue_cpu.c"
DEFAULTS = dict(
    sys_low=0x40000000,
    sys_high=0x400000000,
    bar0=0x80000000,
    bar2=0x380000000000,
    vram_bytes=32 << 30,
    gpu_id=0x2B85,
    firmware="615.78.08",
    plan_base=0x200000000,
)


def operations(path):
    with Path(path).open("rb") as stream:
        while header := stream.read(OP.size):
            if len(header) != OP.size:
                raise ValueError("Truncated operation header")
            kind, size, address, value = OP.unpack(header)
            data = stream.read(size)
            if len(data) != size:
                raise ValueError("Truncated operation payload")
            yield kind, address, value, data


def definitions(driver):
    """Resolve published register arrays, RPCs, classes and control IDs once."""
    registers, constants, functions = {}, {}, {}
    published = driver / "src/common/inc/swref/published"
    # Specific Blackwell headers take precedence over inherited register maps.
    for arch in [
        "blackwell/gb202",
        "blackwell/gb100",
        "hopper/gh100",
        "ampere/ga102",
        "turing/tu102",
    ]:
        for path in sorted((published / arch).glob("*.h")):
            text = path.read_text()
            sizes = dict(re.findall(r"#define\s+(\w+)__SIZE_1\s+(\d+)\b", text))
            for line, row in enumerate(text.splitlines(), 1):
                match = re.match(r"#define\s+(\w+)(\(i\))?\s+(.+?)\s*/\* [RW-]{2,3}4[RA] \*/", row)
                if not match:
                    continue
                name, array, expression = match.groups()
                if not re.fullmatch(r"[0-9a-fA-Fxi\s()+*<>|&~\-]+", expression):
                    continue
                for index in range(min(int(sizes.get(name, "1")), 4096) if array else 1):
                    address = eval(expression, {"__builtins__": {}}, {"i": index})
                    if name.startswith("NV_PFALCON_"):
                        registers.setdefault(
                            0x110000 + address,
                            ("GSP." + name, str(path.relative_to(driver)) + f"#L{line}"),
                        )
                        continue
                    if name.startswith("NV_VIRTUAL_FUNCTION_PRIV_"):
                        address += 0xB80000
                    if 0 <= address < 0x1000000:
                        registers.setdefault(
                            address,
                            (
                                name + (f"[{index}]" if array else ""),
                                str(path.relative_to(driver)) + f"#L{line}",
                            ),
                        )
    for directory in ["src/common/sdk/nvidia/inc", "src/nvidia/inc"]:
        for path in (driver / directory).rglob("*.h"):
            for line, row in enumerate(path.read_text(errors="replace").splitlines(), 1):
                match = re.match(
                    r"#define\s+(\w+)\s+\(?\s*(0x[0-9a-fA-F]+)[uUlL]*\s*\)?\s*(?:/\*.*)?$", row
                )
                if match:
                    name, value = match.groups()
                    constants.setdefault(int(value, 16), []).append(
                        (name, str(path.relative_to(driver)) + f"#L{line}")
                    )
    for line, row in enumerate((driver / RPC_SOURCE).read_text().splitlines(), 1):
        match = re.search(r"(?:X\(\w+,\s*|E\()(\w+),\s*(0x[0-9a-fA-F]+|\d+)\)", row)
        if match:
            functions[int(match[2], 0)] = (match[1], RPC_SOURCE + f"#L{line}")
    return registers, constants, functions


def reference(address, kind):
    # Only fields whose address space is defined by the opcode are symbolic.
    spaces = [("sys_low", 512 << 20), ("sys_high", 2 << 30)] if kind in (3, 13, 14, 16) else []
    if kind in (18, 19):
        spaces = [("bar0", 64 << 20), ("bar2", 32 << 30)]
    for parameter, size in spaces:
        if DEFAULTS[parameter] <= address < DEFAULTS[parameter] + size:
            return [parameter, address - DEFAULTS[parameter]]
    return address


def import_capture(capture, directory, driver):
    """Package a retained capture in the selected named bootstrap directory.

    The caller holds the canonical build writer while replacing generated
    objects. Original tapes and the retained typed capture are never changed.
    """
    capture, directory, driver = map(Path, (capture, directory, driver))
    directory.mkdir(parents=True, exist_ok=True)
    registers, constants, functions = definitions(driver)
    catalog, counts = {}, collections.Counter()
    payload_path, code_path = directory / "data.bin", directory / "instructions.jsonl.gz"

    def constant(value, prefix):
        return next(
            (
                (n, s)
                for n, s in constants.get(value, [])
                if (
                    "_CTRL_CMD_" in n
                    if prefix
                    else (match := re.search(r"/class/cl([0-9a-fA-F]+)\.h#", s))
                    and int(match[1], 16) == value
                )
            ),
            (f"UNEXPLAINED_{value:x}", RPC_IMPL),
        )

    def describe(kind, address, value, data):
        if kind in (1, 2, 7, 17):
            action = {1: "write", 2: "poll", 7: "consume", 17: "read"}[kind]
            if 0x700000 <= address <= 0x7FFFFF:
                return (
                    f"{action}.NV_PRAMIN",
                    "vram-and-page-tables",
                    "PRAMIN aperture access; destination selected by BAR0_WINDOW; contents unexplained",
                    "src/common/inc/swref/published/blackwell/gb202/dev_ram.h#L27",
                    False,
                )
            name, source = registers.get(address, (f"UNEXPLAINED_{address:x}", ""))
            phase = (
                "fsp-firmware"
                if "PFSP" in name
                else "gsp-queues"
                if "PGSP" in name
                else "vram-and-page-tables"
                if 0xB83000 <= address < 0xB84000
                else "registers-and-interrupts"
            )
            return (
                f"{action}.{name}",
                phase,
                f"{action} {name}; retain ordering and captured value",
                source,
                bool(source),
            )
        if kind in (5, 10):
            offset = 24 if kind == 10 else 0
            if len(data) < offset + 32:
                raise ValueError("Short RPC header")
            function = struct.unpack_from("<I", data, offset + 12)[0]
            name, source = functions.get(function, (f"UNEXPLAINED_{function:x}", RPC_SOURCE))
            detail, extra = "", ""
            if kind == 10 and address == 0x26:
                name, source = "FSP_GSP_BOOT", FSP_SOURCE
            elif len(data) >= offset + 48 and function in (0x67, 0x4C):
                field = offset + (44 if function == 0x67 else 40)
                identifier = struct.unpack_from("<I", data, field)[0]
                detail, extra = constant(identifier, "NV" if function == 0x4C else "")
                detail = "." + detail
            phase = "channels-engines-contexts" if function in (0x67, 0xA, 4) else "gsp-rpc"
            return (
                ("send." if kind == 10 else "verify.") + name + detail,
                phase,
                "Submit MCTP frame to live queue"
                if kind == 10
                else "Compare live GSP reply/event byte for byte",
                source + (";" + extra if extra else ""),
                "UNEXPLAINED" not in name + detail,
            )
        table = {
            0: ("end", "handoff", "End instruction stream", "serve/hw/m3/boot.c", True),
            3: (
                "initialize-sys",
                "sys-and-firmware-loads",
                "Initialize reserved SYS bytes; embedded firmware/CPU pointers not fully decoded",
                GSP_SOURCE,
                False,
            ),
            6: (
                "set-live-timer-offset",
                "registers-and-interrupts",
                "Wall clock minus current secure GPU timer; never captured time",
                "src/nvidia/src/kernel/gpu/timer/arch/hopper/timer_gh100.c",
                True,
            ),
            11: (
                "pci-config-write",
                "pci-and-bars",
                "Write width-qualified PCI configuration at the recorded BDF",
                BUS_SOURCE,
                True,
            ),
            13: (
                "cpu-store",
                "sys-and-firmware-loads",
                "Ordered CPU SYS store; content/embedded pointers not fully decoded",
                GSP_SOURCE,
                False,
            ),
            14: (
                "store-live-timer",
                "sys-and-firmware-loads",
                "Store a coherent live GPU timer pair into SYS",
                "serve/hw/m3/boot.c",
                True,
            ),
            16: (
                "publish-dma-inputs",
                "channels-engines-contexts",
                "Flush CPU cache before firmware consumes DMA inputs",
                GSP_SOURCE,
                True,
            ),
            18: (
                "bar-write",
                "pci-and-bars",
                "Width-qualified physical BAR write",
                BUS_SOURCE,
                True,
            ),
            19: (
                "bar-read",
                "pci-and-bars",
                "Ordering read through physical BAR mapping",
                BUS_SOURCE,
                True,
            ),
            20: (
                "check-fault-put",
                "vram-and-page-tables",
                "Verify live fault buffer PUT at RPC boundary; never restore GPU output",
                "serve/hw/m3/boot.c",
                True,
            ),
            22: (
                "observe-root",
                "vram-and-page-tables",
                "Observe live VRAM root; diagnostic compares first word without restoring it",
                "serve/hw/m3/boot.c",
                True,
            ),
            23: (
                "vram-store",
                "vram-and-page-tables",
                "Physical PRAMIN store/flush; page-table/context content not fully decoded",
                BUS_SOURCE,
                False,
            ),
            24: (
                "copy-live-physical",
                "vram-and-page-tables",
                "Copy live physical source with explicit SYS/VRAM apertures; never snapshot substitute",
                "serve/hw/m3/boot.c",
                True,
            ),
            27: (
                "model-page-directory",
                "handoff",
                "Publish model PDB address/aperture to OS page-table writer",
                "kernels/capture/replay.py",
                True,
            ),
            28: (
                "start-owner",
                "handoff",
                "Enter GPU owner after protocol checks",
                "serve/hw/m3/boot.c",
                True,
            ),
            29: (
                "producer-owned-placement",
                "handoff",
                "Publish producer allocated VRAM/VA extent and owning channel",
                "serve/hw/m3/placement.h",
                True,
            ),
            30: (
                "native-idle-context",
                "handoff",
                "Publish paired explicitly owned idle native channel",
                "serve/hw/m3/native-context.h",
                True,
            ),
            31: (
                "private-root-image-domain",
                "handoff",
                "Paired successful private VAS constructor and matching PDB; protect server PDE range",
                "kernels/capture/replay.py",
                True,
            ),
        }
        if kind not in table:
            raise ValueError(f"Unsupported operation {kind}")
        if kind in (3, 13) and not any(data):
            return (
                "clear-reserved-sys",
                "sys-and-firmware-loads",
                "Clear reserved SYS memory to zero",
                GSP_SOURCE,
                True,
            )
        return table[kind]

    with payload_path.open("wb") as payload, gzip.open(code_path, "wt", compresslevel=6) as code:
        for kind, address, value, data in operations(capture):
            name, phase, meaning, source, explained = describe(kind, address, value, data)
            key = str(kind) + ":" + name
            catalog.setdefault(
                key,
                dict(
                    kind=kind,
                    name=name,
                    phase=phase,
                    meaning=meaning,
                    source=source,
                    explained=explained,
                ),
            )
            counts[key] += 1

            def store(data):
                if not data or not any(data):
                    return ["zero", len(data)]
                if len(data) <= 64:
                    return ["hex", data.hex()]
                offset = payload.tell()
                payload.write(data)
                return ["blob", offset, len(data)]

            if kind in (5, 10) and not (kind == 10 and address == 0x26):
                offset = 24 if kind == 10 else 0
                fields = dict(
                    zip(
                        (
                            "version",
                            "signature",
                            "length",
                            "function",
                            "result",
                            "private_result",
                            "sequence",
                            "gfid",
                        ),
                        struct.unpack_from("<8I", data, offset),
                    )
                )
                catalog[key]["function"] = fields.pop("function")
                content = ["rpc", data[:offset].hex(), fields, store(data[offset + 32 :])]
            else:
                content = store(data)
            code.write(
                json.dumps([key, reference(address, kind), value, content], separators=(",", ":"))
                + "\n"
            )
    manifest = dict(
        version=2,
        rm_commit=RM_PIN,
        parameters=DEFAULTS,
        captured_reference=str(capture.resolve()),
        catalog=catalog,
        counts=counts,
        files=[dict(file=p.name, bytes=p.stat().st_size) for p in [payload_path, code_path]],
        unresolved="SYS/firmware embedded pointers, PRAMIN/table/context values; arbitrary firmware/GPU replacement requires decoding these fields",
    )
    (directory / "program.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def emit(directory, output, parameters=None):
    """Generate image input solely from named instructions and declared blobs."""
    directory = Path(directory)
    destination = None if hasattr(output, "write") else Path(output)
    manifest = json.loads((directory / "program.json").read_text())
    if manifest["version"] != 2:
        raise ValueError("Unknown named program version")
    if {row["file"] for row in manifest["files"]} != {"data.bin", "instructions.jsonl.gz"}:
        raise ValueError("Incomplete named program inputs")
    for row in manifest["files"]:
        path = directory / row["file"]
        if path.is_symlink() or path.stat().st_size != row["bytes"]:
            raise ValueError("Changed named program input: " + row["file"])
    params = dict(manifest["parameters"])
    if parameters:
        if parameters.keys() - params.keys():
            raise ValueError("Unknown bring-up parameter")
        params.update(parameters)
    # Never numerically scan opaque bytes for something resembling a pointer.
    for name in ("sys_low", "sys_high", "firmware"):
        if params[name] != manifest["parameters"][name]:
            raise ValueError(
                "Unexplained embedded references require a new decoded bundle: " + name
            )
    if not 0 < params["gpu_id"] <= 0xFFFF or not 0 < params["vram_bytes"] <= 1 << 40:
        raise ValueError("Invalid GPU identity/capacity")
    if any(not isinstance(params[n], int) or not 0 < params[n] < 1 << 64 or params[n] & 4095
           for n in ("bar0", "bar2")) or params["bar0"] == params["bar2"]:
        raise ValueError("Invalid GPU BAR parameters")
    if params["plan_base"] & 4095 or not 0 < params["plan_base"] < 32 << 30:
        raise ValueError("Invalid reserved plan base")
    if destination is not None:
        destination.parent.mkdir(parents=True, exist_ok=True)
    counts = collections.Counter()
    bdf = None
    with (
        (directory / "data.bin").open("rb") as blobs,
        gzip.open(directory / "instructions.jsonl.gz", "rt") as code,
        (destination.open("wb") if destination is not None else nullcontext(output)) as stream,
    ):
        # Fixed typed metadata, not a captured response or a device operation.
        # Fill it only after inspecting all original PCI records below.
        stream.write(bytes(OP.size + 7 * 8))
        for line in code:
            key, address, value, content = json.loads(line)
            definition = manifest["catalog"][key]
            if isinstance(address, list):
                address = params[address[0]] + address[1]

            def load(content):
                if content[0] == "zero":
                    return bytes(content[1])
                if content[0] == "hex":
                    return bytes.fromhex(content[1])
                if content[0] == "blob":
                    blobs.seek(content[1])
                    data = blobs.read(content[2])
                    if len(data) != content[2]:
                        raise ValueError("Short named payload")
                    return data
                if content[0] == "rpc":
                    fields = content[2]
                    header = struct.pack(
                        "<8I",
                        fields["version"],
                        fields["signature"],
                        fields["length"],
                        definition["function"],
                        fields["result"],
                        fields["private_result"],
                        fields["sequence"],
                        fields["gfid"],
                    )
                    return bytes.fromhex(content[1]) + header + load(content[3])
                raise ValueError("Unknown payload expression")

            data = load(content)
            kind = definition["kind"]
            if kind == 33:
                raise ValueError("Hardware facts must have one canonical producer")
            if kind == 11:
                if len(data) != 16:
                    raise ValueError("Invalid original PCI record")
                actual, _ = struct.unpack("<QQ", data)
                if actual > 0xFFFF or bdf is not None and actual != bdf:
                    raise ValueError("Different PCI function in named program")
                bdf = actual
            if kind == 29:
                physical, size = struct.unpack_from("<QQ", data, 8)
                if physical + size > params["vram_bytes"]:
                    raise ValueError("Producer-owned placement exceeds VRAM")
            stream.write(OP.pack(kind, len(data), address, value))
            stream.write(data)
            counts[key] += 1
        if bdf is None:
            raise ValueError("Missing original PCI function")
        stream.seek(0)
        stream.write(OP.pack(33, 7 * 8, 0, 0))
        stream.write(struct.pack("<7Q", 1, 0x10DE, params["gpu_id"], bdf,
                                 params["bar0"], params["bar2"], params["vram_bytes"]))
        size = stream.seek(0, 2)
    if counts != manifest["counts"]:
        raise ValueError("Named instruction count changed")
    report = dict(
        operations=1 + sum(counts.values()),
        explained=1 + sum(n for k, n in counts.items() if manifest["catalog"][k]["explained"]),
        parameters=params,
        phases={"hardware-identity": dict(operations=1, unexplained=0)},
        bytes=size,
        rm_commit=manifest["rm_commit"],
        producer_commit=manifest.get("producer_commit"),
    )
    report["unexplained"] = report["operations"] - report["explained"]
    for key, count in counts.items():
        definition = manifest["catalog"][key]
        phase = report["phases"].setdefault(definition["phase"], dict(operations=0, unexplained=0))
        phase["operations"] += count
        phase["unexplained"] += 0 if definition["explained"] else count
    if destination is not None:
        destination.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    return report


