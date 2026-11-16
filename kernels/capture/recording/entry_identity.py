"""Read-only entry identity under the native ELF loader's relocation rules.

Compare original bytes and actual symbol referents. Nothing rewrites a cubin.
Defined symbol labels are not addresses; undefined import names remain material.
"""
import hashlib
import json
import struct
from pathlib import Path

from kernels.capture.recording.inventory import elf_sections, entry_payload


def attributes(data):
    at = 0
    while at < len(data):
        if at + 4 > len(data):
            raise ValueError("Truncated CUDA attribute")
        form, kind, value = struct.unpack_from("<BBH", data, at)
        if form not in (1, 2, 3, 4):
            raise ValueError("Unknown CUDA attribute encoding")
        size = value if form == 4 else 0
        if at + 4 + size > len(data):
            raise ValueError("Truncated CUDA attribute")
        yield form, kind, value, data[at + 4:at + 4 + size]
        at += 4 + size


def fingerprint(path, name, *, sections=None):
    path = Path(path)
    with open(path, "rb") as stream:
        header = stream.read(64)
    if len(header) != 64 or header[:7] != b"\x7fELF\x02\x01\x01":
        raise ValueError("Not a CUDA ELF64 input")
    machine = struct.unpack_from("<H", header, 18)[0]
    flags = struct.unpack_from("<I", header, 48)[0]
    if machine != 190 or (flags >> 8) & 255 != 120:
        raise ValueError("Native entry is not SM120")
    if sections is None:
        sections, _ = elf_sections(path)
    if ".text." + name not in sections:
        raise ValueError("Missing original entry")
    by_index = {s["index"]: (n, s) for n, s in sections.items()}

    def symbol(table_index, index):
        _, table = by_index[table_index]
        if table["header"][1] != 2 or table["header"][9] != 24:
            raise ValueError("Invalid original symbol table")
        value = struct.unpack_from("<IBBHQQ", table["data"], index * 24)
        strings = by_index[table["header"][6]][1]["data"]
        label = strings[value[0]:].split(b"\0", 1)[0].decode()
        section = by_index[value[3]][0] if 0 < value[3] < 0xff00 else str(value[3])
        result = dict(section=section, value=value[4], bytes=value[5], info=value[1], other=value[2])
        if section not in sections and section != str(0xfff1):
            result["name"] = label
        return result

    selected = set(dict(entry_payload(sections, name)))
    pending = list(selected)
    normalized = {}
    imports = set()
    relocation_kinds = set()
    targets_supported = True
    while pending:
        section_name = pending.pop()
        if section_name in normalized:
            continue
        section = sections[section_name]
        info = None
        if section_name.startswith(".nv.info."):
            info = []
            for form, kind, value, blob in attributes(section["data"]):
                item = dict(form=form, kind=kind, value=value)
                if kind == 0x0a:
                    if form != 4 or len(blob) != 8:
                        raise ValueError("Invalid parameter-bank metadata")
                    ref = symbol(section["header"][6], struct.unpack_from("<I", blob)[0])
                    if ref["section"] != ".nv.constant0." + section_name.removeprefix(".nv.info."):
                        raise ValueError("Parameter bank references another section")
                    item.update(symbol=ref, tail=blob[4:].hex())
                else:
                    item["data"] = blob.hex()
                info.append(item)
        relocations = []
        for relocation in sections.values():
            h = relocation["header"]
            if h[1] not in (4, 9) or h[7] != section["index"]:
                continue
            width = 24 if h[1] == 4 else 16
            if h[9] != width or len(relocation["data"]) % width:
                raise ValueError("Invalid original relocations")
            for at in range(0, len(relocation["data"]), width):
                offset, ident = struct.unpack_from("<QQ", relocation["data"], at)
                ref = symbol(h[6], ident >> 32)
                kind = ident & 0xffffffff
                relocation_kinds.add(kind)
                relocations.append(dict(offset=offset, kind=kind, symbol=ref,
                    addend=struct.unpack_from("<q", relocation["data"], at + 16)[0] if width == 24 else None))
                if ref["section"] == "0":
                    imports.add(ref["name"])
                elif ref["section"] in sections:
                    dependency = ref["section"]
                    target = sections[dependency]
                    targets_supported &= bool(target["header"][2] & 2) and not dependency.startswith(".nv.shared")
                    if dependency not in selected:
                        selected.add(dependency); pending.append(dependency)
                    if dependency.startswith(".text."):
                        suffix = dependency[6:]
                        for candidate in sections:
                            if (candidate in (".nv.info." + suffix, ".nv.shared." + suffix)
                                    or (candidate.startswith(".nv.constant") and candidate.endswith("." + suffix))):
                                if candidate not in selected:
                                    selected.add(candidate); pending.append(candidate)
                elif ref["section"] != str(0xfff1):
                    targets_supported = False
        normalized[section_name] = dict(kind=section["header"][1], flags=section["header"][2],
            bytes=section["bytes"], alignment=section["header"][8], attributes=info,
            data_sha256=None if info is not None else hashlib.sha256(section["data"]).hexdigest(),
            relocations=relocations)
    global_meta = []
    unknown = set()
    seen = set()
    if ".nv.info" in sections:
        global_info = sections[".nv.info"]
        for form, kind, value, blob in attributes(global_info["data"]):
            if kind not in (0x2f, 0x11, 0x12):
                unknown.add(kind); continue
            if form != 4 or len(blob) != 8:
                raise ValueError("Invalid global kernel attributes")
            ref = symbol(global_info["header"][6], struct.unpack_from("<I", blob)[0])
            if ref["section"] in selected:
                key = kind, json.dumps(ref, sort_keys=True)
                if key in seen:
                    raise ValueError("Repeated global kernel attribute")
                seen.add(key)
                global_meta.append(dict(kind=kind, symbol=ref, tail=blob[4:].hex()))
    global_meta.sort(key=lambda x: json.dumps(x, sort_keys=True))
    representation = dict(machine=machine, flags=flags, sections=normalized, global_metadata=global_meta)
    digest = hashlib.sha256(json.dumps(representation, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    # `representation` is the identity itself (normalized sections, attributes
    # and global metadata), so a reader can compare two entries directly.
    # `sha256` is only a short name for it.
    return dict(sha256=digest, representation=representation, supported=not unknown and targets_supported
                and relocation_kinds.issubset({2, 0x38, 0x39, 0x4b}),
                imports=sorted(imports), unknown_global_attributes=sorted(unknown),
                relocation_kinds=sorted(relocation_kinds))
