"""Replace one model Image's Programs in place, retaining its weight bank.

The caller holds both canonical writer leases. There is no second Image or
backup body. Preflight is read-only; once writing begins a failure leaves an
unpublished input to repair, never silently restores a different version.
"""
import json
import os
from pathlib import Path
from kernels.capture.image.native_image import (
    PAGE, align, layout, copy_input, input_view, rotary_rows, transport_header,
    verify_program_payload,
)
from kernels.capture.image.native_descriptor import (
    read_published, publication, append_to_unpublished,
)


def interrupted_header(manifest, stream):
    """Recognize only this producer's invalidated old publication.

    This is an explicit resume, never an admitted Image. All non-magic header
    bytes must still name the exact original typed manifest and weight bank.
    """
    original = manifest["layout"]
    size = align(original["programs_offset"] + original["programs_bytes"])
    base = dict(manifest, layout=dict(original, bytes=size))
    page, _, _ = publication(base, transport_header(base))
    stream.seek(0)
    actual = stream.read(PAGE)
    if actual != bytes(8) + page[8:]:
        raise ValueError("Resume requires the exact invalidated original header")


def plan(directory, programs, maximum, *, resume=False):
    directory, programs = Path(directory), Path(programs)
    old = json.loads((directory / "image.json").read_text())
    weights = json.loads(Path(old["inputs"]["weights"]).read_text())
    code = json.loads((programs / "programs.json").read_text())
    if weights["configuration"] != old["configuration"]:
        raise ValueError("Replacement cannot change the model configuration")
    target = layout(weights, code)
    if target.get("family") is not None or type(maximum) is not int or not 1 <= maximum <= 8:
        raise ValueError("Native attention requires its compiled split capacity")
    for field in ("weights_offset", "weights_bytes"):
        if target[field] != old["layout"][field]:
            raise ValueError("Replacement cannot move or resize retained weights")
    # Every learned tensor retains its actual byte interval and interpretation.
    learned = lambda image: [r for r in image["tensors"] if r["name"] != "rotary.cos_sin"]
    if learned(target) != learned(old["layout"]):
        raise ValueError("Replacement cannot change learned tensor records")
    source, offset, count = input_view(programs, code)
    with source.open("rb") as stream:
        verify_program_payload(stream, code["programs"], count)
    disk = directory / old["payload"]["file"]
    with disk.open("rb") as stream:
        if resume:
            interrupted_header(old, stream)
        else:
            read_published(old, stream)
    manifest = dict(old, layout=target, payload=dict(file=old["payload"]["file"], bytes=target["bytes"]),
        inputs=dict(old["inputs"], programs=str(programs / "programs.json")),
        execution=dict(backend="triton", max_kv_splits=maximum,
            source="original compiled native attention capacity; not a reference worker record"),
        rotary_source="CPU float32 source construction; numerical differences are observations")
    manifest.pop("rotary_producer", None)
    manifest.pop("runtime_descriptor", None)
    # Retain the original numerical/reference record without relabelling it as
    # this native implementation. Reference settings and outputs never change.
    page, descriptor, info = publication(manifest, transport_header(manifest))
    return manifest, dict(disk=str(disk), program_source=str(source), program_offset=offset,
        program_bytes=count, weights_offset=target["weights_offset"], weights_bytes=target["weights_bytes"],
        rewrite_from=target["rope_offset"], old_bytes=old["payload"]["bytes"],
        new_bytes=info["image_bytes"], programs=len(target["programs"]),
        numerical=old["numerical"], execution=manifest["execution"],
        boundary="In-place original Program binding; weight bytes stay at the same offsets; no inference claim")


def replace(directory, programs, maximum, *, dry_run=False, resume=False):
    manifest, receipt = plan(directory, programs, maximum, resume=resume)
    if dry_run:
        return receipt
    directory = Path(directory)
    image = manifest["layout"]
    # Never create a second body. Both writer leases exclude readers until the
    # complete header, directory, file size and manifest agree again.
    with Path(receipt["disk"]).open("r+b") as stream:
        # An interrupted write must never remain an admitted old Image with
        # partially replaced tail bytes. Publish the valid header only last.
        stream.seek(0)
        stream.write(bytes(8))
        stream.flush()
        os.fsync(stream.fileno())
        stream.seek(receipt["rewrite_from"])
        for row in rotary_rows(manifest["configuration"]):
            stream.write(row)
        if stream.tell() != image["rope_offset"] + image["rope_bytes"]:
            raise ValueError("Replacement rotary extent differs")
        stream.write(bytes(image["programs_offset"] - stream.tell()))
        copy_input(Path(receipt["program_source"]), stream, offset=receipt["program_offset"], count=receipt["program_bytes"])
        stream.write(bytes(image["bytes"] - stream.tell()))
        stream.truncate(image["bytes"])
        verify_program_payload(stream, image["programs"], image["bytes"])
        stream.seek(0)
        stream.write(transport_header(manifest).ljust(PAGE, b"\0"))
        manifest = append_to_unpublished(stream, manifest)
        stream.flush()
        os.fsync(stream.fileno())
        read_published(manifest, stream)
    (directory / "image.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return dict(receipt, published=True)
