"""Admit the paired producer's idle native handoff for the canonical build.

Only bootstrap is replayed. The semantic model payload and live Step builder
own serving; no captured model programs or resource tables enter this build.
"""

import json
from pathlib import Path
import struct



def promote(producer, output):
    """Replace the selected base input, preserving all producer recordings."""
    producer, output = Path(producer), Path(output)
    receipt = producer / "done.json"
    raw = receipt.read_bytes()
    source = json.loads(raw)
    captures = source.get("captures", [])
    context = source.get("plan", {}).get("native_context", {})
    if (
        not source.get("pass_")
        or len(captures) != 2
        or context.get("version") != 2
        or context.get("copy_class") != 0xCAB5
    ):
        raise ValueError("Require an admitted paired native producer")
    rows = []
    for row in captures:
        path = Path(row["tape"])
        if row["dropped"] or row["exhaustions"] or not path.is_file():
            raise ValueError("Incomplete producer recording")
        rows.append(dict(path=str(path.resolve()), bytes=path.stat().st_size,
                         dropped=0, exhaustions=0))
    manifest = dict(
        format="modelos-native-bootstrap-v1", pass_=True, captures=rows,
        plan=dict(native_context=context), producer_receipt=str(receipt),
        boundary="fixed paired bootstrap inputs; no model-serving qualification")
    # Replace the one selected base's metadata, never its raw recordings.
    # The caller owns the canonical build writer until its named Program has
    # been regenerated. A failed validation leaves the existing input intact.
    output.mkdir(parents=True, exist_ok=True)
    path = output / "bootstrap.json"
    temporary = output / "bootstrap.json.next"
    temporary.write_text(json.dumps(manifest, indent=2) + "\n")
    temporary.replace(path)
    return path


def prepare_program(config, output):
    """Emit a named native bootstrap with its actual paired owner reservation.

    The runtime executes the original named operations and validates hardware
    facts before acquiring the actual function. No model snapshot is restored.
    """
    from kernels.capture.program import emit, operations

    metadata = json.loads((Path(config['directory']) / 'bootstrap.json').read_text())
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    plan = output / 'named-boot.bin'
    named = config['program']
    generated = emit(named['directory'], plan, named.get('parameters'))
    owners, contexts, roots = [], [], 0
    for kind, address, value, payload in operations(plan):
        if kind == 29:owners.append(payload)
        elif kind == 30:contexts.append(payload)
        elif kind == 27:roots += 1
    if len(owners) != 1 or len(owners[0]) != 64 or not contexts or roots != 1:
        raise ValueError('Native bootstrap lacks its owner, context or page-table root')
    values = struct.unpack('<8Q', owners[0])
    context = metadata['plan']['native_context']
    if values[0] != 1 or values[7] != context['channel']:
        raise ValueError('Native bootstrap owner and context name different channels')
    owner = dict(zip(('version', 'vram', 'vram_bytes', 'va', 'va_bytes',
        'physical_handle', 'virtual_handle', 'channel'), values))
    return plan, None, dict(owner=owner, native_context=context, captured_device_bytes=0,
        named_program=generated, program=named, producer=str(Path(config['directory'])),
        boundary='Named paired native bootstrap; real owner grant, no captured model memory')
