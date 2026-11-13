# SPDX-License-Identifier: MIT
"""Native-kernel checks called only by the unified GPU suite controller."""

import fcntl
import importlib
import json
import os
import struct
from pathlib import Path
import re
import shutil
import shlex
import time

from serve.eval.guest import launch
from serve.eval.result import save
from serve.eval import stock


def fixture_module():
    return importlib.import_module("tests.gpu_native.fixtures")


def freeze(config, storage):
    source = Path(config["bundle"]).resolve()
    if not source.is_dir():
        raise ValueError("Missing or changed native fixture bundle")
    fixture_module().validate(source)
    if any(p.is_symlink() for p in source.rglob("*")):
        raise ValueError("Native fixture bundle must contain regular immutable inputs")
    target = storage / "native-input"
    shutil.copytree(source, target)
    result = dict(bundle=str(target))
    if config.get("matmul_inventory"):
        result["matmul_inventory"] = importlib.import_module("serve.gpu-native.matmul_inventory").freeze(config["matmul_inventory"],storage)
    if config.get("attention_inventory"):
        result["attention_inventory"] = importlib.import_module("serve.gpu-native.attention_inventory").freeze(config["attention_inventory"],storage)
    if config.get("linear_check"):
        result["linear_check"] = importlib.import_module("serve.gpu-native.linear_check").freeze(config["linear_check"],storage)
    if config.get("rotary_oracle") is not None:
        if type(config["rotary_oracle"]) is not bool:
            raise ValueError("Invalid source rotary producer selection")
        result["rotary_oracle"] = config["rotary_oracle"]
    if config.get("context"):
        result["context"] = freeze_context(config["context"], storage)
    if config.get("model_oracle"):
        if not result.get("context", {}).get("model"):
            raise ValueError("Uncaptured model gates require a semantic model input")
        result["model_oracle"] = importlib.import_module("serve.gpu-native.model_oracle").freeze(config["model_oracle"], storage)
        numerical = result["context"]["model"].get("numerical")
        if numerical != result["model_oracle"].get("numerical") or numerical is None:
            raise ValueError("Native ModelImage and original worker numerical configurations differ")
    return result


def freeze_context(config, storage):
    """Freeze the actual boot inputs selected by this run."""
    path = Path(config["manifest"])
    meta = json.loads(path.read_text())
    if meta.get("format") != "modelos-native-context-replay-v1":
        raise ValueError("Unsupported native context input")
    if config.get("source_pack") is not None:
        # This path boots the queued complete Image and its ESP, not the
        # retired small native-context diagnostic disk or producer plan.
        return dict(model=meta.get("model"), paired_control=False, control_warm=None,
                    source_pack=freeze_source_pack(config["source_pack"], storage, meta),
                    http_scene=config.get("http_scene"))
    receipt = Path(meta["producer_receipt"])
    producer = json.loads(receipt.read_text())
    captures = producer.get("captures", [])
    context = producer.get("plan", {}).get("native_context", {})
    if (
        not producer.get("pass_")
        or len(captures) != 2
        or any(r["dropped"] or r["exhaustions"] for r in captures)
        or context.get("version") != 2
        or context.get("copy_class") != 0xCAB5
    ):
        raise ValueError("Incomplete native producer admission")
    plan = Path(meta["plan"])
    # The only change to the admitted producer plan is its own raw context
    # record, inserted immediately before the existing handoff. Read the
    # surrounding operations from the producer's original compiled plan.
    raw = [
        context[k]
        for k in (
            "version",
            "client",
            "device",
            "subdevice",
            "vas",
            "channel",
            "compute_class",
            "token",
            "arena_va",
            "arena_bytes",
        )
    ]
    raw += context["arena_pages"]
    raw += [
        context[k]
        for k in (
            "fifo_offset",
            "fifo_entries",
            "userd_offset",
            "error_va",
            "error_bytes",
            "error_physical",
            "doorbell_physical",
            "doorbell_bytes",
            "copy_class",
            "copy_handle",
        )
    ]
    expected = struct.pack("<36Q", *raw)
    count = 0
    with plan.open("rb") as stream:
        extent = os.fstat(stream.fileno()).st_size
        while header := stream.read(24):
            if len(header) != 24:
                raise ValueError("Truncated native replay operation")
            kind, size, address, value = struct.unpack("<IIQQ", header)
            if size > extent - stream.tell():
                raise ValueError("Truncated native replay data")
            if kind == 30:
                if count or address or value or size != len(expected) or stream.read(size) != expected:
                    raise ValueError("Unpaired native context record")
                count += 1
            else:
                # Root/domain/ownership records are emitted by the compiler;
                # their adjacency is not part of the context ABI. Unneeded
                # payloads are skipped without an allocation or a size policy.
                stream.seek(size, os.SEEK_CUR)
    if count != 1:
        raise ValueError("Native replay changed admitted operations")
    disk = Path(meta["disk"]).resolve()
    if (
        not disk.is_file()
    ):
        raise ValueError("Missing native context disk")
    model = meta.get("model")
    paired = config.get("paired_control", False)
    if type(paired) is not bool or paired and model is None:
        raise ValueError("A native control pair requires a semantic model input")
    control_cache = config.get("control_warm")
    if control_cache is not None:
        path = Path(control_cache["manifest"])
        cache_target = storage / "native-control-warm.json"
        shutil.copyfile(path, cache_target)
        control_cache = dict(manifest=str(cache_target))
    if model is not None:
        if model.get("numerical") is not None:
            from serve.image.native_numerics import validate as validate_numerics
            validate_numerics(model["numerical"])
        if (model.get('format') != 'modelos-native-image-v1' or type(model.get('bytes')) is not int or model['bytes'] <= 0):
            raise ValueError("Invalid native model input descriptor")
        with disk.open("rb") as stream:
            header = stream.read(512)
            if header[:8] != b"MOSGPU01":
                raise ValueError("Unsupported native model disk")
            count = struct.unpack_from("<I", header, 16)[0]
            if not 1 <= count <= 8:
                raise ValueError("Invalid native model segment count")
            payloads = [struct.unpack_from("<IIQQQII", header, 24 + i * 40) for i in range(count)]
            payloads = [row for row in payloads if row[0] == 3]
            if len(payloads) != 1 or payloads[0][3] != model["bytes"]:
                raise ValueError("Native model segment extent mismatch")
            stream.seek(payloads[0][4] * 512)
            if model.get("numerical") is not None:
                identity = stream.read(216)
                numerical = model["numerical"]
                if (len(identity) != 216 or identity[:8] != b'MOSNAT01' or struct.unpack_from('<I', identity, 8)[0] != 2 or struct.unpack_from('<II', identity, 176) != (1, numerical['max_kv_splits'])):
                    raise ValueError("Native payload numerical identity differs from oracle input")
                stream.seek(payloads[0][4] * 512)
    target = storage / "native-context.raw"
    os.link(disk, target)
    result = dict(disk=str(target), model=model, paired_control=paired, control_warm=control_cache)
    if config.get("source_pack") is not None:
        if paired or control_cache is not None or model is None:
            raise ValueError("Source-pack component boot cannot use a small-profile performance pair")
        result["source_pack"] = freeze_source_pack(config["source_pack"], storage, meta)
    return result


def verify_source_pack(pack):
    """Fixed immutable source path and admitted geometry, without content digests."""
    source = Path(pack['disk'])
    expected = pack.get('catalog', {}).get('disk_bytes')
    if (source.is_symlink() or not source.is_file() or type(expected) is not int
        or expected <= 0 or source.stat().st_size != expected):
        raise ValueError("Immutable source-pack boot input changed during replay")


def freeze_source_pack(config, storage, context):
    """Reference the original timing disk and stage the admitted boot adapter.

    This runs during submission and reuses the queued canonical boot disk.
    Its kernel and complete Image were already frozen by the one controller.
    The shared job owns and removes that boot disk and the source hardlink.
    """

    source = Path(config["disk"]).resolve()
    catalog = context.get("source_catalog", {})
    if (config.get('immutable') is not True or catalog.get('disk_bytes') != source.stat().st_size):
        raise ValueError("Source pack differs from the admitted immutable object catalog")
    owner = json.loads((storage / "owner.json").read_text())
    kernel = Path(owner["job"]) / "bzImage"
    if not kernel.is_file():
        raise ValueError("Missing queued canonical kernel for the source boot adapter")
    target = source  # Immutable timing pack is referenced by its fixed path.
    # The diagnostic native context predates the unified captured/native
    # image. A source-pack gate must boot the complete queued Image instead.
    if not owner.get("image") or not owner.get("firmware"):
        raise ValueError("Missing queued canonical boot paths for source-pack boot")
    image = Path(owner["image"])
    if not image.is_file():
        raise ValueError("Missing queued canonical Image for source-pack boot")
    firmware = Path(owner["firmware"])
    if not firmware.is_file() or not firmware.resolve().is_relative_to(storage.resolve()):
        raise ValueError("Missing queued canonical ESP for source-pack boot")
    return dict(disk=str(target), catalog=catalog, image_disk=str(image), firmware_disk=str(firmware), profile='offload', boundary='queued complete canonical Image; original immutable timing pack and additional NVMe boot adapter; source component, not offload forward')


def _legacy_placement_summary(log):
    """Lifecycle inventory and real fences; old Images have no private inventory."""
    active, previous, records, demotions, ticket_previous = None, 0, [], set(), 0
    for line in log.splitlines():
        if line.startswith('M5_NATIVE_PLACEMENT_POST '):
            m = re.fullmatch(r'M5_NATIVE_PLACEMENT_POST step=(\d+) resident=([01]) empty_batch=1 owners=0 weights_tier=([01])', line)
            if not m or active or int(m[1]) <= previous:
                raise AssertionError('Overlapping, stale or unowned placement Step')
            active = dict(step=int(m[1]), resident=int(m[2]), initial=int(m[3]), weights=[], objects={}, moves={})
            previous = active['step']
        elif line.startswith('M5_NATIVE_PLACEMENT_OBJECT '):
            m = re.fullmatch(r'M5_NATIVE_PLACEMENT_OBJECT step=(\d+) object=(\w+) bytes=(\d+) initial=([01]) stable_va=([0-9a-f]+)', line)
            if (not m or not active or int(m[1]) != active['step'] or active['moves'] or
                m[2] in active['objects'] or int(m[3]) < 4096 or int(m[3]) & 4095 or
                not int(m[5], 16) or int(m[5], 16) & 4095):
                raise AssertionError('Invalid private placement inventory')
            active['objects'][m[2]] = dict(bytes=int(m[3]), initial=int(m[4]), stable_va=int(m[5], 16))
        elif line.startswith('M5_NATIVE_PLACEMENT_PASS '):
            m = re.fullmatch(r'M5_NATIVE_PLACEMENT_PASS step=(\d+) resident=([01]) weights_tier=([01]) private_kv=([01]) kv_tier=([01]) copy_fenced=1 mmu_fenced=1', line)
            if (not m or not active or int(m[1]) != active['step'] or
                int(m[2]) != active['resident'] or int(m[3]) != active['resident'] or
                int(m[4]) and int(m[5]) != active['resident'] or
                len(active['weights']) != int(active['initial'] != active['resident'])):
                raise AssertionError('Unfenced or incomplete placement Step')
            required = {name for name, obj in active['objects'].items() if obj['initial'] != active['resident']}
            if active['objects'] and (set(active['moves']) != required or 'weights' not in active['objects']):
                raise AssertionError('Private placement completed before every object fence')
            records.append(active)
            active = None
        elif line.startswith(('M2_NATIVE_RELOCATE_PASS ', 'M5_NATIVE_RELOCATE_PASS ', 'MODEL_MOVE ')):
            if not active:
                if line.startswith('M5_'):
                    raise AssertionError('Private object moved outside a drained placement Step')
                continue
            m = re.fullmatch(r'(?:M[25]_NATIVE_RELOCATE_PASS|MODEL_MOVE) object=(\w+) tier=([01]) bytes=(\d+) ticket=(\d+) (?:sampled_bytes=(\d+) guard_bytes=(\d+) )?copy_fenced=1 mmu_fenced=1 stable_va=([0-9a-f]+) elapsed_ns=(\d+)', line)
            if not m or int(m[2]) != active['resident']:
                raise AssertionError('Placement copied into a foreign tier or without fences')
            name, size, ticket, va = m[1], int(m[3]), int(m[4]), int(m[7], 16)
            if (ticket <= ticket_previous or int(m[8]) <= 0 or
                m[5] is not None and (int(m[5]) != min(size, 8192) or int(m[6]) < 4096)):
                raise AssertionError('Stale ticket or incomplete placement samples')
            ticket_previous = ticket
            if active['objects']:
                obj = active['objects'].get(name)
                if (not obj or name in active['moves'] or obj['initial'] == active['resident'] or
                    obj['bytes'] != size or obj['stable_va'] != va):
                    raise AssertionError('Changed private object or duplicate placement')
                active['moves'][name] = dict(ticket=ticket, sampled_bytes=int(m[5]) if m[5] is not None else None)
            elif line.startswith('M5_'):
                raise AssertionError('Private movement missing its owned inventory')
            if name == 'weights':
                active['weights'].append(ticket)
                if int(m[2]) == 0:
                    demotions.add(ticket)
        elif active and line.startswith(('M6_NATIVE_STEP_POST ', 'MODEL_GPU_BUCKET ')):
            raise AssertionError('Model work entered an unfenced placement Step')
    if active:
        raise AssertionError('Placement Step has not drained')
    return dict(records=records, parked_weight_tickets=demotions)


def _receipt_fields(line):
    """Fields of the provider's versioned lifecycle receipt, not kernel roles."""
    try:
        pairs=[word.split('=',1) for word in line.split()[1:]]
        if any(len(pair)!=2 for pair in pairs) or len({p[0] for p in pairs})!=len(pairs):
            raise ValueError('duplicate/non-field receipt')
        return dict(pairs)
    except ValueError as error:
        raise AssertionError('Malformed storage lifecycle receipt') from error


def _storage_policies(log):
    policies={}
    for line in log.splitlines():
        if not line.startswith('M6_NATIVE_STORAGE_POLICY '):continue
        f=_receipt_fields(line)
        try:
            owner=int(f['owner']);size=int(f['weight_bytes']);source=int(f['weight_source_bytes']);va=int(f['weight_va'],16)
            valid=(owner>0 and owner not in policies and size>0 and source>0 and
                   0<=size-source<2<<20 and size%(2<<20)==0 and va>0 and va%(2<<20)==0 and
                   f['working']=='discard' and f['kv']=='discard')
        except (KeyError,ValueError) as error:raise AssertionError('Invalid storage policy receipt') from error
        if not valid:raise AssertionError('Invalid storage policy receipt')
        policies[owner]=dict(bytes=size,source_bytes=source,stable_va=va)
    return policies


def placement_summary(log):
    policies=_storage_policies(log)
    if not policies:return _legacy_placement_summary(log)
    active,previous,last_ticket,seen,records,unscoped={}, {}, {}, set(), [], []
    for line in log.splitlines():
        if line.startswith('M5_NATIVE_PLACEMENT_POST '):
            f=_receipt_fields(line);owner=int(f['owner']);step=int(f['step']);resident=int(f['resident'])
            if (owner not in policies or owner in active or step<=previous.get(owner,0) or
                resident not in (0,1) or f['empty_batch']!='1' or f['owners']!='0' or f['weights_tier'] not in ('0','1')):
                raise AssertionError('Overlapping, stale or unowned placement Step')
            active[owner]=dict(owner=owner,step=step,resident=resident,initial=int(f['weights_tier']),weights=[],objects={},moves={})
        elif line.startswith('M5_NATIVE_PLACEMENT_OBJECT '):
            f=_receipt_fields(line);owner=int(f['owner']);a=active.get(owner);name=f['object'];size=int(f['bytes']);va=int(f['stable_va'],16)
            if (not a or int(f['step'])!=a['step'] or a['moves'] or name in a['objects'] or
                size<4096 or size%4096 or va<=0 or va%4096 or f['initial'] not in ('0','1')):
                raise AssertionError('Invalid private placement inventory')
            if name=='weights' and (size!=policies[owner]['bytes'] or va!=policies[owner]['stable_va']):
                raise AssertionError('Changed weight identity within owner lifetime')
            a['objects'][name]=dict(bytes=size,initial=int(f['initial']),stable_va=va)
        elif line.startswith(('MODEL_MOVE ','M2_NATIVE_RELOCATE_PASS ','M5_NATIVE_RELOCATE_PASS ')):
            f=_receipt_fields(line);ticket=int(f['ticket']);name=f['object'];size=int(f['bytes']);va=int(f['stable_va'],16);tier=int(f['tier'])
            if ticket<=0 or ticket in seen or f['copy_fenced']!='1' or f['mmu_fenced']!='1' or int(f['elapsed_ns'])<=0:
                raise AssertionError('Duplicate ticket or unfenced placement copy')
            seen.add(ticket)
            matches=[a for a in active.values() if name in a['objects'] and a['objects'][name]['stable_va']==va]
            if not matches:unscoped.append(dict(ticket=ticket,object=name,tier=tier));continue
            if len(matches)!=1:raise AssertionError('Ambiguous private copy owner')
            a=matches[0];o=a['objects'][name];owner=a['owner']
            if (tier!=a['resident'] or o['initial']==tier or o['bytes']!=size or name in a['moves'] or ticket<=last_ticket.get(owner,0)):
                raise AssertionError('Changed object, duplicate move or stale owner ticket')
            sampled=int(f['sampled_bytes']) if 'sampled_bytes' in f else None
            if sampled is not None and (sampled!=min(size,8192) or int(f.get('guard_bytes','0'))<4096):
                raise AssertionError('Incomplete historical copy guards')
            last_ticket[owner]=ticket
            a['moves'][name]=dict(ticket=ticket,sampled_bytes=sampled,object=name,tier=tier,bytes=size,stable_va=va,elapsed_ns=int(f['elapsed_ns']))
            if name=='weights':a['weights'].append(ticket)
        elif line.startswith('M5_NATIVE_PLACEMENT_PASS '):
            f=_receipt_fields(line);owner=int(f['owner']);a=active.get(owner)
            if (not a or int(f['step'])!=a['step'] or int(f['resident'])!=a['resident'] or
                int(f['weights_tier'])!=a['resident'] or f['copy_fenced']!='1' or f['mmu_fenced']!='1'):
                raise AssertionError('Unfenced or incomplete placement Step')
            required={name for name,o in a['objects'].items() if o['initial']!=a['resident']}
            if 'weights' not in a['objects'] or set(a['moves'])!=required:
                raise AssertionError('Missing owned object copy fence')
            if int(f['storage_status']):raise AssertionError('Physical placement observation unavailable')
            physical={key:int(f[key]) for key in ('kv_ram','kv_vram','work_ram','work_vram','frame_ram','frame_vram')}
            if any(value<0 for value in physical.values()) or (not a['resident'] and any(physical.values())):
                raise AssertionError('Discarded working backing remains resident')
            # private_kv is a VA-view flag on chunked KV; only physical bytes
            # describe whether its backing was released, never that flag.
            a['physical']=physical;previous[owner]=a['step'];records.append(a);del active[owner]
    if active:raise AssertionError('Placement Step has not drained')
    return dict(records=records,parked_weight_tickets={t for a in records if not a['resident'] for t in a['weights']},unscoped_moves=unscoped,policies=policies)


def _owned_relocation_summary(placement,full):
    if placement['unscoped_moves']:raise AssertionError('Residency move outside its owned placement')
    states={};records=[]
    for a in placement['records']:
        states.setdefault(a['owner'],set()).add(a['resident'])
        records.extend(dict(row,owner=a['owner']) for row in a['moves'].values())
    if full and not any({0,1}<=directions for directions in states.values()):
        raise AssertionError('Missing complete owner park/wake cycle')
    return dict(pass_=True,records=records,directions=sorted({(r['object'],r['tier']) for r in records}),
                placement_steps=placement['records'],weight_granule_bytes=2097152,
                boundary='per-source-lease weights Move/copy/MMU fences; disposable working/KV backing released and rebuilt, not copied; scopes independent Instance lifetimes; serving token/text checked separately')


def placement_cycle(vm, case, directory, request, *, autonomous=False):
    """One real HTTP park/restore; same model and exact request on each side."""
    import http.client
    import time

    def control(method, operation):
        connection = http.client.HTTPConnection(vm.host, 8000, timeout=15)
        try:
            connection.request(method, '/modelos/control/' + operation, body=b'')
            response = connection.getresponse()
            raw = response.read()
            if response.status not in (200, 202):
                raise AssertionError(('Placement control rejected', operation, response.status, raw))
            return json.loads(raw)
        finally:
            connection.close()

    def wait(state):
        deadline = time.monotonic() + 90
        while True:
            value = control('GET', 'stats')
            if value['models'][0]['state'] == state:
                return value
            if value['models'][0]['state'] == 'failed' or time.monotonic() > deadline:
                raise AssertionError(('Placement did not fence', state, value))
            time.sleep(0.01)

    log = directory / 'eval-boot.log'

    def wait_fence(offset, resident):
        if not autonomous:
            return
        deadline = time.monotonic() + 90
        tail = b''
        expression = rb'M5_NATIVE_PLACEMENT_PASS step=[0-9]+ resident=' + str(resident).encode() + b' '
        while True:
            with log.open('rb') as stream:
                stream.seek(offset)
                block = stream.read(65536)
            offset += len(block)
            visible = tail + block
            if re.search(expression, visible):
                return
            tail = visible[-512:]
            if vm.poll() is not None or time.monotonic() > deadline:
                raise AssertionError('Placement did not fence without control polling')
            time.sleep(0.01)

    connection = http.client.HTTPConnection(vm.host, 8000, timeout=15)
    try:
        connection.request('POST', '/modelos_gpu_path/native', body=b'')
        response = connection.getresponse()
        response.read()
        if response.status != 200:
            raise AssertionError('Placement requires explicit native numerical gates')
    finally:
        connection.close()
    first = request(vm.host, case, observed_path=directory / 'placement-before-observed.json')
    before = wait('ready')
    (directory/'placement-before-storage.json').write_text(json.dumps(before,indent=2)+chr(10))
    if before['live'] or before['queued'] or before['running']:
        raise AssertionError('Placement baseline still owns Requests')
    offset = log.stat().st_size if autonomous else 0
    control('POST', 'park')
    wait_fence(offset, 0)
    parked = wait('retained')
    (directory/'placement-retained-storage.json').write_text(json.dumps(parked,indent=2)+chr(10))
    if parked['admission_open'] or not parked['drained']:
        raise AssertionError('Retained model admitted work before activation')
    def physical(snapshot):
        instance=snapshot['models'][0]['default_instance']
        row=next(r for r in snapshot['instance_profiles'] if r['instance']==instance)
        if row['storage_status'] or row['storage'] is None:raise AssertionError('No stable physical storage inventory')
        return row['storage']
    original,retained=physical(before),physical(parked)
    moved=retained['weights_ram_bytes']-original['weights_ram_bytes']
    if (moved<=0 or original['owner']!=retained['owner'] or
        original['weights_vram_bytes']-retained['weights_vram_bytes']!=moved or retained['weights_vram_bytes'] or
        any(retained[key] for key in ('working_tensor_ram_bytes','working_tensor_vram_bytes','kv_ram_bytes','kv_vram_bytes','frames_ram_bytes','frames_vram_bytes'))):
        raise AssertionError('Parking did not move owned weights and release disposable backing')
    discarded=original['working_tensor_vram_bytes']-retained['working_tensor_vram_bytes']
    if (parked['bytes']['ram'][0]-before['bytes']['ram'][0]!=moved or
        before['bytes']['vram'][0]-parked['bytes']['vram'][0]!=moved+discarded):
        raise AssertionError('Tensor counter balance differs from physical weights/workspaces')
    offset = log.stat().st_size if autonomous else 0
    control('POST', 'load')
    wait_fence(offset, 1)
    restored = wait('ready')
    (directory/'placement-restored-storage.json').write_text(json.dumps(restored,indent=2)+chr(10))
    awake=physical(restored)
    for key in original:
        if key not in ('kv_ram_bytes','kv_vram_bytes') and awake[key]!=original[key]:
            raise AssertionError('Activation did not restore owned physical capacity')
    if (awake['kv_ram_bytes'] or awake['kv_vram_bytes']!=awake['kv_idle_vram_bytes'] or
        not 0<=awake['kv_idle_vram_bytes']<=original['kv_vram_bytes']<=original['kv_reserved_va_bytes']):
        raise AssertionError('Activation did not restore configured elastic KV pool')
    if not restored['admission_open']:
        raise AssertionError('Activation did not reopen admission')
    # The page-table writer deliberately retains private directory objects
    # (Kind::Program). Program residency is checked by the complete fenced
    # inventory, not an equality that would reject newly retained directories.
    for tier in ('ram', 'vram'):
        if restored['bytes'][tier][0] != before['bytes'][tier][0]:
            raise AssertionError('Activation did not restore tensor capacity')
        if (restored['bytes'][tier][1]-before['bytes'][tier][1] !=
            awake['kv_'+tier+'_bytes']-original['kv_'+tier+'_bytes']):
            raise AssertionError('KV global delta differs from owned elastic cache release')
    last = request(vm.host, case, observed_path=directory / 'placement-after-observed.json')
    result = dict(pass_=True, autonomous_progress=True if autonomous else None, tensor_bytes_moved_each_way=moved, tensor_workspace_bytes_discarded=discarded, kv_device_bytes_reclaimed=original['kv_vram_bytes']-awake['kv_vram_bytes'], before=before,
                  retained=parked, restored=restored, exact_before=first, exact_after=last,
                  boundary='actual drained empty-batch Step; per-owner physical weights RAM/VRAM transfer and disposable working backing release/rebuild and configured elastic KV pool with exact global Tensor/KV counter balance; copy/MMU fences and exact model IDs/text on both sides')
    (directory / 'placement-cycle.json').write_text(json.dumps(result, indent=2) + chr(10))
    return result


def relocation_summary(log, full=True):
    """Admit sampled copy guards and actual policy-required residency changes.

    The full serving token/text checks independently gate the whole workload;
    these records do not assert a full-object CPU byte comparison.
    """
    placement = placement_summary(log)
    if 'policies' in placement:return _owned_relocation_summary(placement,full)
    capacity = re.search(r"M6_NATIVE_MODEL_CAPACITY .*kv_owned=(\d+) ", log)
    upload = re.search(r"M6_NATIVE_MODEL_UPLOAD bytes=(\d+) ", log)
    if not capacity or not upload:
        raise AssertionError("Missing source object extents for relocation")
    owned = re.search(r"M6_NATIVE_MODEL_UPLOAD [^\n]*owned_bytes=(\d+)", log)
    weight_bytes = int(owned[1]) if owned else int(upload[1])
    if owned and not 0 <= weight_bytes - int(upload[1]) < 2 << 20:
        raise AssertionError("Invalid weight-object padding")
    large = re.search(r"M5_NATIVE_OBJECT_MAP object=weights bytes=(\d+) granule=2097152 stable_va=([0-9a-f]+)", log)
    if owned and (not large or int(large[1]) != weight_bytes):
        raise AssertionError("Missing admitted large weight mapping")
    expected = {name: size for name, size in {"kv": int(capacity[1]), "weights": weight_bytes}.items() if size}
    expression = (r"(?:M2_NATIVE_RELOCATE_PASS|MODEL_MOVE) object=(kv|weights) tier=([01]) bytes=(\d+) ticket=(\d+) "
                  r"(?:sampled_bytes=(\d+) guard_bytes=(\d+) )?copy_fenced=1 mmu_fenced=1 "
                  r"stable_va=([0-9a-f]+) elapsed_ns=(\d+)")
    records, directions, addresses, previous = [], set(), {}, 0
    lines = [line for line in log.splitlines() if line.startswith(("M2_NATIVE_RELOCATE_PASS ", "MODEL_MOVE "))]
    for line in lines:
        row = re.fullmatch(expression, line)
        if row is None:
            raise AssertionError("Malformed or unfenced relocation record")
        name, tier, size, ticket, sampled, guard, va, elapsed = row.groups()
        sampled, guard = int(sampled) if sampled is not None else None, int(guard) if guard is not None else None
        tier, size, ticket, va, elapsed = map(int, (tier, size, ticket, int(va, 16), elapsed))
        if (size != expected[name] or sampled is not None and (sampled != 8192 or guard < 4096) or ticket <= previous
            or elapsed <= 0 or va <= 0 or va & 4095 or addresses.get(name, va) != va):
            raise AssertionError("Changed object, stale ticket or incomplete relocation guard")
        addresses[name], previous = va, ticket
        directions.add((name, tier))
        records.append(dict(object=name, tier=tier, bytes=size, ticket=ticket,
                            sampled_bytes=sampled, guard_bytes=guard, stable_va=va, elapsed_ns=elapsed))
    policy_lines = [line for line in log.splitlines() if line.startswith("M6_NATIVE_WEIGHT_POLICY ")]
    if policy_lines:
        for line in policy_lines:
            policy = re.fullmatch(r"M6_NATIVE_WEIGHT_POLICY initial_tier=0 serving_tier=1 bytes=(\d+) stable_va=([0-9a-f]+)", line)
            if (policy is None or int(policy[1]) != weight_bytes or
                int(policy[2], 16) != addresses.get("weights")):
                raise AssertionError("Missing fenced weight promotion or changed residency policy")
        allowed = placement['parked_weight_tickets']
        if any(r['object'] == 'weights' and r['tier'] == 0 and r['ticket'] not in allowed for r in records):
            raise AssertionError("Hot serving weights demoted outside a drained parking Step")
    required = {(name, tier) for name in expected
                for tier in ([1] if name == "weights" and policy_lines else ([0, 1] if full else [0]))}
    if not required.issubset(directions):
        raise AssertionError("Missing live KV/weight residency direction")
    if owned and addresses.get("weights") != int(large[2], 16):
        raise AssertionError("Changed large weight mapping VA")
    return dict(pass_=True, records=records, directions=sorted(directions), placement_steps=placement["records"],
                weight_granule_bytes=2097152 if owned else None,
                boundary="actual serving CAB5 copy and MMU fences; historical samples retained when present; request completion and token/text observations are reported separately")


def native_image_summary(log):
    """Input residency is published only by a Move/CRC Step and then released."""
    parked = re.search(r"ROLE_NATIVE_IMAGE_PARKED slot=(\d+) bytes=(\d+) tier=disk", log)
    # Other Image sources (e.g. Flash program banks) can activate before the
    # native model. Follow this parked slot, then its own release interval.
    restored = next((row for row in re.finditer(
        r"ROLE_NATIVE_IMAGE_RESTORE_PASS slot=(\d+) source_bytes=(\d+) move_ops=1 crc_cpu_ops=1 fenced=1", log)
        if parked and row[1] == parked[1] and row.start() > parked.start()), None)
    released = re.search(r"ROLE_NATIVE_IMAGE_RELEASE bytes=(\d+) free_delta=(\d+) all_users_fenced=1",
                         log[restored.end():]) if restored else None
    release_at = restored.end() + released.start() if released else -1
    loaded = log.find("M6_NATIVE_MODEL_LOADED ")
    if not parked or not restored or not released or not parked.start() < restored.start() < release_at < loaded:
        raise AssertionError("Missing fenced native Image activation/release lifecycle")
    size = int(parked[2])
    if (size < 4096 or int(parked[1]) != int(restored[1]) or size != int(restored[2]) or
        size != int(released[1]) or int(released[2]) != (size + 511) // 512 * 512):
        raise AssertionError("Changed native Image identity or released RAM size")
    return dict(pass_=True, source_bytes=size, released_ram_bytes=int(released[2]),
                move_ops=1, crc_cpu_ops=1, boundary="actual activation Move/CRC fences and released RAM; not second-model activation")


def replay(job, config, oracle_result, cold=False):
    """Same kernel, loader and VM profile; component and source-model gates."""
    context = config["context"]
    build = json.loads((job / "inputs.json").read_text())["build"]
    pack = context.get("source_pack")
    disk = Path(pack["image_disk"] if pack else context["disk"])
    if pack:
        if cold or context.get("paired_control"):
            raise ValueError("Source-pack component boot is not a small-profile cold/performance pair")
    root = job / ("native-cold" if cold else "native-context")
    root.mkdir()
    result = dict(
        pass_=False,
        diagnostic=True,
        full_native_step=False,
        cold=cold,
        boundary="same-kernel fresh idle-context replay and native component execution",
    )
    started = False
    try:
        if cold:
            from serve.eval.cold import evict
            result["cold_files"] = [evict(path) for path in (job / "bzImage", disk)]
        with Path("/workspaces/gpu.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            with launch(
                ["qemu-system-x86_64"] if pack else ["qemu-system-x86_64", "-kernel", str(job / "bzImage"), "-append", "nokaslr"],
                root,
                profile="offload" if pack else "small",
                timing_disk=Path(pack["disk"]) if pack else disk,
                firmware_disk=Path(pack["firmware_disk"]) if pack else None,
                lock_held=True,
            ) as vm:
                started = True
                # Source-pack readiness includes fresh multi-GiB Tensor loading
                # before the joint model Step's own90s execution deadline.
                deadline = time.monotonic() + (180 if pack else 90)
                while True:
                    log = (root / "eval-boot.log").read_text(errors="replace")
                    ready = "SERVE_READY port=8000" if pack else "ROLE_NATIVE_COMPONENTS_READY full_step=0"
                    if ready in log:
                        break
                    if any(
                        x in log
                        for x in (
                            "M6_NATIVE_FAIL",
                            "ROLE_GPU_BOOT_ERROR",
                            "ROLE_EXCEPTION",
                            "ROLE_GPU_IMAGE_ERROR",
                            "M3_BOOT_END status=-",
                            "ROLE_OFFLOAD_SOURCE_ERROR",
                            "ROLE_STRATA_JOINT_ERROR",
                            "ROLE_STRATA_PROGRAM_IMAGE_ERROR",
                            "ROLE_STRATA_DATA_IMAGE_ERROR",
                            "ROLE_STRATA_CONTROL_IMAGE_ERROR",
                            "ROLE_STRATA_GRAPH_FRAME_ERROR",
                        )
                    ):
                        raise RuntimeError("Native context replay fault: " + log[-4000:])
                    if vm.poll() is not None or time.monotonic() > deadline:
                        raise RuntimeError("Native context replay timeout: " + log[-4000:])
                    time.sleep(0.01)
                vm.verify()
                if pack:
                    # Component receipts are observations, including reference
                    # differences. Request completion remains the run boundary.
                    def receipt(name):
                        match = re.search(r"^" + re.escape(name) + r" (.*)$", log, re.M)
                        return {key: int(value) if value.isdigit() else value
                                for key, value in re.findall(r"(\w+)=([^ ]+)", match[1])} if match else {}
                    result["native_image"] = native_image_summary(log)
                    result["source_pack"] = dict(
                        pack,
                        ple=receipt("ROLE_OFFLOAD_SOURCE_PASS"),
                        experts=receipt("ROLE_OFFLOAD_SOURCE_EXPERT_PASS"),
                        demand=receipt("ROLE_OFFLOAD_DEMAND_EXPERT_PASS"),
                        reference=receipt("ROLE_OFFLOAD_SOURCE_REFERENCE"),
                        ple_reference=receipt("ROLE_OFFLOAD_PLE_REFERENCE"),
                        forward=receipt("ROLE_STRATA_JOINT_FORWARD_PASS"),
                        completed_forward_steps=log.count("ROLE_STRATA_JOINT_FORWARD_PASS "),
                        retirement_observed="ROLE_STRATA_JOINT_RETIRE_PASS " in log,
                        full_offload_forward="ROLE_STRATA_JOINT_FORWARD_PASS " in log,
                        boundary="source-pack component and completed Flash Step observations; not model2 HTTP")
                inherited = re.search(
                    r"M3_NATIVE_CONTEXT_INHERIT channel=[0-9a-f]+ compute=cec0 copy=cab5 put=0 captured_model_work=0", log)
                if pack:
                    inherited = re.search(r"M3_CHANNEL_INHERIT channels=[1-9][0-9]* empty=1 snapshot_queues=0", log)
                result["inherited_channel_observed"] = bool(inherited)
                result["ordered_chain_observed"] = (
                    "M6_NATIVE_CHAIN_PASS kernels=1 copies=1 releases=2 posts=1 gpu_wait=1" in log)
                collect(vm, config)
                result["components"] = compare(log, config, oracle_result, output_dir=root)
                result["page_fault_samples"] = [
                    {key:int(value) for key,value in re.findall(r"(\w+)=(\d+)",line)}
                    for line in re.findall(r"^M6_NATIVE_FAULT_SAMPLE (.*)$",log,re.M)]
                result["page_fault_boundary"] = (
                    "one-thread first-touch VRAM page, owner-polled actual replay ring, "
                    "common Move publication after MMU map fence, START_ACK_ALL, kernel SYS release; "
                    "CPU elapsed includes polling and submission, not pure hardware latency")
                result["dma_receipt_observed"] = (
                    "M6_NATIVE_DMA_PASS bytes=20480 payload=12345 guard=37 transfers=3 releases=3 retired=1 virtual=1" in log)
                data = (root / "native-output-3.bin").read_bytes()
                expected = bytearray([0xA5]) * 20480
                expected[37 : 37 + 12345] = bytes((i * 37 + 11) % 251 for i in range(12345))
                result["dma_compared_bytes"] = min(len(data), len(expected))
                result["dma_mismatched_bytes"] = (
                    sum(a != b for a, b in zip(data, expected)) + abs(len(data) - len(expected)))
                if context.get("model"):
                    deadline = time.monotonic() + 90
                    while "SERVE_READY port=8000" not in log:
                        log = (root / "eval-boot.log").read_text(errors="replace")
                        if any(marker in log for marker in ("ROLE_RUNTIME_ERROR", "ROLE_EXCEPTION", "ROLE_GPU_OWNER_ERROR")):
                            raise RuntimeError("Native model initialization fault: " + log[-4000:])
                        if vm.poll() is not None or time.monotonic() > deadline:
                            raise RuntimeError("Native model readiness timeout: " + log[-4000:])
                        time.sleep(0.01)
                    if "M6_NATIVE_MODEL_LOADED " not in log or (not pack and "MODEL_GPU_BUCKET " in log):
                        raise AssertionError("Native model provider identity missing or captured execution observed")
                    if pack:
                        # Both providers are loaded by the one Image. Select
                        # native explicitly before any model request here.
                        import http.client
                        connection = http.client.HTTPConnection(vm.host, 8000, timeout=10)
                        try:
                            connection.request("POST", "/modelos_gpu_path/native", body=b"")
                            response = connection.getresponse()
                            if response.status != 200 or json.loads(response.read()) != {}:
                                raise AssertionError("Canonical source-pack gate could not select native Steps")
                        finally:
                            connection.close()
                        result["gpu_path"] = "native"
                    from serve.eval import job as controller
                    from serve.eval.gates import Oracle
                    from serve.eval.guest import client_affinity
                    previous = controller.ORACLE
                    controller.ORACLE = Oracle(job / "oracle.json", job / "libmodelos_gate.so")
                    try:
                        cases = [case for case in controller.ORACLE.cases
                                 if (case.get("batch"), case.get("input_length"), case.get("outputs"))
                                 in [(1,128,128),(64,128,128),(1,64,1),(1,512,1)]]
                        if len(cases) != 8:
                            raise AssertionError("Incomplete native model exact corpus")
                        with client_affinity():
                            result["model_cases"] = []
                            for case_index, case in enumerate(cases[:1] if cold else cases):
                                try:
                                    result["model_cases"].append(controller.request(vm.host, case,
                                        observed_path=root / f"model-case-{case_index}-observed.json"))
                                except Exception as error:
                                    raise RuntimeError(f"Native model case {case_index} failed: {error!r}") from error
                        result["native_model_exact_tokens"] = sum(case["tokens"] for case in result["model_cases"])
                        result["native_model_exact_text"] = True
                        first = result["model_cases"][0]["first_token_monotonic_ns"]
                        result["resume_to_first_token_s"] = (first - vm.record["guest_resume_monotonic_ns"]) / 1e9
                        result["boundary"] = "native source forward vs retained original-worker exact corpus; uncaptured gates pending"
                        if config.get("model_oracle") and not cold:
                            original = oracle_result.get("model", {})
                            if not original.get("pass_") or not original.get("cases"):
                                raise AssertionError("Uncaptured original-worker outputs missing")
                            result["uncaptured_cases"] = []
                            with client_affinity():
                                for case_index, case in enumerate(original["cases"]):
                                    result["uncaptured_cases"].append(controller.request(vm.host, case,
                                        observed_path=root / f"uncaptured-case-{case_index}-observed.json"))
                            shapes = {(case["batch"], case["input_length"]) for case in original["cases"]}
                            if (not any(batch not in (1,4,16,32,64) for batch, _ in shapes)
                                or not any(length not in (64,128,512,1024) for _, length in shapes)):
                                raise AssertionError("Missing explicit uncaptured batch and length gates")
                            result["full_native_step"] = True
                            result["boundary"] = "source-native full forward exact on retained and explicit uncaptured batch/length cases; no captured whole programs"
                        if context.get("http_scene") and not cold:
                            from tests.model_lifecycle import execute as http_scene
                            qwen_case = next(case for case in cases if case["batch"] == 1 and case["input_length"] == 128 and case["outputs"] == 128)
                            result["many_model_http"] = http_scene(vm, job, root, context["http_scene"], qwen_case)
                        if build.get("gpu_placement_steps") and not cold:
                            result["placement"] = placement_cycle(vm, cases[0], root, controller.request, autonomous=bool(build.get("gpu_placement_progress")))
                        if build.get("gpu_relocation"):
                            current = (root / "eval-boot.log").read_text(errors="replace")
                            result["relocation"] = relocation_summary(current, full=not cold)
                    finally:
                        controller.ORACLE = previous
        if pack:
            verify_source_pack(pack)
        from serve.eval.guest import vendor

        result["vendor_after"] = hex(vendor())
        if result["vendor_after"] != "0x10de":
            raise RuntimeError("Invalid real vendor after native replay")
        result["pass_"] = True
        return result
    except BaseException as error:
        result["error"] = repr(error)
        if started:
            from serve.eval.guest import vendor, STOP

            if vendor() == 0xFFFF:
                STOP.write_text("Native context replay vendor ffff; last guest " + str(root) + "\n")
            else:
                from serve.eval.health import health, HealthSetupError

                try:
                    result["health"] = health(job)
                except HealthSetupError as failure:
                    result["health_not_run"] = str(failure)
                except Exception as failure:
                    result["health_error"] = repr(failure)
                    STOP.write_text(
                        "Stock CUDA health failed after native replay; last guest "
                        + str(root)
                        + "\n"
                    )
        raise
    finally:
        save(root / "done.json", result)


def pair_summary(native, control, native_cold, control_cold):
    """A complete shape/restore diagnostic pair, not a parity or SLO claim."""
    if not all(row.get("pass_") is True for row in (native, control, native_cold, control_cold)):
        raise ValueError("Incomplete native/control pair")
    expected = {(1, 128, 128), (64, 128, 128), (1, 64, 1), (1, 512, 1)}
    rows = []
    native_rows, control_rows = native.get("model_cases", []), control.get("cases", [])
    if len(native_rows) != 8 or len(control_rows) != 8:
        raise ValueError("Incomplete paired warm corpus")
    shapes = []
    for a, b in zip(native_rows, control_rows):
        shape = tuple(a[k] for k in ("batch", "input", "output"))
        if shape != tuple(b[k] for k in ("batch", "input", "output")):
            raise ValueError("Different paired warm inputs")
        for row in (a, b):
            if row.get("tokens") != shape[0] * shape[2]:
                raise ValueError("Incomplete paired warm response")
        shapes.append(shape)
        rows.append(dict(batch=shape[0], input=shape[1], output=shape[2],
                         native_complete_ms=a["complete_ms"], control_complete_ms=b["complete_ms"],
                         native_exact_tokens=a.get("exact_tokens"), native_exact_text=a.get("exact_text"),
                         control_exact_tokens=b.get("exact_tokens"), control_exact_text=b.get("exact_text")))
    if set(shapes) != expected or any(shapes.count(shape) != 2 for shape in expected):
        raise ValueError("Missing paired plan shape")
    for item, key in [(native_cold, "model_cases"), (control_cold, "cases")]:
        cases = item.get(key, [])
        if (len(cases) != 1 or cases[0].get("tokens") != 128
            or tuple(cases[0].get(k) for k in ("batch", "input", "output")) != (1, 128, 128)
            or item.get("cold") is not True or item.get("resume_to_first_token_s", 0) <= 0):
            raise ValueError("Missing completed cold first-token pair")
    return dict(pass_=True, diagnostic=True, warm_pairs=rows, samples_per_shape=2, cold_pairs=1,
                native_resume_to_first_token_s=native_cold["resume_to_first_token_s"],
                control_resume_to_first_token_s=control_cold["resume_to_first_token_s"],
                cold_reference=dict(native_exact_tokens=native_cold["model_cases"][0].get("exact_tokens"),
                                    native_exact_text=native_cold["model_cases"][0].get("exact_text"),
                                    control_exact_tokens=control_cold["cases"][0].get("exact_tokens"),
                                    control_exact_text=control_cold["cases"][0].get("exact_text")),
                boundary="same-session four-shape exact pair, two warm requests per shape and first-token timing of one complete exact cold 128-token stream per image; includes native boot component checks; not final tables or performance parity")


def cached_control(config):
    path = Path(config["manifest"])
    data = path.read_bytes()
    cache = json.loads(data)
    if (cache.get('format') != 'modelos-native-control-cache-v1' or cache.get('host_boot_id') != Path('/proc/sys/kernel/random/boot_id').read_text().strip() or cache.get('result', {}).get('pass_') is not True):
        raise ValueError("Different host session, control or exact corpus in cache")
    return cache["result"]


def paired_control(job, config, oracle_result, native_result):
    """Use the existing control guest inside the same queued suite."""
    from serve.eval import job as controller
    from serve.eval.guest import vendor, STOP
    result = dict(pass_=False, diagnostic=True)
    try:
        def control(name, cold):
            with Path("/workspaces/gpu.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                row = controller.guest(job / name, "current", cold=cold, cold_full_text=cold)
            if not row.get("pass_"):
                if vendor() != 0xFFFF:
                    from serve.eval.health import health, HealthSetupError
                    try:
                        result["health"] = health(job)
                    except HealthSetupError as error:
                        result["health_not_run"] = str(error)
                    except Exception as error:
                        result["health_error"] = repr(error)
                        STOP.write_text("Stock health failed after native/control pair; last guest " + str(job / name) + "\n")
                raise RuntimeError("Fixed control pair failed: " + str(job / name))
            return row
        cache = config["context"].get("control_warm")
        warm = cached_control(cache) if cache else control("native-control-warm", False)
        result["control_warm_reused"] = cache
        cold_native = replay(job, config, oracle_result, cold=True)
        cold_control = control("native-control-cold", True)
        result.update(pair_summary(native_result, warm, cold_native, cold_control))
        return result
    finally:
        save(job / "native-pair.json", result)


def oracle_script(root, data, config):
    """All Torch/JIT writes stay in the submission-owned cache, even when
    producing only coefficients in the stock guest's read-only root."""
    cache = root / "worker-cache"
    for name in ("home", "tmp", "triton", "inductor"):
        (cache / name).mkdir(parents=True, exist_ok=True)
    environment = dict(HOME=str(cache / "home"), TMPDIR=str(cache / "tmp"),
        TRITON_CACHE_DIR=str(cache / "triton"), TORCHINDUCTOR_CACHE_DIR=str(cache / "inductor"),
        XDG_CACHE_HOME=str(cache / "home/.cache"), PYTHONDONTWRITEBYTECODE="1",
        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    prefix = "set -eu\nexport LD_LIBRARY_PATH=/usr/lib\nexport " + shlex.join([key+"="+value for key,value in environment.items()]) + "\n"
    script = Path(fixture_module().__file__)
    # This is the accepted stock OS payload. No baseline CPU/RAM/NIC setup is
    # selected here; the shared launcher applies the existing small profile.
    commands = [shlex.join(["/usr/bin/python3", str(script), "cuda-oracle", str(data)])]
    if config.get("matmul_inventory"):
        tool=config["matmul_inventory"]
        commands.append(shlex.join(['/workspaces/venvs/perf-sglang/bin/python', str(Path(__file__).with_name('matmul_inventory.py')), 'produce', str(data / 'matmul-inventory'), '--manifest', tool['manifest']]))
    if config.get("attention_inventory"):
        tool=config["attention_inventory"]
        from serve.eval.baselines import command as baseline_command
        _, cuda_environment = baseline_command("sglang-stock", data, cache, Path(__file__).parents[2])
        commands.append("export " + shlex.join([key+"="+cuda_environment[key]
            for key in ("CUDA_HOME", "PATH", "LD_LIBRARY_PATH")]))
        commands.append(shlex.join(['/workspaces/venvs/perf-sglang/bin/python', str(Path(__file__).with_name('attention_inventory.py')), 'produce', str(data / 'attention-inventory'), '--manifest', tool['manifest']]))
    if config.get("linear_check"):
        tool=config["linear_check"]
        from serve.eval.baselines import command as baseline_command
        _, cuda_environment = baseline_command("sglang-stock", data, cache, Path(__file__).parents[2])
        # Reuse the accepted toolchain paths for original attention's JIT.
        # No baseline command or flags are changed; only this component runs.
        commands.append("export " + shlex.join([key+"="+cuda_environment[key]
            for key in ("CUDA_HOME", "PATH", "LD_LIBRARY_PATH")]))
        commands.append(shlex.join(['/workspaces/venvs/perf-sglang/bin/python', str(Path(__file__).with_name('linear_check.py')), 'run', str(data / 'linear-check'), '--manifest', tool['manifest']]))
    if config.get("rotary_oracle"):
        commands.append(shlex.join(["/workspaces/venvs/perf-sglang/bin/python",
            str(Path(__file__).with_name("model_oracle.py")), "--rotary-output", str(data / "rotary")]))
    worker_config = config.get("model_oracle")
    worker_command = None
    if worker_config:
        from serve.eval.baselines import command as baseline_command
        model_adapter = importlib.import_module("serve.gpu-native.model_oracle")
        model_adapter.verify(worker_config)
        argv, environment = baseline_command("sglang-stock", worker_config["model"], cache, Path(__file__).parents[2])
        if worker_config.get("numerical") is not None:
            from serve.image.native_numerics import oracle_arguments
            extra = oracle_arguments(worker_config["numerical"])
            if any(flag in argv for flag in extra[::2]):
                raise ValueError("Ambiguous original-worker numerical command")
            argv += extra
        worker_command = dict(environment=environment, argv=argv,
                              numerical=worker_config.get("numerical"),
                              boundary="untimed original-worker oracle with ModelImage numerical identity; performance baseline unchanged")
        save(root / "original-worker-command.json", worker_command)
        commands.append("exec env " + shlex.join([key + "=" + value for key, value in environment.items()] + argv))
    (root / "guest.sh").write_text(
        prefix + "\n".join(commands) + "\n")
    return worker_config, worker_command


def oracle(job, config):
    """Acquire the stock-CUDA bytes, with a short hold on the existing GPU lock."""
    source = Path(config["bundle"])
    root = job / "native-cuda"
    root.mkdir()
    data = root / "data"
    shutil.copytree(source, data)
    worker_config, worker_command = oracle_script(root, data, config)
    stock.prepare(root)
    try:
        with Path("/workspaces/gpu.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            with launch(stock.payload(root), root, profile="small", lock_held=True) as vm:
                deadline = time.monotonic() + (600 if worker_config or config.get("linear_check") or config.get("attention_inventory") else 90)
                while True:
                    log = (root / "eval-boot.log").read_text(errors="replace")
                    ready = "The server is fired up and ready to roll!" if worker_config else "PERF_JOB_EXIT=0"
                    if ready in log:
                        break
                    if vm.poll() is not None or time.monotonic() > deadline:
                        raise RuntimeError("Native CUDA oracle failed: " + log[-3000:])
                    time.sleep(0.05)
                if worker_config:
                    from serve.eval.guest import client_affinity
                    with client_affinity():
                        importlib.import_module("serve.gpu-native.model_oracle").query(f"http://{vm.host}:8000", worker_config, data)
        result = json.loads((data / "cuda-oracle.json").read_text())
        if not result["pass_"] or not result["guards_exact"]:
            raise AssertionError("CUDA oracle did not pass")
        if config.get("matmul_inventory"):
            inventory=json.loads((data/"matmul-inventory/inventory.json").read_text())
            if inventory.get("pass_") is not True:
                raise AssertionError("Matmul kernel inventory incomplete")
            result["matmul_inventory"]={'shapes': inventory['workload']['shapes'], 'launches': len(inventory['launches']), 'bytes': inventory['bytes'], 'boundary': inventory['boundary']}
        if config.get("linear_check"):
            check=json.loads((data/"linear-check/done.json").read_text())
            if check.get("pass_") is not True:
                raise AssertionError("Source linear component arithmetic failed")
            result["linear_check"] = check
        if config.get("attention_inventory"):
            inventory=json.loads((data/"attention-inventory/inventory.json").read_text())
            if inventory.get("pass_") is not True:
                raise AssertionError("Original attention inventory failed")
            result["attention_inventory"] = dict(cases=len(inventory['workload']['records']), launches=len(inventory['launches']), bytes=inventory['bytes'], boundary=inventory['boundary'])
        for kind in ("wmma", "argmax"):
            if kind not in result:
                continue
            w = result[kind]
            if not w["pass_"] or not w["guards_exact"] or not w["cpu_exact"]:
                raise AssertionError(kind + " CUDA/CPU oracle did not pass")
            path = data / ("cuda-" + kind + "-output.bin")
            w["output"] = str(path)
        result["output"] = str(data / "cuda-output.bin")
        result["fixture"] = str(data / "fixture.json")
        if worker_config:
            result["model"] = json.loads((data / "model-oracle.json").read_text())
            result["model"]["worker_command"] = worker_command
            if not result["model"].get("pass_"):
                raise AssertionError("Original-worker uncaptured model oracle failed")
        if config.get("rotary_oracle"):
            rotary = json.loads((data / "rotary/rotary.json").read_text())
            if (not rotary.get('pass_') or rotary.get('format') != 'modelos-source-cuda-rotary-v1'):
                raise AssertionError("Source CUDA rotary input production failed")
            result["rotary"] = dict(rotary, directory=str(data / "rotary"))
        save(root / "done.json", result)
        # The stock input is reproducible; keep the actual console/bytes and
        # shared-launcher record, not another compressed driver copy.
        (root / "init.cpio.gz").unlink(missing_ok=True)
        shutil.rmtree(root / "init-root")
        return result
    except Exception as error:
        failure = dict(pass_=False, error=repr(error), boundary="stock CUDA kernel oracle")
        from serve.eval.guest import vendor, STOP

        if vendor() == 0xFFFF:
            STOP.write_text("Real vendor ffff after native oracle; last guest " + str(root) + "\n")
        else:
            from serve.eval.health import health, HealthSetupError

            try:
                failure["health"] = health(job)
            except HealthSetupError as setup:
                failure["health_not_run"] = str(setup)
            except Exception as fault:
                failure["health_error"] = repr(fault)
                STOP.write_text(
                    "Stock CUDA health failed after native oracle; last guest " + str(root) + "\n"
                )
        save(root / "done.json", failure)
        raise
    finally:
        shutil.rmtree(root / "worker-cache", ignore_errors=True)
        # Failed arithmetic/setup checks retain their console, receipts and
        # tensors too, but not another reproducible stock-driver input tree.
        # The VM and any health witness have exited before reaching this point.
        (root / "init.cpio.gz").unlink(missing_ok=True)
        shutil.rmtree(root / "init-root", ignore_errors=True)


def collect_training_forward(vm, config):
    """Retain real initial logits and derive only the first diagnostic loss.

    No host forward, parameter update or reference activation is substituted.
    The GPU has fenced all64 rows. Stable CPU cross entropy is a comparison
    derived from those bytes, not a guest training loss kernel or loss curve.
    """
    import array
    import math
    import struct
    import sys

    probe = config["forward"]
    log = (vm.run_dir / "eval-boot.log").read_text(errors="replace")
    records = re.findall(r"M7_TRAINING_LOGITS physical=([0-9a-f]+) bytes=(\d+) rows=64 vocabulary=151936 dtype=BF16 retained_ram=1 compute_fenced=1", log)
    if len(records) != 1 or "M7_TRAINING_FORWARD_PASS rows=64 causal_requests=1 projections=56" not in log:
        raise AssertionError("Real initial LoRA forward/receipt missing or duplicated")
    step = probe.get("reference_step", 0)
    effects=re.search(r"initial_B_zero=(\d+) compute_fenced=1 backward=(\d+) optimizer=(\d+) reference_step=(\d+)",log)
    forward_identity_observed=bool(effects and int(effects[1])==int(step==0) and int(effects[4])==step)
    observed_effects=dict(backward=bool(int(effects[2])),optimizer=bool(int(effects[3]))) if effects else None
    physical, size = int(records[0][0], 16), int(records[0][1])
    if size != 64 * 151936 * 2 or physical < 0x100000 or physical + size > 24 << 30:
        raise AssertionError("Invalid training logits receipt extent")
    path = vm.run_dir / ("training-initial-logits.bf16" if step == 0 else "training-restored-logits.bf16")
    if path.exists() or sys.byteorder != "little":
        raise AssertionError("Unsupported or duplicate training logits receipt")
    reply = vm.qmp("human-monitor-command", {"command-line":
        f"pmemsave 0x{physical:x} {size} {json.dumps(str(path))}"})
    if reply or not path.is_file() or path.stat().st_size != size:
        raise AssertionError("Incomplete training logits receipt")
    row_losses = []
    with path.open("rb") as stream:
        for label in probe["labels"]:
            raw = stream.read(151936 * 2)
            words = array.array("I", (word << 16 for (word,) in struct.iter_unpack("<H", raw)))
            values = array.array("f")
            values.frombytes(words.tobytes())
            if len(values) != 151936 or not all(math.isfinite(v) for v in values):
                raise AssertionError("Non-finite/incomplete native training logits")
            maximum = max(values)
            row_losses.append(maximum + math.log(math.fsum(math.exp(v - maximum) for v in values)) - values[label])
        if stream.read(1) or len(row_losses) != 64:
            raise AssertionError("Different training token count")
    loss = math.fsum(row_losses) / 64
    reference = probe["initial_loss"]
    tolerance = probe["tolerance"]
    error = abs(loss - reference)
    result = dict(pass_=True, numerical_match=error <= tolerance["absolute"] + tolerance["relative"] * abs(reference),
        native_loss=loss, reference_loss=reference, reference_step=step, absolute_error=error,
        forward_identity_observed=forward_identity_observed, observed_training_effects=observed_effects,
        tolerance=tolerance, row_losses=row_losses, logits_file=path.name,
        reference_producer_commit=probe["reference_producer_commit"],
        boundary="Full actual native LoRA forward on retained reference state; loss derived on host from fenced BF16 logits. State restoration is not a native optimizer transition; source loss/head/norm derivatives are reported separately. No full backbone backward, optimizer or eight-step curve qualification.")
    timing=re.search(r"M7_TRAINING_STEP_TIME elapsed_ns=(\d+) input_rows=(\d+) compute_fenced=1 readback_excluded=1",log)
    if timing:
        result['step_time']=dict(elapsed_ns=int(timing[1]),input_rows=int(timing[2]),
            boundary='CPU submit through completed native forward/backward/optimizer fence; excludes binding, reservation, initialization and diagnostic readback')
    if probe.get("activations"):
        records = re.findall(r"M7_TRAINING_ACTIVATIONS physical=([0-9a-f]+) bytes=(\d+) layers=28 rows=64 width=1024 rank=8 padded_rank=128 retained_ram=1 compute_fenced=1", log)
        if len(records) != 1 or "M7_TRAINING_ACTIVATIONS_RETIRED layers=28 views=84 model_objects=1 mmu_fenced=1" not in log:
            raise AssertionError("Activation Tensor completion/retirement missing")
        address, count = int(records[0][0], 16), int(records[0][1])
        if address != physical + size or count != 28 * 163840:
            raise AssertionError("Different activation receipt extent")
        tape = vm.run_dir / "training-activations.bf16"
        if tape.exists():
            raise AssertionError("Duplicate activation receipt")
        reply = vm.qmp("human-monitor-command", {"command-line":
            f"pmemsave 0x{address:x} {count} {json.dumps(str(tape))}"})
        if reply or not tape.is_file() or tape.stat().st_size != count:
            raise AssertionError("Incomplete activation receipt")
        layers = []
        with tape.open("rb") as stream:
            for layer in range(28):
                for view, size_ in (("x", 131072), ("zq", 16384), ("zv", 16384)):
                    raw = stream.read(size_)
                    words = array.array("H")
                    words.frombytes(raw)
                    if len(raw) != size_ or any(w & 0x7f80 == 0x7f80 for w in words):
                        raise AssertionError("Nonfinite/incomplete native activation")
                    if view != "x" and any(words[r * 128 + c] & 0x7fff for r in range(64) for c in range(8, 128)):
                        raise AssertionError("Nonzero padded activation rank")
                layers.append(dict(layer=layer, finite=True, padded_z_zero=True))
        result["activation_tape"] = dict(file=tape.name, bytes=count, layers=layers,
            model_objects=1, views=84, compute_fenced=True, readback_fenced=True, mmu_retired=True,
            boundary="Actual native x/z from all28 layers, separate owner Tensor with84 views; finite and padded ranks checked. No reference activations, backward or gradients substituted.")
    if probe.get("loss_gradient"):
        from serve.training.loss_backward import collect_native
        result["loss_gradient"] = collect_native(vm,probe,path,physical,log)
    if probe.get("head_gradient"):
        from serve.training.head_backward import collect_native as collect_head
        result["head_gradient"] = collect_head(vm,probe,log)
    if probe.get("norm_gradient"):
        from serve.training.head_backward import collect_native_norm
        result["norm_gradient"] = collect_native_norm(vm,probe,log)
    if probe.get("down_gradient"):
        from serve.training.head_backward import collect_native_down
        result["down_gradient"] = collect_native_down(vm,probe,log)
    if probe.get("silu_gradient"):
        from serve.training.head_backward import collect_native_silu
        result["silu_gradient"] = collect_native_silu(vm,probe,log)
    if probe.get("gate_up_gradient"):
        from serve.training.head_backward import collect_native_gate_up
        result["gate_up_gradient"] = collect_native_gate_up(vm,probe,log)
    if probe.get("post_norm_gradient"):
        from serve.training.head_backward import collect_native_norm
        result["post_norm_gradient"] = collect_native_norm(vm,probe,log,post=True)
    if probe.get("attention_output_gradient"):
        from serve.training.head_backward import collect_native_projection
        result["attention_output_gradient"] = collect_native_projection(vm, probe, log,
            name="attention_output_gradient", prefix="output", wire="OUTPUT",
            upstream="training-post-norm-gradient.bf16")
    if probe.get("attention_gradient"):
        from serve.training.head_backward import collect_native_projection
        result["attention_gradient"] = collect_native_projection(vm, probe, log,
            name="attention_gradient", prefix="attention", wire="ATTENTION",
            upstream="training-output-gradient.bf16")
    if probe.get("qk_norm_rope_gradient"):
        from serve.training.head_backward import collect_native_projection
        result["qk_norm_rope_gradient"] = collect_native_projection(vm, probe, log,
            name="qk_norm_rope_gradient", prefix="qk_norm_rope", wire="QK_NORM_ROPE",
            upstream="training-attention-gradient.bf16")
    if probe.get("qkv_projection_gradient"):
        from serve.training.head_backward import collect_native_projection
        result["qkv_projection_gradient"] = collect_native_projection(vm, probe, log,
            name="qkv_projection_gradient", prefix="qkv", wire="QKV",
            upstream="training-qk_norm_rope-gradient.bf16")
    if probe.get("layer_gradient"):
        from serve.training.head_backward import collect_native_projection
        result["layer_gradient"] = collect_native_projection(vm,probe,log,
            name="layer_gradient",prefix="layer",wire="LAYER",
            upstream="training-final-norm-gradient.bf16")
    if probe.get("backbone_gradient"):
        from serve.training.backbone import collect
        result["backbone_gradient"]=collect(vm,probe,log)
    if probe.get("attention_inputs"):
        from serve.training.attention_backward import collect_inputs
        result["attention_inputs"] = collect_inputs(vm, probe, log)
    if step == 0:
        result.update(native_initial_loss=loss, reference_initial_loss=reference)
    save(vm.run_dir / ("training-initial-forward.json" if step == 0 else "training-restored-forward.json"), result)
    if probe.get("optimizer"):
        from serve.training.optimizer import collect_mutations
        result["optimizer"]=collect_mutations(vm,probe,log)
    return result


def collect(vm, config=None):
    """Read immutable, fenced receipt bytes after requests/idle accounting.

    The compute outputs, mappings and channel have already retired. Only the
    small CPU receipt objects remain. QMP reads RAM without suspending a GPU
    holder or changing any VM/device setup; no hashes replace byte comparison.
    """
    log = (vm.run_dir / "eval-boot.log").read_text(errors="replace")
    records = re.findall(
        r"M6_NATIVE_RESULT kind=(\d+) physical=([0-9a-f]+) bytes=(\d+) retained_ram=1", log
    )
    if not records:
        return None  # historical serial-byte fixtures remain readable
    allowed = {1: 65536, 2: 65536, 3: 65536, 4: 65536}
    if config is not None:
        manifest = fixture_module().validate(Path(config["bundle"]))
        for case in manifest.get("training_backward", {}).get("cases", []) + manifest.get("training_optimizer", {}).get("cases", []) + manifest.get("training_lora_forward", {}).get("cases", []) + manifest.get("training_lora_pointwise", {}).get("cases", []) + manifest.get("training_lora_base", {}).get("cases", []) + manifest.get("training_lora_strided", {}).get("cases", []):
            allowed[case["slot"]] = case["buffers"]["output"]["bytes"]
    outputs = {}
    for kind, physical, size in records:
        kind, physical, size = int(kind), int(physical, 16), int(size)
        if (
            kind not in allowed
            or str(kind) in outputs
            or not 0 < size <= allowed.get(kind, 0)
            or physical < 0x100000
            or physical + size > 0x40000000
        ):
            raise AssertionError("Invalid or duplicate native receipt RAM range")
        path = vm.run_dir / f"native-output-{kind}.bin"
        if path.exists():
            raise AssertionError("Native output receipt already exists")
        reply = vm.qmp(
            "human-monitor-command",
            {"command-line": f"pmemsave 0x{physical:x} {size} {json.dumps(str(path))}"},
        )
        if reply or not path.is_file() or path.stat().st_size != size:
            raise AssertionError("Incomplete native RAM output receipt")
        outputs[str(kind)] = dict(file=path.name, physical=physical, bytes=size)
    save(
        vm.run_dir / "native-output.json",
        dict(
            format_version=1,
            outputs=outputs,
            boundary="Post-request QMP read of immutable CPU receipt objects; full bytes retained",
        ),
    )
    return outputs


def compare_bytes(log, manifest, oracle_result, tag, bytes_tag, output_dir=None):
    """One required case, with separate byte/release identity and no omissions."""
    begin = re.findall(tag + r"_BEGIN bytes=(\d+) cubin=(\S+)", log)
    expected_size = manifest["buffers"]["output"]["bytes"]
    if (
        len(begin) != 1 or int(begin[0][0]) != expected_size
    ):
        raise AssertionError("Native case identity or output extent differs: " + tag)
    if "M6_NATIVE_RESULT " in log:
        if output_dir is None:
            raise AssertionError("Native RAM output receipt directory missing")
        kinds = {"M6_NATIVE_STAGE2": 1, "M6_NATIVE_WMMA": 2, "M6_NATIVE_ARGMAX": 4}
        if tag not in kinds:
            raise AssertionError("Unknown native output kind")
        kind = kinds[tag]
        descriptors = re.findall(
            rf"M6_NATIVE_RESULT kind={kind} physical=([0-9a-f]+) bytes=(\d+) retained_ram=1", log
        )
        receipt = json.loads((Path(output_dir) / "native-output.json").read_text())
        if receipt.get("format_version") != 1:
            raise AssertionError("Unsupported native RAM receipt")
        record = receipt["outputs"][str(kind)]
        if (
            len(descriptors) != 1
            or int(descriptors[0][0], 16) != record["physical"]
            or int(descriptors[0][1]) != expected_size
            or record["bytes"] != expected_size
            or record["file"] != f"native-output-{kind}.bin"
        ):
            raise AssertionError("Native RAM output identity differs")
        path = Path(output_dir) / record["file"]
        output = path.read_bytes()
        if len(output) != expected_size:
            raise AssertionError("Native RAM output extent differs")
    else:
        output = bytearray(expected_size)
        seen = bytearray(expected_size)
        for offset, hexdata in re.findall(bytes_tag + r" offset=(\d+) hex=([0-9a-f]+)", log):
            at, chunk = int(offset), bytes.fromhex(hexdata)
            end = at + len(chunk)
            if not chunk or end > expected_size or any(seen[at:end]):
                raise AssertionError("Native output overlaps or exceeds its extent")
            output[at:end], seen[at:end] = chunk, b"\x01" * len(chunk)
        if not all(seen):
            raise AssertionError("Native output bytes are missing: " + tag)
    end = re.findall(tag + r"_END release=(\d+) expected=(\d+)", log)
    if len(end) != 1 or not int(end[0][0]) or end[0][0] != end[0][1]:
        raise AssertionError("Native GPU release is incomplete: " + tag)
    p = manifest["output_payload"]
    lo, hi = p["offset"], p["offset"] + p["bytes"]
    sentinel = bytes([p["guard_byte"]])
    guards_exact = output[:lo] == sentinel * lo and output[hi:] == sentinel * (len(output)-hi)
    expected = Path(oracle_result["output"]).read_bytes()
    actual = output[lo:hi]
    matched = sum(a == b for a,b in zip(actual,expected))
    total = max(len(actual),len(expected))
    return dict(
        pass_=True,
        status="completed",
        exact_bytes=matched,
        compared_bytes=min(len(actual),len(expected)),
        mismatched_bytes=total-matched,
        mismatch_rate=(total-matched)/total if total else 0.0,
        guards_exact=guards_exact,
        grid=manifest["grid"],
        boundary="native GPU vs identical production cubin on stock CUDA",
    )


def compare(log, config, oracle_result, output_dir=None):
    """Completed fenced cases, with numerical agreement reported separately."""
    manifest = fixture_module().validate(Path(config["bundle"]))
    m = re.search(r"M6_NATIVE_AFFINE_PASS words=(\d+) matched=(\d+) guards=1 release=(\d+)", log)
    if not m or not int(m[1]) or not int(m[3]):
        raise AssertionError("Native affine completion/release receipt missing")
    result = compare_bytes(
        log, manifest, oracle_result, "M6_NATIVE_STAGE2", "M6_NATIVE_BYTES", output_dir
    )
    result["affine"] = dict(words=int(m[1]),matched=int(m[2]),
        mismatch_rate=1-int(m[2])/int(m[1]))
    if "wmma" in manifest:
        expected = oracle_result["wmma"]
        result["wmma"] = compare_bytes(
            log, manifest["wmma"], expected, "M6_NATIVE_WMMA", "M6_NATIVE_WMMA_BYTES", output_dir
        )
        result["wmma"]["shape"] = manifest["wmma"]["shape"]
        result["wmma"]["cpu_exact"] = expected.get("cpu_exact")
    if "argmax" in manifest:
        expected = oracle_result["argmax"]
        result["argmax"] = compare_bytes(
            log,
            manifest["argmax"],
            expected,
            "M6_NATIVE_ARGMAX",
            "M6_NATIVE_ARGMAX_BYTES",
            output_dir,
        )
        result["argmax"]["shape"] = manifest["argmax"]["shape"]
        result["argmax"]["cpu_exact"] = expected.get("cpu_exact")
    if "training_backward" in manifest:
        from serve.training.backward import compare as compare_backward
        result["training_backward"] = compare_backward(Path(config["bundle"]), manifest,
                                                       oracle_result["training_backward"], output_dir)
    if "training_lora_forward" in manifest:
        from tests.gpu_native.lora_forward import compare as compare_forward
        result["training_lora_forward"]=compare_forward(Path(config["bundle"]),manifest,oracle_result["training_lora_forward"],output_dir)
    if "training_lora_strided" in manifest:
        from tests.gpu_native.lora_strided import compare as compare_strided
        result["training_lora_strided"]=compare_strided(Path(config["bundle"]),manifest,oracle_result["training_lora_strided"],output_dir)
    if "training_lora_base" in manifest:
        from tests.gpu_native.lora_base import compare as compare_base
        result["training_lora_base"]=compare_base(Path(config["bundle"]),manifest,oracle_result["training_lora_base"],output_dir)
    if "training_lora_pointwise" in manifest:
        from tests.gpu_native.lora_pointwise import compare as compare_pointwise
        result["training_lora_pointwise"]=compare_pointwise(Path(config["bundle"]),manifest,oracle_result["training_lora_pointwise"],output_dir)
    if "training_optimizer" in manifest:
        from tests.gpu_native.optimizer import compare as compare_optimizer
        result["training_optimizer"] = compare_optimizer(Path(config["bundle"]), manifest, oracle_result["training_optimizer"], output_dir)
    return result
