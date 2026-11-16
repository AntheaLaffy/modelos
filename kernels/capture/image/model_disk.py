"""Explicit native model disks, separate from the system boot Image."""
from pathlib import Path
import json


def device_name(index):
    if type(index) is not int or not 0<=index<0xffffffff:raise ValueError('Invalid model disk ordinal')
    value=index+1;suffix=''
    while value:
        value,digit=divmod(value-1,26);suffix=chr(97+digit)+suffix
    return 'vd'+suffix

def device_index(device):
    if not isinstance(device,str) or not device.startswith('vd') or not device[2:]:raise ValueError('Invalid model disk name')
    index=0
    for c in device[2:]:
        if not 'a'<=c<='z':raise ValueError('Invalid model disk name')
        index=index*26+ord(c)-96
        if index>0xffffffff:raise ValueError('Model disk ordinal exceeds descriptor')
    return index-1


def describe(model, manifest):
    device = model.get('disk_device')
    device_index(device)
    path = (Path(model['directory']) / manifest['payload']['file']).resolve()
    size = manifest['payload']['bytes']
    if type(size) is not int or size <= 0 or size % 512 or path.stat().st_size != size:
        raise ValueError('Missing or truncated native model disk')
    return dict(path=str(path), device=device, bytes=size)


def catalog_inputs(inputs, default_catalog=None):
    """A complete ordered native catalogue, with the first entry as default.

    Every model carries a self-describing v3 disk. Geometry is read at
    activation, never emitted as C/Rust constants or rebuilt per scene.
    """
    rows = inputs.get('native_models')
    if rows is None:
        rows = [inputs['native_model']]
    if not isinstance(rows, list) or not rows:
        raise ValueError('Missing native model catalogue')
    result, devices, names, keys, paths = [], set(), set(), set(), set()
    for ordinal, original in enumerate(rows):
        model = dict(original)
        if not model.get('disk_device'):model['disk_device'] = device_name(ordinal)
        index = device_index(model['disk_device'])
        if index != ordinal or index in devices:
            raise ValueError('Native catalogue devices must be contiguous and unique')
        devices.add(index)
        directory = Path(model['directory'])
        manifest = json.loads((directory/'image.json').read_text())
        catalog_path = model.get('catalog') or (default_catalog if not ordinal else None)
        if catalog_path:
            from kernels.capture.image.native_image import apply_catalog
            manifest = apply_catalog(manifest, catalog_path)
        disk = describe(model, manifest)
        if disk['path'] in paths:
            raise ValueError('One native Image is shared by Instances, not duplicated catalogue devices')
        paths.add(disk['path'])
        from kernels.capture.image.native_descriptor import read_published
        from kernels.capture.image.native_image import HEADER
        with Path(disk['path']).open('rb') as stream:
            header = read_published(manifest, stream)
        if HEADER.unpack(header)[1] != 3:
            raise ValueError('Native activation requires a self-describing v3 model disk')
        catalog = manifest.get('catalog', {})
        key, name = catalog.get('key'), catalog.get('name')
        if key is None or name is None:
            raise ValueError('Native model has no catalogue identity')
        if (key is not None and key in keys) or (name is not None and name in names):
            raise ValueError('Native catalogue identities must be unique')
        if key is not None:keys.add(key)
        if name is not None:names.add(name)
        result.append(dict(model=model, manifest=manifest, disk=disk))
    return result


def source_input(data_report, native_catalog, programs, initializer, output):
    """One readonly weight pack plus its own small cold-parts device."""
    if data_report is None:return None
    manifest=json.loads(Path(data_report['manifest']).read_text())
    from kernels.capture.image.flash_parts import prepare
    parts=prepare(manifest['source_pack'],programs,initializer,output)
    disk=dict(path=parts['weights']['path'],bytes=parts['weights']['bytes'],
              device='vd'+chr(ord('a')+len(native_catalog)))
    device_index(disk['device'])
    if disk['path'] in {r['disk']['path'] for r in native_catalog}:
        raise ValueError('Flash and Native Images must name distinct model disks')
    parts['device']=device_name(len(native_catalog)+1);device_index(parts['device'])
    parts['source']=dict(disk)
    return dict(disk,parts_disk=parts)


def tokenizer_input(row):
    """The selected Image names its codec, explicitly or via its checkpoint.

    An Image's manifest records where its checkpoint was WHEN IT WAS
    PRODUCED, and the asset is immutable, so that path is provenance and
    may have moved since. The tokenizer is therefore taken from the
    checkpoint's directory name under the configured model root, and the
    manifest's own path is the fallback for a producer that wrote one
    outside it.
    """
    model,manifest=row['model'],row['manifest']
    name=model.get('tokenizer')
    if name is None:
        checkpoint=manifest.get('checkpoint',{}).get('path')
        if not checkpoint:raise ValueError('Native Image needs an explicit checkpoint tokenizer')
        recorded=Path(checkpoint)
        try:
            from tools.paths import paths
            name=paths['models']/recorded.parent.name/'tokenizer.json'
        except Exception:
            name=None
        if name is None or not name.is_file():
            name=recorded.parent/'tokenizer.json'
    return Path(name).resolve()


def reference_input(inputs):
    """An independent reference is an explicit evaluation input, not a model default."""
    name=inputs.get('text_reference')
    if not name:raise ValueError('Build inputs must name their independent text_reference')
    path=Path(name).resolve()
    rows=json.loads(path.read_text())
    if not isinstance(rows,list) or not rows or not isinstance(rows[0],dict):
        raise ValueError('Invalid independent text reference')
    row=rows[0]
    if any(not isinstance(row.get(k),list) or not row[k] or
           any(type(x) is not int or x<0 or x>0xffffffff for x in row[k]) for k in ('input_ids','output_ids')):
        raise ValueError('Invalid independent text reference token arrays')
    return path,row


def text_inputs(catalog, tokenizer):
    """Bind one explicit immutable codec to compatible native catalogue inputs.

    Equal vocabulary sizes do not establish tokenizer compatibility. Compare
    actual JSON bytes, without digests, and retain the selected input receipt.
    A different codec requires its own runtime text model, not default fallback.
    """
    tokenizer = Path(tokenizer).resolve()
    expected = tokenizer.read_bytes()
    if not expected:raise ValueError('Empty native tokenizer input')
    result=[]
    for row in catalog:
        manifest=row['manifest']
        path=tokenizer_input(row)
        if path.read_bytes()!=expected:
            raise ValueError('Native catalogue tokenizer differs from the shared text input')
        result.append(dict(catalog=manifest.get('catalog',{}),path=str(path),bytes=len(expected),
            codec='shared-native-json',comparison='literal bytes equal to boot tokenizer'))
    return result


def attach_all(config, model_disks, *, insert_scene_inputs=False):
    """Attach several model Images to one guest, in device order.

    One guest with N model Images is the many-model host's shape: each Image is its own disk, opened readonly, and
    the guest's engine loads whichever model it needs from the disk that carries it. `attach` already refuses a
    disk whose device index is not exactly its slot, so applying it in device order gives the same guarantee for
    each Image: a hole stays a hole and a repeated path reuses its own slot.
    """
    for model_disk in sorted(model_disks or (), key=lambda d: device_index(d['device'])):
        config = attach(config, model_disk, insert_scene_inputs=insert_scene_inputs)
    return config


def attach(config, model_disk, *, insert_scene_inputs=False):
    """Insert at the compiled device ordinal before submission freezes inputs.

    A hole cannot be filled with a substitute device. Existing disks keep their
    order; an explicitly repeated model disk must already occupy its own slot.
    """
    if not model_disk:
        return dict(config)
    index = device_index(model_disk['device'])
    replaced=model_disk.get('replaced_path')
    if replaced:
        config=dict(config,data_disks=[d for d in config.get('data_disks',[])
                    if Path(d['path']).resolve()!=Path(replaced).resolve()])
    disks = [dict(d) for d in config.get('data_disks', [])]
    path = Path(model_disk['path']).resolve()
    matches = [i for i, disk in enumerate(disks) if Path(disk['path']).resolve() == path]
    if matches:
        if matches != [index]:
            raise ValueError('Native model disk is mounted at a different device')
    else:
        if index > len(disks) or (index < len(disks) and
                (not insert_scene_inputs or disks[index].get('model_image'))):
            raise ValueError('Native model disk device is occupied or has an unmounted preceding disk')
        # The runtime reserves model ordinals explicitly. Scene-owned data
        # inputs keep their relative order after these native model devices.
        disks.insert(index, dict(path=str(path), model_image=True))
    if path.stat().st_size != model_disk['bytes']:
        raise ValueError('Native model disk size changed before submission')
    # native_image.prepare publishes a new model directory exactly once
    # (exist_ok=False). It is a producer-owned immutable input; the guest opens
    # this disk readonly. Borrow it rather than copying multi-GiB weights.
    artifacts = [dict(item) for item in config.get('artifacts', [])
                 if Path(item['path']).resolve() != path]
    artifacts.append(dict(path=str(path), immutable=True))
    return dict(config, data_disks=disks, artifacts=artifacts)
