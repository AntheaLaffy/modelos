"""Explicit native model disks, separate from the system boot Image."""
from pathlib import Path


def device_index(device):
    if not isinstance(device, str) or len(device) != 3 or device[:2] != 'vd' or not 'a' <= device[2] <= 'h':
        raise ValueError('Native model disk device must be vda through vdh')
    return ord(device[2]) - ord('a')


def describe(model, manifest):
    device = model.get('disk_device')
    if device is None:
        return None  # Existing embedded inputs remain readable.
    device_index(device)
    path = (Path(model['directory']) / manifest['payload']['file']).resolve()
    size = manifest['payload']['bytes']
    if type(size) is not int or size <= 0 or size % 512 or path.stat().st_size != size:
        raise ValueError('Missing or truncated native model disk')
    return dict(path=str(path), device=device, bytes=size)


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
