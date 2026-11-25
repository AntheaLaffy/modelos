"""Reject ModelOS measurements against a carrier for another checkpoint."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def planned_receipt(inputs):
    """The native catalogue a scene's own input set builds, read from that set's Images.

    `bench run` builds a scene's `inputs` before it checks the selection, so a dry run
    checks against that set, not against whichever set the build directory last
    carried. The rows come from the build's own catalogue admission (device order,
    self-describing disks, unique identities); nothing is built or attached.
    """
    from kernels.capture.image.model_disk import catalog_inputs
    spec = json.loads(Path(inputs).read_text())
    def absolute(name):
        return str(ROOT / name) if name and not Path(name).is_absolute() else name
    models = spec.get('native_models') or [spec['native_model']]
    spec = dict(spec, native_models=[dict(row, catalog=absolute(row['catalog'])) if row.get('catalog') else row
                                     for row in models])
    rows = catalog_inputs(spec, default_catalog=absolute(spec.get('catalog')))
    catalog = [dict(device=row['disk']['device'], directory=str(Path(row['model']['directory'])),
                    catalog=row['manifest'].get('catalog', {})) for row in rows]
    return dict(pass_=True, image_inputs=str(Path(inputs).resolve()), catalog=catalog[0]['catalog'],
                native_model=dict(directory=catalog[0]['directory']), native_catalog=catalog)


def native_receipt(receipt):
    """Read identities from the retained native disks/text catalogue.

    Current builds attach self-describing disks and no longer publish the
    former top-level catalog/native_model fields. Do not read mutable build
    input paths to guess what an already built carrier selected.
    """
    if receipt.get('catalog') is not None:
        return receipt
    declared = {(r['catalog']['key'], r['catalog']['name']): r['catalog']
                for r in receipt.get('native_text_catalog', [])}
    rows = []
    for disk in receipt.get('model_disks', []):
        path = Path(disk['path']).resolve()
        manifest = path.parent / 'image.json'
        if not manifest.is_file():
            continue
        model = json.loads(manifest.read_text())
        if model.get('format') != 'modelos-native-image-v1':
            continue
        catalog = model.get('catalog', {})
        recorded = declared.get((catalog.get('key'), catalog.get('name')))
        if recorded is None or any(catalog.get(k) != v for k, v in recorded.items()):
            raise ValueError('Carrier native disk differs from its retained text catalogue')
        payload = model['payload']
        if (path.parent / payload['file']).resolve() != path or payload['bytes'] != disk['bytes']:
            raise ValueError('Carrier native disk extent changed since its build')
        rows.append(dict(device=disk['device'], directory=str(path.parent), catalog=recorded))
    if not rows:
        return receipt
    return dict(receipt, catalog=rows[0]['catalog'], native_model=dict(directory=rows[0]['directory']), native_catalog=rows)


def validate_closed_references(scene):
    """Closed ModelOS cases consume their own references, not the open pool."""
    if scene.get('engine') not in ('modelos', 'modelos-control'):
        return
    if any(scene.get(key) for key in ('scene', 'cold_start', 'cold_sample', 'lifecycle', 'replay', 'replays')):
        return  # These clients obtain references at their own boundary.
    shapes = scene.get('closed_shapes', [])
    if not shapes:
        return
    pools = {}
    for name in ('corpus', 'long_corpus'):
        path = scene.get(name)
        if not path:
            continue
        with Path(path).open() as stream:
            for line in stream:
                case = json.loads(line)
                pools.setdefault(case['shape'], []).append(case)
    engine = scene.get('reference_engine') or 'modelos'
    for shape, batch in shapes:
        # Match the production client's selected prefix and batch filter.
        group = [c for c in pools.get(shape, [])
                 if c.get('batch', batch) == batch][:batch]
        if len(group) != batch:
            raise ValueError(f'Missing closed-loop cases: {shape} B{batch}')
        for case in group:
            reference = case.get('references', {}).get(engine)
            if not isinstance(reference, dict) or not isinstance(reference.get('output_ids'), list) or not isinstance(reference.get('output_text'), str):
                raise ValueError(f'Missing closed-loop {engine} reference: {shape} B{batch}; corpus/long_corpus must contain original-worker outputs. reference_corpus alone supplies only the open-loop pool')


def validate_expected_model(scene, build_dir, planned=False):
    """Check the Images a scene expects against the carrier it runs on.

    `planned` is the dry run: a scene that names its own `inputs` is checked against
    the catalogue that input set builds when the build directory carries another set.
    """
    expected=scene.get('expected_model')
    if expected is None:return
    if scene.get('engine') not in ('modelos','modelos-control') or not isinstance(expected,dict):
        raise ValueError('expected_model requires a ModelOS scene and explicit identity')
    if not expected.get('catalog') or not expected.get('configuration'):
        raise ValueError('Expected model needs catalog identity and checkpoint dimensions')
    receipt=json.loads((Path(build_dir)/'build-done.json').read_text())
    inputs=scene.get('inputs')
    if planned and inputs:
        inputs=Path(inputs) if Path(inputs).is_absolute() else ROOT/inputs
        if receipt.get('image_inputs')!=str(inputs.resolve()):
            receipt=planned_receipt(inputs)
    receipt=native_receipt(receipt)
    if receipt.get('pass_') is not True:raise ValueError('Canonical Image build did not pass')
    for key,value in expected['catalog'].items():
        if receipt.get('catalog',{}).get(key)!=value:
            raise ValueError(f'ModelOS scene expects {expected["catalog"]}, carrier has {receipt.get("catalog")}; rebuild the canonical Image with matching checkpoint inputs before measurement')
    directory=receipt.get('native_model',{}).get('directory')
    if not directory:raise ValueError('Carrier has no native checkpoint identity')
    model=json.loads((Path(directory)/'image.json').read_text())
    for key,value in expected['configuration'].items():
        if model.get('configuration',{}).get(key)!=value:
            raise ValueError('Carrier checkpoint dimension differs: '+key)
    from kernels.capture.image.native_admission import reject_retired_programs
    # A scene that selects a model from a SECOND native source (source_copies) is not served by the carrier's
    # default checkpoint, so checking only `catalog`/`native_model` would validate the wrong Image. Each entry
    # of `expected_models` names the device the scene selects and the identity that device's disk must carry;
    # the receipt lists every disk's catalogue identity in `native_catalog`.
    selections = scene.get('expected_models')
    if selections:
        disks = {d.get('device'): d for d in (receipt.get('native_catalog') or []) if isinstance(d, dict)}
        if not disks:
            raise ValueError('Scene selects native sources but the carrier receipt lists no native_catalog')
        for selection in selections:
            if not isinstance(selection, dict) or not selection.get('device') or not isinstance(selection.get('catalog'), dict):
                raise ValueError('expected_models needs a device and a catalog identity per entry')
            disk = disks.get(selection['device'])
            if disk is None:
                raise ValueError('Scene selects %s, which the carrier does not carry; it has %s'
                                 % (selection['device'], sorted(disks)))
            for key, value in selection['catalog'].items():
                actual = (disk.get('catalog') or {}).get(key)
                if actual != value:
                    raise ValueError('Scene selects %s expecting catalog[%s]=%r, the disk carries %r'
                                     % (selection['device'], key, value, actual))
            for key, value in (selection.get('configuration') or {}).items():
                directory = disk.get('directory')
                if not directory:
                    raise ValueError('%s has no directory to read its checkpoint dimensions' % selection['device'])
                selected = json.loads((Path(directory) / 'image.json').read_text())
                if selected.get('configuration', {}).get(key) != value:
                    raise ValueError('Selected checkpoint on %s differs in %s' % (selection['device'], key))
                reject_retired_programs(selected)
    reject_retired_programs(model)
