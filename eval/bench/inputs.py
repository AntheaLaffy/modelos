"""Provision the selected suite's declared inputs before any job starts."""
import json
import os
from pathlib import Path
import shutil
from html.parser import HTMLParser
from urllib.parse import quote, unquote
from urllib.request import urlopen


class Listing(HTMLParser):
    def __init__(self, text):
        super().__init__()
        self.members = []
        self.title = False
        self.directory = False
        self.feed(text)

    def handle_starttag(self, tag, attrs):
        if tag == 'title':
            self.title = True
        href = dict(attrs).get('href', '')
        if tag == 'a' and href and '/' not in href.rstrip('/') and href not in ('../', './'):
            self.members.append(unquote(href))

    def handle_endtag(self, tag):
        if tag == 'title':
            self.title = False

    def handle_data(self, data):
        if self.title and data.startswith('Directory listing for '):
            self.directory = True


def provision(root, configs, out, fetch=False):
    roots = {'/local-nvme/'+name: name for name in
             ('assets', 'models', 'model-disks', 'images')}
    roots.update({'/workspaces/modelos/'+name: remote for name, remote in
                  (('assets', 'modelos-assets'), ('references', 'references'),
                   ('toolchain', 'toolchain'), ('baselines', 'baselines'))})
    roots.update({'/workspaces/venvs': 'venvs', '/workspaces/models': 'models',
                  '/local-nvme/timing/inputs/baselines/xsched': 'assets/xsched-corpora',
                  '/workspaces/core/mtp-build': 'mtp-build',
                  '/workspaces/core/vllm-8b-capture-tool-r7': 'modelos-assets/timeline-observer'})
    inventory, errors, parsed, attempted, links = {}, {}, set(), set(), {}
    endpoint = os.environ.get('MODELOS_INPUT_XFER', 'http://10.42.10.49:18485').rstrip('/')

    def transfer(path, url):
        # Keep the sole canonical destination; publish only a complete download.
        if target := links.get(unquote(url.removeprefix(endpoint+'/')).rstrip('/')):
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.is_symlink() and not path.exists():
                path.symlink_to(target)
            return
        with urlopen(url, timeout=30) as response:
            body = response.read() if response.headers.get_content_type() == 'text/html' else None
            listing = Listing(body.decode(errors='replace')) if body is not None else None
            if listing is not None and listing.directory:
                path.mkdir(parents=True, exist_ok=True)
                pending = path.with_name(path.name+'.download')
                pending.touch()
                for member in listing.members:
                    transfer(path/member.rstrip('/'), response.url+quote(member))
                pending.unlink()
            elif not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                temporary = path.with_name(path.name+'.download')
                try:
                    with temporary.open('wb') as target:
                        if body is None:
                            shutil.copyfileobj(response, target)
                        else:
                            target.write(body)
                    expected = response.headers.get('Content-Length')
                    if expected and temporary.stat().st_size != int(expected):
                        raise OSError('incomplete transfer: '+str(path))
                    temporary.replace(path)
                finally:
                    temporary.unlink(missing_ok=True)
                with path.open('rb') as source:
                    header = source.read(4)
                if header == b'\x7fELF' or header.startswith(b'#!') or path.parent.name == 'bin':
                    path.chmod(path.stat().st_mode | 0o111)

    def require(value, owner, manifest=False):
        if any(token in value for token in ("{job}", "{backend}", "{model_disk}")):
            return  # Expanded by the guest backend, not a host input path.
        path = (root/'eval'/value if value.startswith('bench/') else root/value.replace('{repository}', str(root))).resolve()
        key = str(path)
        row = inventory.setdefault(key, dict(path=key, scenes=[], present=False))
        if owner not in row['scenes']:
            row['scenes'].append(owner)
        try:
            if fetch and (not path.exists() or path.with_name(path.name+'.download').exists()) and key not in attempted:
                attempted.add(key)
                for local, remote in ((Path(p).resolve(), r) for p, r in roots.items()):
                    if path.is_relative_to(local):
                        row['transfer_url'] = endpoint+'/'+remote+'/'+quote(str(path.relative_to(local)))
                        transfer(path, row['transfer_url'])
                        break
            row['present'] = path.exists()
            if not row['present']:
                raise FileNotFoundError(key)
            if manifest and (key, owner) not in parsed:
                parsed.add((key, owner))
                visit(json.loads(path.read_text()), owner)
        except (OSError, ValueError, KeyError) as error:
            errors[key] = str(error)

    def visit(value, owner, field=''):
        if isinstance(value, dict):
            for key, child in value.items():
                if key == 'directory':
                    name = dict(native_boot='bootstrap.json', program='program.json',
                                native_models='image.json', native_model='image.json').get(field)
                    if name:
                        descriptor = Path(child)/name
                        require(str(descriptor), owner)
                        if descriptor.is_file():
                            metadata = json.loads(descriptor.read_text())
                            for member in metadata.get('files', []) + ([metadata['payload']] if 'payload' in metadata else []):
                                require(str(descriptor.parent/member['file']), owner)
                            if fetch and name == 'image.json' and str(descriptor) not in parsed:
                                # Refresh the selected Image in place before dry admission and
                                # the record reader consume its current directory/transport ABI.
                                from kernels.capture.image.native_descriptor import read_published
                                from tools.arch.publish import publish
                                try:
                                    with (descriptor.parent/metadata['payload']['file']).open('rb') as source:
                                        read_published(metadata, source)
                                except ValueError:
                                    publish(child, child, {})
                                except FileNotFoundError:
                                    pass  # require() already recorded the missing payload.
                                parsed.add(str(descriptor))
                    else:
                        require(child, owner)
                elif key not in ('oracle_provenance', 'loadgen_provenance', 'env'):
                    visit(child, owner, key)
        elif isinstance(value, list):
            for child in value:
                visit(child, owner, field)
        elif isinstance(value, str):
            if field in ('inputs', 'model_inputs'):
                require(value, owner, manifest=True)
            elif field in ('disk', 'corpus', 'long_corpus', 'reference_corpus', 'activation_corpus',
                           'session_sample_manifest', 'path', 'directory', 'tokenizer',
                           'tokenizer_file', 'weights_disk', 'parts_disk', 'parts_manifest',
                           'text_reference', 'catalog', 'server_script', 'python',
                           'client_environment', 'library', 'replay', 'replays', 'files'):
                require(value, owner)
            elif value.startswith('bench/'):
                require(value, owner)

    for owner, config in configs:
        config = config['lifecycle'] if set(config) == {'lifecycle'} else config
        stock_guest = config.get('engine') not in (None, 'modelos') and not config.get('payload')
        if config.get('source_control') or stock_guest:
            from tools.paths import paths
            inputs = (paths['stock_init'], paths['stock_root'], paths['stock_kernel'])
            if config.get('source_control'):
                from eval.source_control import TOKENIZERS
                inputs += (TOKENIZERS,)
            if fetch and not links and any(not path.exists() or path.with_name(path.name+'.download').exists() for path in inputs):
                with urlopen(endpoint+'/coordinator/source-control-links.json', timeout=30) as response:
                    links.update(json.load(response))
            for path in inputs:
                require(str(path), owner)
        visit(config, owner)
    result = dict(inputs=list(inventory.values()), missing=[dict(path=p, error=e) for p, e in errors.items()])
    (out/'inputs.json').write_text(json.dumps(result, indent=1)+'\n')
    return result['missing']
