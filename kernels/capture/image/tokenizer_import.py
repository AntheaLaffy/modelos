"""Read an Image's tokenizer part or import its immutable GGUF metadata.

Only metadata is read, through the existing admitted source extent reader.
HF tokenizers implements BPE/byte decoding; the qwen35 split expression is
the production llama.cpp3cf03257 src/llama-vocab.cpp QWEN35 expression.
"""
import argparse
import json
from pathlib import Path
import struct
import subprocess


def tokenizer_part(disk):
    """The graph Image's `Part::Tokenizer` bytes, from the parts container."""
    with Path(disk).open('rb') as stream:
        header = stream.read(512)
        if header[:8] != b'MOSFLC01':
            raise ValueError('not a Flash parts container: ' + str(disk))
        at, bytes_ = struct.unpack_from('<QQ', header, 48)
        stream.seek(at)
        initializer = stream.read(bytes_)
    locator = struct.unpack_from('<8sQQII', initializer, len(initializer) - 32)
    magic, root, extent, version, reserved = locator
    if magic != b'MOSFLEND' or version != 1 or reserved:
        raise ValueError('invalid graph Image directory')
    directory = initializer[root:root + extent]
    # Root: 8s II Q Q Q I I Q then the part offsets, of which `text` (the
    # tokenizer) is the eighteenth field. Reading the field is the point: a
    # constant offset would only hold for one Image.
    fields = struct.unpack_from('<8sIIQQQIIQ' + 'I' * 14, directory, 0)
    names = ['magic', 'version', 'header_bytes', 'payload_bytes', 'key',
             'context', 'vocab', 'name', 'program_bytes', 'bank_count',
             'map_count', 'banks', 'maps', 'data', 'controls', 'graphs',
             'state', 'text', 'prompt', 'catalog', 'live', 'experts']
    at = fields[names.index('text')]
    offset, span = struct.unpack_from('<QQ', directory, at)
    if not span:
        raise ValueError('graph Image carries no tokenizer part')
    return initializer[offset:offset + span]


class MetadataReader:
    def __init__(self, source, fid):
        self.source, self.fid = source, fid
        self.at, self.base, self.cache = 0, -1, b''

    def read(self, size):
        if not 0 <= size <= self.source.files[self.fid]['bytes'] - self.at:
            raise ValueError('GGUF metadata outside source extent')
        result = bytearray()
        while size:
            if not self.base <= self.at < self.base + len(self.cache):
                self.base = self.at
                self.cache = self.source.file_read(self.fid, self.at,
                    min(65536, self.source.files[self.fid]['bytes'] - self.at))
            count = min(size, self.base + len(self.cache) - self.at)
            result.extend(self.cache[self.at-self.base:self.at-self.base+count])
            self.at += count
            size -= count
        return bytes(result)

    def number(self, fmt):
        return struct.unpack('<' + fmt, self.read(struct.calcsize('<' + fmt)))[0]

    def string(self, keep=True):
        value = self.read(self.number('Q'))
        return value.decode('utf-8') if keep else None

    def value(self, kind, keep=True):
        formats = {0:'B', 1:'b', 2:'H', 3:'h', 4:'I', 5:'i', 6:'f', 7:'?', 10:'Q', 11:'q', 12:'d'}
        if kind in formats:
            value = self.number(formats[kind])
            return value if keep else None
        if kind == 8:
            return self.string(keep)
        if kind != 9:
            raise ValueError('Unknown GGUF metadata type')
        element, count = self.number('I'), self.number('Q')
        if not keep and element in formats:
            self.read(count * struct.calcsize('<' + formats[element]))
            return None
        values = []
        for _ in range(count):
            value = self.value(element, keep)
            if keep:
                values.append(value)
        return values if keep else None


def metadata(run, pack):
    from kernels.capture.image.extents import ExtentReader
    with ExtentReader(run, pack) as source:
        candidates = [int(k) for k, f in source.plan['files'].items()
                      if f['path'].endswith('00001-of-00002.gguf')]
        if len(candidates) != 1:
            raise ValueError('Tokenizer needs one admitted first GGUF shard')
        fid = candidates[0]
        reader = MetadataReader(source, fid)
        if reader.read(4) != b'GGUF' or reader.number('I') != 3:
            raise ValueError('Unsupported GGUF version')
        tensors, count = reader.number('Q'), reader.number('Q')
        selected = {}
        for _ in range(count):
            key, kind = reader.string(), reader.number('I')
            keep = key.startswith('tokenizer.') or key in ('general.architecture', 'general.name')
            value = reader.value(kind, keep)
            if keep:
                selected[key] = value
        return selected, dict(source_pack=str(Path(pack).resolve()),
            source_run=str(Path(run).resolve()), logical_file=source.plan['files'][str(fid)]['path'],
            metadata_bytes=reader.at, tensor_count=tensors)


def tokenizer(metadata):
    from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, pre_tokenizers
    m = metadata
    if (not m['general.name'] or
            m['tokenizer.ggml.model'] != 'gpt2' or m['tokenizer.ggml.pre'] != 'qwen35' or
            m['tokenizer.ggml.add_bos_token']):
        raise ValueError('Require a GPT2-preprocessor Qwen tokenizer without BOS')
    words, kinds, merges = (m['tokenizer.ggml.' + k] for k in ('tokens', 'token_type', 'merges'))
    if len(words) != len(kinds) or len(set(words)) != len(words):
        raise ValueError('Ambiguous source vocabulary')
    pairs = [entry.split(' ') for entry in merges]
    if any(len(pair) != 2 for pair in pairs):
        raise ValueError('Invalid source BPE merge')
    result = Tokenizer(models.BPE(vocab={word:i for i,word in enumerate(words)},
                                  merges=[tuple(pair) for pair in pairs]))
    # Same qwen35 expression as the pinned production implementation; no
    # normalization or prefix-space insertion is added by the adapter.
    pattern = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    result.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(pattern), behavior='isolated'),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
    result.decoder = decoders.ByteLevel()
    for kind in (3, 4):
        added = [AddedToken(word, normalized=False, special=kind == 3)
                 for word, value in zip(words, kinds) if value == kind]
        if kind == 3:
            result.add_special_tokens(added)
        else:
            result.add_tokens(added)
    if any(result.token_to_id(word) != i for i,word in enumerate(words)):
        raise ValueError('HF import changed source token IDs')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--pack', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    source, provenance = metadata(args.run, args.pack)
    value = tokenizer(source)
    args.out.mkdir(parents=True, exist_ok=True)
    value.save(str(args.out / 'tokenizer.next'))
    (args.out / 'tokenizer.next').replace(args.out / 'tokenizer.json')
    (args.out / 'source.json').write_text(json.dumps(source, ensure_ascii=False) + '\n')
    report = dict(format='modelos-tokenizer-v1', model=source['general.name'],
        producer_commit=subprocess.check_output(['git', '-C', str(Path(__file__).resolve().parents[3]), 'rev-parse', 'HEAD'], text=True).strip(),
        tokenizer='tokenizer.json', metadata='source.json', vocab=len(source['tokenizer.ggml.tokens']),
        merges=len(source['tokenizer.ggml.merges']), bos=source['tokenizer.ggml.bos_token_id'],
        eos=source['tokenizer.ggml.eos_token_id'], **provenance,
        boundary='Actual GGUF vocabulary/merges and qwen35 split into HF tokenizers input; no weights, runtime registration, HTTP or full model exactness claim')
    (args.out / 'image.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
