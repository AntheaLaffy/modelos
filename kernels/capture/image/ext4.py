"""Read files from an ext4 model disk by path, without mounting it.

Only what model inputs need: extent-mapped files and directories, linear or
hashed (a hashed directory's leaf blocks still hold linear entries).
"""
import struct


class Ext4:
    def __init__(self, path):
        self.f = open(path, 'rb')
        sb = self.read(1024, 1024)
        if struct.unpack_from('<H', sb, 0x38)[0] != 0xef53:
            raise ValueError('Not an ext4 image')
        self.block = 1024 << struct.unpack_from('<I', sb, 0x18)[0]
        self.per_group = struct.unpack_from('<I', sb, 0x28)[0]
        self.inode_size = struct.unpack_from('<H', sb, 0x58)[0]
        incompat = struct.unpack_from('<I', sb, 0x60)[0]
        self.desc_size = struct.unpack_from('<H', sb, 0xfe)[0] if incompat & 0x80 else 32
        self.descriptors = (struct.unpack_from('<I', sb, 0x14)[0] + 1) * self.block

    def read(self, at, n):
        self.f.seek(at)
        data = self.f.read(n)
        if len(data) != n:
            raise ValueError('Short ext4 read')
        return data

    def inode(self, number):
        group, index = divmod(number - 1, self.per_group)
        d = self.read(self.descriptors + group * self.desc_size, self.desc_size)
        table = struct.unpack_from('<I', d, 8)[0] | ((struct.unpack_from('<I', d, 0x28)[0] << 32) if self.desc_size >= 64 else 0)
        return self.read(table * self.block + index * self.inode_size, self.inode_size)

    def extents(self, node):
        magic, entries, _, depth = struct.unpack_from('<HHHH', node, 0)
        if magic != 0xf30a:
            raise ValueError('Inode without an extent tree')
        for i in range(entries):
            e = node[12 + 12 * i:24 + 12 * i]
            if depth == 0:
                logical, length, hi, lo = struct.unpack('<IHHI', e)
                # ee_len up to 32768 is an initialized extent; above it, an
                # uninitialized one of ee_len - 32768 blocks.
                yield logical, (hi << 32) | lo, length if length <= 32768 else length - 32768
            else:
                _, lo, hi = struct.unpack_from('<IIH', e)
                yield from self.extents(self.read(((hi << 32) | lo) * self.block, self.block))

    def contents(self, number):
        node = self.inode(number)
        size = struct.unpack_from('<I', node, 4)[0] | (struct.unpack_from('<I', node, 0x6c)[0] << 32)
        if not struct.unpack_from('<I', node, 0x20)[0] & 0x80000:
            raise ValueError('Inode does not use extents')
        out = bytearray(size)
        for logical, start, length in self.extents(node[0x28:0x28 + 60]):
            at = logical * self.block
            if at >= size:
                continue
            n = min(length * self.block, size - at)
            out[at:at + n] = self.read(start * self.block, n)
        return bytes(out)

    def lookup(self, path):
        number = 2
        for part in path.strip('/').split('/'):
            data, at, found = self.contents(number), 0, None
            while at < len(data):
                inode, length, name_len = struct.unpack_from('<IHB', data, at)
                if length < 8:
                    break
                if inode and data[at + 8:at + 8 + name_len].decode(errors='replace') == part:
                    found = inode
                    break
                at += length
            if found is None:
                raise ValueError(f'{path}: {part} not found')
            number = found
        return self.contents(number)

    def file_range(self, path, offset, n):
        """n bytes at offset of the file at path, without reading the rest."""
        number = 2
        parts = path.strip('/').split('/')
        for part in parts[:-1]:
            number = self._child(number, part)
        number = self._child(number, parts[-1])
        node = self.inode(number)
        out = bytearray(n)
        for logical, start, length in self.extents(node[0x28:0x28 + 60]):
            lo, hi = logical * self.block, (logical + length) * self.block
            a, b = max(lo, offset), min(hi, offset + n)
            if a < b:
                out[a - offset:b - offset] = self.read(start * self.block + a - lo, b - a)
        return bytes(out)

    def layout(self, path):
        """The file's size and its (offset, sector, bytes) extents on the disk."""
        number = 2
        for part in path.strip('/').split('/'):
            number = self._child(number, part)
        node = self.inode(number)
        size = struct.unpack_from('<I', node, 4)[0] | (struct.unpack_from('<I', node, 0x6c)[0] << 32)
        extents = [(logical * self.block, start * self.block // 512, min(length * self.block, size - logical * self.block))
                   for logical, start, length in sorted(self.extents(node[0x28:0x28 + 60])) if logical * self.block < size]
        return size, extents

    def _child(self, number, part):
        data, at = self.contents(number), 0
        while at < len(data):
            inode, length, name_len = struct.unpack_from('<IHB', data, at)
            if length < 8:
                break
            if inode and data[at + 8:at + 8 + name_len].decode(errors='replace') == part:
                return inode
            at += length
        raise ValueError(f'{part} not found')
