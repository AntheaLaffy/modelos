"""Read logical source files through their actual disk extent catalog."""
import bisect
import json
import os
from pathlib import Path


class ExtentReader:
    def __init__(self, run, disk):
        self.plan = json.loads((Path(run) / 'capture/native-plan.json').read_text())
        catalog = json.loads(Path(self.plan['file_extents']).read_text())
        self.disk_path = Path(disk).resolve(strict=True)
        self.disk = self.disk_path.open('rb', buffering=0)
        try:
            capacity = os.fstat(self.disk.fileno()).st_size
            for file in catalog['files'].values():
                for extent in file['extents']:
                    if extent['sector'] != (1 << 64) - 1 and (
                        extent['sector'] < 0 or extent['bytes'] <= 0
                        or extent['sector'] * 512 + extent['bytes'] > capacity
                    ):
                        raise ValueError('Source extent exceeds the actual pack capacity')
            self.files = {int(k): catalog['files']['/' + v['path'].removeprefix('/model/')]
                          for k, v in self.plan['files'].items()}
            self.starts = {k: [e['offset'] for e in f['extents']] for k, f in self.files.items()}
        except BaseException:
            self.disk.close()
            raise

    def file_read(self, fid, offset, size):
        file = self.files[fid]
        if offset < 0 or size < 0 or offset > file['bytes'] or size > file['bytes'] - offset:
            raise ValueError('Read exceeds the logical source file')
        output = bytearray()
        at = bisect.bisect_right(self.starts[fid], offset) - 1
        while size:
            extent = file['extents'][at]
            count = min(size, extent['offset'] + extent['bytes'] - offset)
            if at < 0 or count <= 0:
                raise ValueError('Source extent does not cover the requested range')
            if extent['sector'] == (1 << 64) - 1:
                data = bytes(count)
            else:
                data = os.pread(self.disk.fileno(), count,
                                extent['sector'] * 512 + offset - extent['offset'])
            if len(data) != count:
                raise OSError('Short read from ' + str(self.disk_path))
            output.extend(data)
            offset += count
            size -= count
            at += 1
        return bytes(output)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.disk.close()
