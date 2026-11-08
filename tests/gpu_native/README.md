# Native GPU fixture tools

`fixtures.py` prepares the existing CUDA input/oracle data and emits the native acceptance header. The canonical build and `./modelos test gpu` call this module; it owns no guest launcher or queue. GPU programs remain in `serve/gpu-native`, and this move changes no ABI, fixture data, launch or acceptance behavior. Job snapshots retain this module at the same test path.
