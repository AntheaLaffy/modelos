#!/usr/bin/env python3
import json,os,socket,struct
from pathlib import Path
p=Path(os.environ['HW_RUN'])
server=socket.socket();server.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1);server.bind(('0.0.0.0',7374));server.listen()
(p/'ready.json').write_text(json.dumps(dict(ready=True)))
with server.accept()[0]as c:
 c.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
 while True:
  b=c.recv(1<<20)
  if not b:break
  c.sendall(b)
server.close()
