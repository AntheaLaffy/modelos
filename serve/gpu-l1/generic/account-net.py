#!/usr/bin/env python3
"""One optional NET_RX/NET_TX elapsed counter at existing softirq boundaries."""
from pathlib import Path
import os,shutil,sys
path=Path(sys.argv[1])/'kernel/softirq.c';source=path.read_text()
if 'modelos_serve_net_start'not in source:
    anchor='\t\ttrace_softirq_entry(vec_nr);'
    assert anchor in source and '\t\th->action();'in source
    source=source.replace(anchor,anchor+'''
		u64 modelos_net_start=0;
		if ((vec_nr==NET_RX_SOFTIRQ || vec_nr==NET_TX_SOFTIRQ) && modelos_serve_net_start)
			modelos_net_start=modelos_serve_net_start();''')
    source=source.replace('\t\th->action();','\t\th->action();\n\t\tif (modelos_net_start) modelos_serve_net_end(modelos_net_start);')
    anchor='static void handle_softirqs(bool ksirqd)'
    assert anchor in source
    source=source.replace(anchor,'extern u64 modelos_serve_net_start(void) __weak;\nextern void modelos_serve_net_end(u64 start) __weak;\n'+anchor)
    temporary=path.with_name(path.name+'.modelos-account');temporary.write_text(source)
    shutil.copymode(path,temporary);os.replace(temporary,path)
