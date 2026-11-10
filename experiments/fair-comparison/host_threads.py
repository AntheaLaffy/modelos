"""host_threads.py OUT: every 2 s, record host threads other than QEMU that used
more than 5% of a CPU on the guest's vCPU host CPUs (0-19) in that interval.
Stops when OUT.stop exists. Used to tell host contention from code changes
when Flash runs on identical binaries differ."""
import glob, os, sys, time
out = sys.argv[1]
hz = os.sysconf('SC_CLK_TCK')
def sample():
    seen = {}
    for stat in glob.glob('/proc/[0-9]*/task/[0-9]*/stat'):
        try:
            text = open(stat).read()
        except OSError:
            continue
        name = text[text.index('(') + 1:text.rindex(')')]
        f = text[text.rindex(')') + 2:].split()
        seen[stat] = (name, int(f[11]) + int(f[12]), int(f[36]))
    return seen
prev, t0 = sample(), time.time()
with open(out, 'a') as log:
    while not os.path.exists(out + '.stop'):
        time.sleep(2)
        cur, t1 = sample(), time.time()
        busy = []
        for k, (name, ticks, cpu) in cur.items():
            if k in prev and cpu < 20 and 'qemu' not in name and not name.startswith('CPU '):
                share = (ticks - prev[k][1]) / hz / (t1 - t0)
                if share > 0.05:
                    busy.append('%s@%d:%.0f%%' % (name, cpu, 100 * share))
        log.write('%s %d %s\n' % (time.strftime('%H:%M:%S'), len(busy), ' '.join(sorted(busy)[:12])))
        log.flush()
        prev, t0 = cur, t1
