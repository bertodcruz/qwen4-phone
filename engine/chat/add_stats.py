P = '/home/admin1/nord-llm/engine/chat/nordchat.c'
s = open(P).read()
fn = r'''
// ---------------------------------------------------------------- /stats: temps, clock, free memory for the screen
static long rd_long(const char *p) { FILE *f = fopen(p, "r"); long v = -1; if (f) { if (fscanf(f, "%ld", &v) != 1) v = -1; fclose(f); } return v; }
static void stats(int fd) {
    long cpu = rd_long("/sys/class/thermal/thermal_zone25/temp"), skin = rd_long("/sys/class/thermal/thermal_zone93/temp");
    long f7 = rd_long("/sys/devices/system/cpu/cpu7/cpufreq/scaling_cur_freq"), avail = -1;
    FILE *m = fopen("/proc/meminfo", "r"); char ln[256];
    if (m) { while (fgets(ln, sizeof ln, m)) if (sscanf(ln, "MemAvailable: %ld", &avail) == 1) break; fclose(m); }
    char b[256]; snprintf(b, sizeof b, "{\"cpu_c\":%.1f,\"skin_c\":%.1f,\"mhz\":%ld,\"avail_mb\":%ld}", cpu / 1000.0, skin / 1000.0, f7 / 1000, avail / 1024);
    respond(fd, 200, "application/json", b);
}
'''
anchor = '// ---------------------------------------------------------------- server'
assert s.count(anchor) == 1 and 'static void stats(int fd)' not in s
s = s.replace(anchor, fn + anchor)
old = '    else if (!strcmp(meth, "GET") && !strcmp(path, "/watch")) watch(c);'
assert s.count(old) == 1
s = s.replace(old, old + '\n    else if (!strcmp(meth, "GET") && !strcmp(path, "/stats")) stats(c);')
open(P, 'w').write(s)
print('ok')
