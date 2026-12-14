import shutil
P = '/home/admin1/nord-llm/engine/chat/nordchat.c'
shutil.copy(P, P + '.prewatch')
s = open(P).read()
anchor = 'static int event(int fd, const char *line) {'
i = s.index(anchor); j = s.index('\n', i) + 1
watch = r'''// ---------------------------------------------------------------- /watch: live mirror of every generation (for the on-phone screen)
#define MAXW 8
static int wfd[MAXW] = { -1, -1, -1, -1, -1, -1, -1, -1 };
static pthread_mutex_t w_mu = PTHREAD_MUTEX_INITIALIZER;
static void wcast(const char *line) {
    pthread_mutex_lock(&w_mu);
    for (int i = 0; i < MAXW; i++) if (wfd[i] >= 0 && event(wfd[i], line)) { shutdown(wfd[i], SHUT_RDWR); wfd[i] = -1; }
    pthread_mutex_unlock(&w_mu);
}
static void wcast_ids(char tag, const int *t, int k) {
    char *b = malloc(k * 8 + 8); int o = sprintf(b, "%c", tag); for (int i = 0; i < k; i++) o += sprintf(b + o, " %d", t[i]); wcast(b); free(b);
}
static void watch(int fd) {
    struct timeval tv = { 2, 0 }; setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
    wstr(fd, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n");
    int slot = -1;
    pthread_mutex_lock(&w_mu); for (int i = 0; i < MAXW; i++) if (wfd[i] < 0) { wfd[i] = fd; slot = i; break; } pthread_mutex_unlock(&w_mu);
    if (slot < 0) return;
    for (;;) {
        struct timespec ts = { 15, 0 }; nanosleep(&ts, NULL);
        pthread_mutex_lock(&w_mu);
        int alive = wfd[slot] == fd && wstr(fd, ": ping\n\n") == 0;
        if (!alive && wfd[slot] == fd) wfd[slot] = -1;
        pthread_mutex_unlock(&w_mu);
        if (!alive) return;
    }
}
'''
s = s[:j] + watch + s[j:]

def rep(old, new):
    global s
    assert s.count(old) == 1, old
    s = s.replace(old, new)

rep('        free(req);\n        static int t[4096];\n',
    "        free(req); wcast_ids('Q', ids, n);\n        static int t[4096];\n")
old = "if (r->on_prefill && !gone && r->on_prefill(r->u, np, r->n_reused, r->prefill_s)) gone = 1; }"
rep(old, old[:-1] + '{ char wb[96]; snprintf(wb, sizeof wb, "P %d %d %.2f", np, r->n_reused, r->prefill_s); wcast(wb); } }')
old = "int k = parse_ids(line + 2, t, 4096); r->ngen += k; r->passes++;"
rep(old, old + " wcast_ids('T', t, k);")
old = 'sscanf(line + 2, "%d %lf %d %d %d", &ng, &r->decode_s, &r->passes, &r->drafted, &r->accepted); break; }'
rep(old, 'sscanf(line + 2, "%d %lf %d %d %d", &ng, &r->decode_s, &r->passes, &r->drafted, &r->accepted); { char wb[128]; snprintf(wb, sizeof wb, "D %d %.2f %d", r->ngen, r->decode_s, r->passes); wcast(wb); } break; }')
old = '    else if (!strcmp(meth, "GET") && !strcmp(path, "/tok.js"))'
rep(old, '    else if (!strcmp(meth, "GET") && !strcmp(path, "/watch")) watch(c);\n'
         '    else if (!strcmp(meth, "GET") && !strcmp(path, "/screen")) send_file(c, "screen.html", "text/html; charset=utf-8", 0);\n' + old)
open(P, 'w').write(s)
print('ok')
