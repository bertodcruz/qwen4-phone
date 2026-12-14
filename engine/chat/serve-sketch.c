// SKETCH for the engine owner: resident chat mode for nord (`--serve`). Not compiled here; nordchat
// (engine/chat/nordchat.c) already speaks this protocol and switches to it automatically once
// /data/local/tmp/nord/nord contains the string "--serve" and /data/local/tmp/chat/serve exists.
//
// Protocol (one line each, '\n'-terminated, fflush(stdout) after every line):
//   engine -> after load:     R <n_vocab>
//   nordchat -> engine stdin: G <max_new> <n> <id_1> ... <id_n>        (full conversation, chat template applied)
//   engine -> after prefill:  P <n_prompt> <n_reused> <prefill_seconds>
//   engine -> every pass:     T <id> [<id> ...]                         (tokens committed by this pass; count = tok/pass)
//   engine -> at the end:     D <n_gen> <decode_seconds> <passes> <drafted> <accepted>
// Stop at --stop id (emit it in the last T line) or after max_new tokens. Anything else printed (stderr
// is merged) is shown as a status line, so keep stray stdout prints out of the loop.
// Prefix reuse: the page sends the previous context + generated ids verbatim + the new turn, so if
// in[0..len) == ctxt[0..len) only the tail needs a forward; otherwise reset to the empty state.
//
// In main.c: add `int serve = 0;`, `else if (!strcmp(argv[i], "--serve")) serve = 1;`, and before `if (ngen && pfile)`:

    if (serve) {
        static int ctxt[16384], in[16384]; static char line[1 << 18]; int len = 0;   // KV holds ctxt[0..len-1); ctxt[len-1] pending
        int K = 0, mk = 0, ng = ngmin; float pk = pskip, pt = pth;
        if (sweep) sscanf(sweep, "%d:%d:%d:%f:%f", &K, &mk, &ng, &pk, &pt);
        Drafter *dm = ms ? drafter_mtp(&m, ctx, 1, 0, 0) : NULL;
        State *st0 = state_new(&m, ctx); state_copy(&m, st0, st, 0);               // empty state for resets
        printf("R %d\n", V); fflush(stdout);
        while (fgets(line, sizeof line, stdin)) {
            int max, n, off; if (sscanf(line, "G %d %d%n", &max, &n, &off) != 2 || n < 1 || n > 12000) continue;
            char *s = line + off; for (int i = 0; i < n; i++) in[i] = strtol(s, &s, 10);
            int keep = (len && n > len && !memcmp(in, ctxt, len * 4)) ? len - 1 : 0;
            if (!keep) { state_copy(&m, st, st0, 0); /* TODO engine owner: reset MTP drafter to empty */ }
            double tp = now_sec();
            for (int i = keep; i < n; i += batch) {
                int b = n - i < batch ? n - i : batch; forward(&m, st, in + i, b, logits, false);
                if (dm) dm->observe(dm, in + i, st->h_out, i, b);
            }
            if (dm) { drafter_mtp_prefill(dm, in, n); drafter_mtp_set(dm, mk, pt, pk); }   // TODO: incremental-safe?
            memcpy(ctxt, in, n * 4); len = n;
            printf("P %d %d %.2f\n", n, keep, now_sec() - tp); fflush(stdout);
            Drafter *dn = drafter_ngram(maxng, ng);
            int tok = argmax(logits, V), ngot = 1, passes = 0, drafted = 0, accepted = 0;
            ctxt[len++] = tok; printf("T %d\n", tok); fflush(stdout);
            double tg = now_sec();
            while (ngot < max && tok != stop) {
                // ... body of the sweep decode loop unchanged (draft, forward, accept, observe, spec_commit) ...
                // then print the a tokens this pass committed:
                // printf("T"); for (int i = len - a; i < len; i++) printf(" %d", ctxt[i]); printf("\n"); fflush(stdout);
            }
            printf("D %d %.2f %d %d %d\n", ngot, now_sec() - tg, passes, drafted, accepted); fflush(stdout);
        }
        return 0;
    }
