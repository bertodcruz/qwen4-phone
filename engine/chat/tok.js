// Qwen4 byte-level BPE (tokenizer.ggml.pre = qwen4: qwen35 regex + ignore_merges). Text <-> token ids.
// Works in the browser (window.Tok) and in node (module.exports) for testing.
(function () {
  const bs = []; for (let i = 33; i <= 126; i++) bs.push(i); for (let i = 161; i <= 172; i++) bs.push(i); for (let i = 174; i <= 255; i++) bs.push(i);
  const cs = bs.slice(); let n = 0; for (let b = 0; b < 256; b++) if (!bs.includes(b)) { bs.push(b); cs.push(256 + n); n++; }
  const B2U = new Array(256), U2B = new Map();
  bs.forEach((b, i) => { B2U[b] = String.fromCodePoint(cs[i]); U2B.set(String.fromCodePoint(cs[i]), b); });
  const RE = /(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+/gu;
  const enc = new TextEncoder();
  function Tok(v) {
    this.t = v.t; this.id = new Map(); v.t.forEach((s, i) => this.id.set(s, i));
    this.rank = new Map(); v.m.forEach((s, i) => this.rank.set(s, i));
    this.special = new Set(v.special); this.cache = new Map();
  }
  Tok.prototype.bpe = function (w) {
    const hit = this.id.get(w); if (hit !== undefined) return [hit];   // ignore_merges
    let c = this.cache.get(w); if (c) return c;
    let p = Array.from(w);
    while (p.length > 1) {
      let best = -1, br = Infinity;
      for (let i = 0; i < p.length - 1; i++) { const r = this.rank.get(p[i] + ' ' + p[i + 1]); if (r !== undefined && r < br) { br = r; best = i; } }
      if (best < 0) break;
      p.splice(best, 2, p[best] + p[best + 1]);
    }
    c = p.map(s => this.id.get(s)); this.cache.set(w, c); return c;
  };
  Tok.prototype.encode = function (text) {   // plain text only: never produces control tokens
    const out = [];
    for (const m of text.matchAll(RE)) {
      let s = ''; for (const b of enc.encode(m[0])) s += B2U[b];
      for (const x of this.bpe(s)) out.push(x);
    }
    return out;
  };
  Tok.prototype.bytes = function (id) {      // raw bytes of a token (special tokens -> their text)
    const s = this.t[id]; if (s === undefined) return new Uint8Array(0);
    if (this.special.has(id)) return enc.encode(s);
    const a = []; for (const ch of s) { const b = U2B.get(ch); if (b !== undefined) a.push(b); else for (const x of enc.encode(ch)) a.push(x); }
    return new Uint8Array(a);
  };
  if (typeof module !== 'undefined') module.exports = Tok; else window.Tok = Tok;
})();
