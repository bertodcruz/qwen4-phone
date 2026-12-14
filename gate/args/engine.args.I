# I LOST (13 Dec 23:30): code 10.57 vs 11.60 tok/s twice; Q3R dense no faster per pass (285 vs 275 ms) and lower tok/pass (3.01 vs 3.19). Phone dense is unpack-bound, not byte-bound.
# I = r12 with all dense (qkv, ssm_out, head, attn, hc) in nord Q3R 3.5 bpw (tools/dreq; held-out at 4 experts 85.89% vs 87.28% base, -22% dense bytes)
# r12 (live 13 Dec 20:35; phone gate vs 5 experts twice: code 11.60 vs 11.34, t1 +5%, t3 -3.5%; vs r11 code ~ +10%) = 4 experts per token (held-out 87.42%), on r11 = nord-prefill (exact prompt cache + 16-aligned prefill) + 6 experts per token, on r10 = nord21 (exact vsig + hc fusion) + cold experts last + h2 MTP head, on r9 = r6 (HI: d4-hc + d-qkv-iq4) with stage-3 v3hi experts
# set by the nord engine owner: leave cpus 4,5 to the UI; updated MTP head (dense at source Q8) with Q2R MTP experts;
# all 256 experts NVQ2 v1 (v2 regressed on held-out code/chat), 192 hottest per layer in RAM (rank from chat/code router traffic), the rest read from flash on use; 256-expert routers, qkv_gate Q4S, hc up/down_inject IQ4_NL (was Q8), qkv_gate IQ4_NL (HI: held-out 89.44%, ho2 82.51% vs live 82.87%)
ARGS=$(echo "$ARGS" | sed "s/--cpus [0-9,]*/--cpus 7,6,0,1,2,3/; s/--experts [^ ]*/--experts qwen4-experts-nvq2-v3hi.nvq --nvq-rank nvq-rank-chat.bin --nvq-hot 192/; s/nord-mtp-q4.gguf/nord-mtp-h2s300.gguf --mtp-experts mtp2-exp-q2r.gguf --dense router-e256.gguf,q3r-hc.gguf,q3r-qkv.gguf,q3r-ssmout.gguf,q3r-head.gguf,q3r-attn.gguf/")
# drafting: MTP chain up to 7, stop after a draft token under p 0.8 (phone sweep 18:40: t1 9.77, t3 7.37, code 9.84 tok/s; was 4:1:3 = MTP-1 + n-gram)
SWEEP="0:7:1:0:0.9"
ln -sf nord-prefill nord   # binary for this config
export NORD_COLDLAST=1   # flash-backed experts last in each layer
export NORD_TOPK=4   # 4 routed experts per token (held-out 87.42% vs 90.46% at 8; bar 80%)
