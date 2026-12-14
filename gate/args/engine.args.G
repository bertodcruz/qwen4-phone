# G LOST (13 Dec 21:30): code 6.27 vs 11.58 tok/s twice. IQ3/IQ2 dense kernels are ~2x slower per pass on the SD765G; keep Q4-family dense.
# r13 candidate = smaller dense weights (cmb-mod: qkv IQ2_XS, ssm_out/head/hc IQ3_XXS, attn IQ3_S, router Q8_0; -502 MB per pass; held-out 86.63% at 5 experts), on r12 = 4 experts per token (held-out 87.42%), on r11 = nord-prefill (exact prompt cache + 16-aligned prefill) + 6 experts per token, on r10 = nord21 (exact vsig + hc fusion) + cold experts last + h2 MTP head, on r9 = r6 (HI: d4-hc + d-qkv-iq4) with stage-3 v3hi experts
# set by the nord engine owner: leave cpus 4,5 to the UI; updated MTP head (dense at source Q8) with Q2R MTP experts;
# all 256 experts NVQ2 v1 (v2 regressed on held-out code/chat), 192 hottest per layer in RAM (rank from chat/code router traffic), the rest read from flash on use; 256-expert routers, qkv_gate Q4S, hc up/down_inject IQ4_NL (was Q8), qkv_gate IQ4_NL (HI: held-out 89.44%, ho2 82.51% vs live 82.87%)
ARGS=$(echo "$ARGS" | sed "s/--cpus [0-9,]*/--cpus 7,6,0,1,2,3/; s/--experts [^ ]*/--experts qwen4-experts-nvq2-v3hi.nvq --nvq-rank nvq-rank-chat.bin --nvq-hot 192/; s/nord-mtp-q4.gguf/nord-mtp-h2s300.gguf --mtp-experts mtp2-exp-q2r.gguf --dense mod-router-q8_0.gguf,mod-hc-iq3_xxs.gguf,mod-qkv-iq2_xs.gguf,mod-ssmout-iq3_xxs.gguf,mod-attn-iq3_s.gguf,mod-head-iq3_xxs.gguf/")
# drafting: MTP chain up to 7, stop after a draft token under p 0.8 (phone sweep 18:40: t1 9.77, t3 7.37, code 9.84 tok/s; was 4:1:3 = MTP-1 + n-gram)
SWEEP="0:7:1:0:0.9"
ln -sf nord-prefill nord   # binary for this config
export NORD_COLDLAST=1   # flash-backed experts last in each layer
export NORD_TOPK=4   # 4 routed experts per token (held-out 87.42% vs 90.46% at 8; bar 80%)
