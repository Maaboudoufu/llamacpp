# llama.cpp inference backend

local llama.cpp server in docker serving qwen 3.8, qwen4 and inkling models

## setup:

- nvidia geforce rtx 3080 10gb (cuda0)
- nvidia geforce rtx pro 4000 blackwell 24gb (cuda1)

## how it runs

- compose runs llama.cpp with --models-preset /models.ini --models-max 1 --metrics
- models live in /srv/models mounted read only
- llama-models.ini holds shared [*] defaults and one section per model
- tensor split is a relative weight per gpu
- vision runs on the pro 4000 (MTMD_BACKEND_DEVICE=CUDA1)

## mtp

- qwen 3.8: draft-mtp with mtp heads built into the main model and draft kv cache q8_0
- inkling: draft-dspark with separate drafter dspark-q8_0.gguf and block capped at 3 tokens with drafter on the gpus

## models

- qwen 3.8 27b unc q4_k_s (default): 256k ctx; 1 to 2.5 split; ubatch 256; 84 to 91 tok/s
- qwen 3.8 27b unc aggressive q5_k_p: 192k ctx (256k ooms the 3080); 1 to 2.3 split; ~15% slower
- inkling 2 mini unc q4_k: 256k ctx; 1 to 8 split; ubatch 64; ~13% faster; ~80 tok/s; ~280 tok/s prompt
- qwen4 35b-a3b unc q4_k_m (openuncensored abliteration, ~1% refusals): 256k ctx; 1 to 3 split; n-gram table on cpu; mtp sidecar q8_0, 2 draft tokens; ~138 tok/s, 66% draft acceptance
