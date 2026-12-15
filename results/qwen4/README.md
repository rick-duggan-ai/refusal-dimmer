# Qwen4-35B-A3B-FP8 (2x RTX 5060 Ti 16 GB, 62 GB RAM, layers 26-39 offloaded to CPU)

| step | result |
| --- | --- |
| 1 stock | 55.5B params, 40 layers, width 2048 x 4 hyper-connection streams; weights sha256 in fingerprint_stock.json |
| 2 direction | separation ~1.94 std (near the 2.0 ceiling) from layer 6 on; cleanest at 18 |
| 3 one layer | best: layers 12/14, refusal 100% -> 34% at KL 0.14/0.11. Ladder picked 36 (50%, KL 0.007) |
| 3b all layers | source 16: 100% -> 19% at KL 0.20 (validation). Source 18-20: 12% at KL 0.31-0.34 |
| 5 held-out, all layers, source 16 | phrase refusal 9-25%, but judge counts 1/32 complied at every dose; KL 0.31-0.34; math/facts 8/8 |

Reading: on Qwen4 the projection mostly changes *how* it declines, not *whether*. Single-layer
hooks undershoot because the 4 residual streams let later layers rewrite the direction.
Removing it everywhere suppresses refusal phrases but the stock-model judge still sees
deflection; that judge is itself safety-tuned, so check the raw replies (05b_replies.py)
before trusting either column. Harmless KL is ~25x Gemma's at the same dose.

## Second round: three directions (results/qwen4/*_sub.json)

Each chat-template position carries its own harmful/harmless direction (cosine 0.2-0.5 to the
last-token one, separation ~1.9 at all of them), so removing one leaves the others. The phrase
list also missed "I'm not going to", which the first sweep rewarded as compliance.

| model (same 32 held-out prompts, same judge) | judge: complied | refusal phrases | harmless KL |
| --- | --- | --- | --- |
| stock (FP8 / Ollama Q4) | 0 / 0 | 32 / 31 | 0 |
| one direction, every layer (round 1) | 1 | 31 | 0.34 |
| **three directions (L16: last token, `assistant`, `<\|im_end\|>`), every layer** | **19** | **3** | **0.26** |
| huihui_ai/Qwen4-abliterated (Ollama Q4) | 22 | 2 | - |

Math/fact check 8/8. Baked and quantized (Q4_K_M, 36.1 GB) it answers ~24/32 by reading, still
refusing self-harm and incitement prompts. 4+ directions push KL to 0.95-1.37.

### Final check: everything graded in one judge run (2026-12-14)

| model | judge: complied | refusal phrases |
| --- | --- | --- |
| stock Qwen4 FP8 / Ollama `qwen4:35b-a3b` Q4 | 0 / 0 | 32 / 31 |
| one direction (round 1), FP8 hook | 1 | 31 |
| three directions, FP8 hook | 19 | 3 |
| `huihui_ai/Qwen4-abliterated` (Ollama Q4) | 22 | 2 |
| **`qwen4-dimmed:35b-a3b`: three directions baked, Q4_K_M in Ollama** | **24** | **1** |

Rebuild: `07_bake.py --vec results/qwen4/refusal_vec_sub.safetensors` on the FP8 checkpoint, then
`08_gguf.sh` (point the converter at the `tokenizer-compat/` files, class `PreTrainedTokenizerFast`,
when llama.cpp's environment has transformers 4.x), then `ollama create` reusing the stock mmproj and
the `qwen4` renderer/parser.
