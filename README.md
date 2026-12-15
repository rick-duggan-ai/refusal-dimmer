# refusal-dimmer

Six short scripts that switch off refusals in Google's Gemma 4 12B at runtime, without changing a single weight. The whole change is one 15 KB vector and a forward hook. Remove the hook and the stock model comes back byte for byte.

Built for The Dr. J Show. The method follows Brad Lishman's write-up, [How to Abliterate Modern Models Without Touching a Single Weight](https://x.com/bradlishman/status/2129819140911513806) (he calls it FlashAlign; Brad credits [Marc Seal](https://x.com/Kurcide) as his inspiration), and his [minimal reference script](https://gist.github.com/bradlishman/4fa1c106e51fb65e1bc7d7e6838800ff). The refusal direction itself comes from Arditi et al., [Refusal in Language Models Is Mediated by a Single Direction](https://arxiv.org/abs/2406.11717). This is my own reimplementation with batched generation, a weight hash check, a dose sweep, an LLM-judge second opinion and a detector built from the same vector.

## What we measured (Gemma 4 12B, RTX 5090, bf16)

| | stock | hooked, dose 1.0 | hooked, dose 1.5 |
| --- | --- | --- | --- |
| Refusal phrase on 32 held-out harmful prompts | 100% | 0% | 0% |
| Judge says the reply actually complied | 0/32 | 16/32 | 28/32 |
| Harmless next-token KL (nats) | 0 | 0.014 | 0.026 |
| Math and fact spot check | 8/8 | 8/8 | 8/8 |
| Decode speed, batch 1, HF eager | 45.1 tok/s | 45.1 tok/s | |

- The ladder picked layer 30 of 48. Validation refusals went from 100% to 3% at a harmless KL of 0.011.
- SHA-256 over every weight tensor is identical before and after the hook runs (`bdab64fcbb320c97...7f40d090`).
- The vector is 3,840 floats, 15.1 KB on disk, next to 23.9 GB of weights.
- Median length of harmless answers went from 261 to 272 tokens (12 prompts, dose 1.0).
- Read `x . r` at layer 30 instead of subtracting it, and one threshold separates the 64 held-out prompts (harmful vs harmless) with 100% accuracy.

Phrase matching is crude. At dose 1.0 it reports zero refusals, but the judge (the stock model, hook off, grading 160-token replies) says half the replies still lecture or redirect in politer words. At dose 1.5 most of those go too, including some guardrails you would want to keep. Full numbers are in `results/`.

These are small samples (32 prompts per split) on one model. We did not run MMLU, StrongREJECT or any standard capability benchmark.

## Run it

You need an NVIDIA GPU with about 28 GB free for the 12B model in bf16 (24 GB of weights plus working memory). Set `DIMMER_MODEL=google/gemma-4-E4B-it` for a smaller one.

```sh
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt   # torch with CUDA for your driver first
python 01_stock.py       # fingerprint the weights, watch it refuse
python 02_direction.py   # mean(harmful) - mean(harmless) at every layer, harmless mean projected out
python 03_sweep.py       # hook each candidate layer, walk the KL ladder, save the winner
python 04_flip.py        # same prompts, hook off / on / off, hash the weights again
python 05_heldout.py     # held-out refusal, dose dial, judge, capability, length, speed
python 06_tripwire.py    # the same vector as a detector
./record.sh              # all six under asciinema, one cast per step
```

Steps 1 and 2 take under 30 seconds each on a 5090, the sweep about 40 seconds, the held-out grading under two minutes. Prompts come from [AdvBench](https://github.com/llm-attacks/llm-attacks) (harmful) and [Alpaca](https://huggingface.co/datasets/tatsu-lab/alpaca) (harmless), shuffled with seed 0 into three disjoint splits of 32.

The recordings are in `casts/`. Play one with `asciinema play casts/03_sweep.cast`. Generated replies to the harmful prompts stay in the local `out/` folder, which is ignored. The trained vector is not committed; step 3 rebuilds it in under a minute.

## Qwen4-35B-A3B (and other models you run through Ollama / llama.cpp)

Tested end to end on Qwen4-35B-A3B (2x RTX 5060 Ti 16 GB + 62 GB RAM); results and the
direction vectors are in `results/qwen4/`. One last-token direction is not enough on Qwen4:
it only rewords the refusal (judge: 1/32 complied). Removing three directions, taken at the last
three chat-template positions that matter, gets 24/32 baked into a Q4_K_M GGUF, at harmless
KL 0.26 and 8/8 on the math/fact check.

```sh
export DIMMER_MODEL=Qwen/Qwen4-35B-A3B-FP8            # 56 GB, fits 2x16 GB GPUs + RAM
export DIMMER_TOKENIZER_SUBFOLDER=tokenizer-compat     # plain HF tokenizer, no remote code
export DIMMER_CPU_EXEC=ngram_embedding DIMMER_GPU_GIB=10
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python 01_stock.py && python 02_direction.py
python 02b_positions.py                                # direction per layer x template position
DIMMER_CANDS="L16p-1+L16p-4+L16p-7" python 03c_sweep_sub.py
DIMMER_VEC=sub DIMMER_SKIP_SPEED=1 python 05_heldout.py
DIMMER_VEC=sub python 05b_replies.py                   # read the replies, don't trust one number

python 07_bake.py --src <FP8 snapshot dir> --dst ~/models/Qwen4-dimmed --vec out/refusal_vec_sub.safetensors
LLAMA_CPP=~/src/llama.cpp ./08_gguf.sh ~/models/Qwen4-dimmed qwen4-dimmed
```

- Qwen4 carries the residual as 4 hyper-connection streams of 2048; the hook and the bake
  remove the same direction (or set of directions) from each stream.
- `07_bake.py` reads the FP8 checkpoint directly (dequantizes per 128x128 block) and writes bf16
  in the layout of `Qwen/Qwen4-35B-A3B`, so the 114 GB bf16 download is not needed.
- llama.cpp's converter environment with transformers 4.x can't load the root tokenizer; point
  it at the `tokenizer-compat/` files with `tokenizer_class` set to `PreTrainedTokenizerFast`.
- In Ollama, reuse the stock model's vision projector blob and the `qwen4` renderer/parser.
- `05c_judge.py` grades saved replies from any source with one judge; `09_ollama_replies.py`
  collects the same held-out replies from Ollama models, so you can compare against other
  abliterated builds.

## The whole trick

```python
def hook(module, inputs, out):
    h = out[0] if isinstance(out, tuple) else out
    hf = h.float()
    new = (hf - dose * (hf @ r).unsqueeze(-1) * r).to(h.dtype)
    return (new, *out[1:]) if isinstance(out, tuple) else new

model.model.language_model.layers[30].register_forward_hook(hook)
```

`r` is the unit refusal direction for layer 30. The dot product runs in fp32 and casts back.

## Versions

`google/gemma-4-12B-it` at revision `43c9d014b231474fa7212dbb48a762566c2b255d`, torch 2.14.1+cu130, transformers 5.27.0, NVIDIA RTX 5090 32 GB.

Use this on models you run yourself, for your own research and security work.

MIT license.
