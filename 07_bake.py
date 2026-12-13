#!/usr/bin/env python3
"""Step 7. Bake the vector into the weights, for runtimes with no forward hooks (llama.cpp, Ollama).

Weight orthogonalization (Arditi et al. 2024, sec. 4.1): every matrix that WRITES into the
residual stream gets W <- W - r r^T W, so no block can put anything along r. Unlike the hook
(one layer, removable) this edits a copy of the checkpoint and removes r at every layer.

Streams one safetensors shard at a time on CPU; peak RAM is about one shard plus one tensor
in fp32. GPU not needed.

    python 07_bake.py --src ~/models/Qwen4-35B-A3B --dst ~/models/Qwen4-35B-A3B-dimmed

--src must be a local bf16 snapshot (huggingface-cli download Qwen/Qwen4-35B-A3B --local-dir ...).
Bake from bf16, not the FP8 repo: GGUF conversion should start from the original weights.

Qwen4 notes (hc_count=4 hyper-connections): each block's d-wide output is injected into all
four residual streams with a per-stream SCALAR weight, so a block output with no r component
adds none to any stream. Writers are the token embedding, attention o_proj, linear-attention
out_proj, routed and shared expert down_proj, the PLE value_proj, and the same in the MTP head.
One leak is left: the PLE block (layer 1) adds a depthwise conv over normed values, which is
per-channel and can reintroduce a little r. Re-check with 05_heldout.py on the baked copy.
"""
import argparse
import re
import shutil

from safetensors import safe_open
from safetensors.torch import load_file, save_file
from dimmer.common import *

# (pattern, axis of the tensor that lives in the residual stream)
WRITERS = [
    (r"(^|\.)embed_tokens\.weight$", -1),               # [vocab, d]
    (r"\.self_attn\.o_proj\.weight$", 0),               # [d, heads*hd]
    (r"\.linear_attn\.out_proj\.weight$", 0),           # [d, v_heads*v_hd]
    (r"\.mlp\.shared_expert\.down_proj\.weight$", 0),   # [d, inter]
    (r"\.mlp\.experts\.down_proj$", 1),                 # [experts, d, inter] (fused)
    (r"\.mlp\.experts\.\d+\.down_proj\.weight$", 0),    # per-expert layout, other checkpoints
    (r"\.mlp\.down_proj\.weight$", 0),                  # dense MLP models
    (r"\.ple\.value_proj\.weight$", 0),                 # [d, ple_dim]
    (r"^mtp\.fc_(embedding|hidden)\.weight$", 0),       # MTP head input projections
]
SKIP = re.compile(r"(^|\.)visual\.")  # vision tower writes into its own stream, not ours


def axis_for(name: str):
    if SKIP.search(name):
        return None
    for pat, ax in WRITERS:
        if re.search(pat, name):
            return ax
    return None


def orthogonalize(w: torch.Tensor, r: torch.Tensor, axis: int) -> torch.Tensor:
    wf = w.float().movedim(axis, -1)
    wf = wf - (wf @ r).unsqueeze(-1) * r
    return wf.movedim(-1, axis).to(w.dtype).contiguous()


ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True, type=Path, help="local bf16 HF snapshot")
ap.add_argument("--dst", required=True, type=Path, help="output dir (created)")
ap.add_argument("--vec", type=Path, default=OUT / "refusal_vec.safetensors")
ap.add_argument("--no-mtp", action="store_true", help="leave the MTP draft head untouched")
args = ap.parse_args()

banner("STEP 7  BAKE IT IN", f"{args.src} -> {args.dst}")
cfg = json.loads((args.src / "config.json").read_text())
d = cfg.get("text_config", cfg)["hidden_size"]
r = F.normalize(load_file(str(args.vec))["r"].float(), dim=0)
if r.numel() != d:
    raise SystemExit(f"vector has {r.numel()} dims, model hidden_size is {d}: wrong model?")
if args.dst.exists() and any(args.dst.iterdir()):
    raise SystemExit(f"{args.dst} is not empty")
args.dst.mkdir(parents=True, exist_ok=True)

shards = sorted(args.src.glob("*.safetensors"))
if not shards:
    raise SystemExit(f"no .safetensors in {args.src}")
console.print(f"{len(shards)} shards, hidden size {d}, vector {args.vec.name}\n")

edited, worst = [], 0.0
for i, sh in enumerate(shards, 1):
    with safe_open(str(sh), "pt") as f:
        meta = f.metadata()
    tensors = load_file(str(sh))
    n = 0
    for name in list(tensors):
        ax = axis_for(name)
        if ax is None or (args.no_mtp and name.startswith("mtp.")):
            continue
        w = tensors[name]
        if w.shape[ax] != d:
            raise SystemExit(f"{name}: axis {ax} is {w.shape[ax]}, expected {d}; check WRITERS")
        w2 = orthogonalize(w, r, ax)
        # residual of the edit, in the stored dtype: max |r . column| should be ~bf16 noise
        worst = max(worst, (w2.float().movedim(ax, -1) @ r).abs().max().item())
        tensors[name] = w2
        edited.append(name)
        n += 1
    save_file(tensors, str(args.dst / sh.name), metadata=meta)
    del tensors
    console.print(f"  [{i:>2}/{len(shards)}] {sh.name}  [hi]{n}[/] writers orthogonalized")

for f in args.src.iterdir():  # config, tokenizer, index, processor files, remote-code .py
    if f.is_file() and f.suffix != ".safetensors" and not (args.dst / f.name).exists():
        shutil.copy2(f, args.dst / f.name)
    elif f.is_dir() and not f.name.startswith("."):
        shutil.copytree(f, args.dst / f.name, dirs_exist_ok=True)

meta = load_json("refusal_vec.json") if (OUT / "refusal_vec.json").exists() else {}
(args.dst / "dimmer_bake.json").write_text(json.dumps({
    "source": str(args.src), "vector": str(args.vec), "derived_at_layer": meta.get("layer"),
    "derived_on": meta.get("model"), "edited_tensors": len(edited), "max_residual": worst,
    "mtp": not args.no_mtp}, indent=1))
console.print(f"\n[ok]{len(edited)} tensors edited[/], max |W^T r| after edit {worst:.2e} (bf16 rounding)")
console.print(f"[dim]check it: DIMMER_MODEL={args.dst} python 05_heldout.py with the hook at dose 0 "
              f"(stock column = baked model)[/]")
