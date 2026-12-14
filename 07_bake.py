#!/usr/bin/env python3
"""Step 7. Bake the vector into the weights, for runtimes with no forward hooks (llama.cpp, Ollama).

Weight orthogonalization (Arditi et al. 2024, sec. 4.1): every matrix that WRITES into the
residual stream gets W <- W - r r^T W, so no block can put anything along r. Unlike the hook
(one layer, removable) this edits a copy of the checkpoint and removes r at every layer.

    python 07_bake.py --src <local snapshot> --dst ~/models/Qwen4-35B-A3B-dimmed \\
                      --vec out/refusal_vec_all.safetensors

--src can be a bf16 snapshot or an FP8 one (block-scaled, as in Qwen/Qwen4-35B-A3B-FP8).
FP8 is dequantized to bf16 and rewritten in the bf16 repo's exact layout (tensor names, fused
experts, shard files, index, config without quantization_config), taken from --layout
(default Qwen/Qwen4-35B-A3B; only its two small JSON files are fetched). The output then
looks to convert_hf_to_gguf.py like the official bf16 checkpoint. The cost is FP8 rounding
already baked into the source, which is far below what Q4_K_M quantization adds afterwards.

Works one output shard at a time on CPU; peak RAM is about one shard plus one fused tensor.

Qwen4 notes (hc_count=4 hyper-connections): each block's d-wide output is injected into all
four residual streams with a per-stream SCALAR weight, so a block output with no r component
adds none to any stream. Writers are the token embedding, attention o_proj, linear-attention
out_proj, routed and shared expert down_proj, the PLE value_proj, and the same in the MTP head.
One leak is left: the PLE block (layer 1) adds a depthwise conv over normed values, which is
per-channel and can reintroduce a little r. 03b_sweep_all.py measures the hook equivalent.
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
INDEX = "model.safetensors.index.json"


def axis_for(name: str):
    if SKIP.search(name):
        return None
    for pat, ax in WRITERS:
        if re.search(pat, name):
            return ax
    return None


def orthogonalize(w: torch.Tensor, R: torch.Tensor, axis: int) -> torch.Tensor:
    """W <- W - R^T R W along `axis`; R is [k, d] with orthonormal rows (k=1: one direction)."""
    wf = w.float().movedim(axis, -1)
    wf = wf - (wf @ R.T) @ R
    return wf.movedim(-1, axis).to(w.dtype).contiguous()


def block_dequant(q: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """FP8 weight x per-block scale_inv (block size from the scale grid, as transformers does)."""
    rows, cols = q.shape[-2:]
    sr, sc = s.shape[-2:]
    if rows % sr or cols % sc:
        raise ValueError(f"weight {tuple(q.shape)} not divisible by scale grid {tuple(s.shape)}")
    w = q.float().reshape(-1, sr, rows // sr, sc, cols // sc)
    w = w * s.float().reshape(-1, sr, 1, sc, 1)
    return w.reshape(q.shape).to(torch.bfloat16)


class Reader:
    """Serve tensors by their name in the OUTPUT (bf16) layout, from a bf16 or FP8 snapshot."""

    def __init__(self, src: Path):
        idx = src / INDEX
        if idx.exists():
            self.where = json.loads(idx.read_text())["weight_map"]
        else:  # single-file checkpoint
            f = next(src.glob("*.safetensors"))
            with safe_open(str(f), "pt") as h:
                self.where = {k: f.name for k in h.keys()}
        self.src, self.handles = src, {}

    def raw(self, k):
        f = self.where[k]
        if f not in self.handles:
            self.handles[f] = safe_open(str(self.src / f), "pt")
        return self.handles[f].get_tensor(k)

    def get(self, name):
        if name in self.where:
            t = self.raw(name)
            if t.dtype != torch.float8_e4m3fn:
                return t
            blk = name[: -len("weight")] + "weight_scale_inv"
            if blk in self.where:
                return block_dequant(t, self.raw(blk))
            per_tensor = re.sub(r"\.shard_\d+\.weight$", ".weight_scale", name)
            if per_tensor != name and per_tensor in self.where:  # sharded n-gram table
                return (t.float() * self.raw(per_tensor).float()).to(torch.bfloat16)
            raise KeyError(f"{name}: FP8 with no scale found")
        m = re.fullmatch(r"(.+\.mlp\.experts)\.(gate_up_proj|down_proj)", name)
        if m:  # fuse per-expert FP8 tensors into the bf16 repo's 3-D layout
            p, kind = m.groups()
            n = 0
            while f"{p}.{n}.down_proj.weight" in self.where:
                n += 1
            if n == 0:
                raise KeyError(f"{name}: no per-expert tensors under {p}")
            if kind == "down_proj":
                return torch.stack([self.get(f"{p}.{e}.down_proj.weight") for e in range(n)])
            # gate first, then up: modeling does `gate, up = linear(x, gate_up_proj[e]).chunk(2)`
            return torch.stack([torch.cat([self.get(f"{p}.{e}.gate_proj.weight"),
                                           self.get(f"{p}.{e}.up_proj.weight")]) for e in range(n)])
        raise KeyError(f"{name}: not in source and no conversion rule")


def resolve_layout(spec: str) -> Path:
    p = Path(spec).expanduser()
    if p.is_dir():
        return p
    from huggingface_hub import hf_hub_download
    hf_hub_download(spec, INDEX)  # lands in the same snapshot dir as config.json
    return Path(hf_hub_download(spec, "config.json")).parent


ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True, type=Path, help="local snapshot, bf16 or FP8")
ap.add_argument("--dst", required=True, type=Path, help="output dir (created, must be empty)")
ap.add_argument("--vec", type=Path, default=OUT / "refusal_vec.safetensors")
ap.add_argument("--layout", default="Qwen/Qwen4-35B-A3B",
                help="FP8 sources only: bf16 repo id or dir giving the output layout")
ap.add_argument("--no-mtp", action="store_true", help="leave the MTP draft head untouched")
args = ap.parse_args()
args.src, args.dst = args.src.expanduser(), args.dst.expanduser()

src_cfg = json.loads((args.src / "config.json").read_text())
fp8 = "quantization_config" in src_cfg
layout = resolve_layout(args.layout) if fp8 else args.src
cfg = json.loads((layout / "config.json").read_text())
plan = collections.defaultdict(list)  # output file -> tensor names, in the layout's order
if (layout / INDEX).exists():
    for k, f in json.loads((layout / INDEX).read_text())["weight_map"].items():
        plan[f].append(k)
else:
    f = next(layout.glob("*.safetensors"))
    with safe_open(str(f), "pt") as h:
        plan[f.name] = list(h.keys())

banner("STEP 7  BAKE IT IN", f"{args.src} -> {args.dst}" + (f"   (FP8 -> bf16, layout {args.layout})" if fp8 else ""))
d = cfg.get("text_config", cfg)["hidden_size"]
r = orthonormal(load_file(str(args.vec))["r"])  # [k, d]: one direction or a small set
if r.shape[-1] != d:
    raise SystemExit(f"vector has {r.shape[-1]} dims, model hidden_size is {d}: wrong model?")
if args.dst.exists() and any(args.dst.iterdir()):
    raise SystemExit(f"{args.dst} is not empty")
args.dst.mkdir(parents=True, exist_ok=True)
console.print(f"{len(plan)} output shards, hidden size {d}, vector {args.vec}\n")

reader = Reader(args.src)
edited, worst = [], 0.0
for i, (fname, names) in enumerate(sorted(plan.items()), 1):
    tensors = {}
    for name in names:
        w = reader.get(name)
        ax = axis_for(name)
        if ax is not None and not (args.no_mtp and name.startswith("mtp.")):
            if w.shape[ax] != d:
                raise SystemExit(f"{name}: axis {ax} is {w.shape[ax]}, expected {d}; check WRITERS")
            w = orthogonalize(w, r, ax)
            # residual of the edit, in the stored dtype: should be ~bf16 noise
            worst = max(worst, (w.float().movedim(ax, -1) @ r.T).abs().max().item())
            edited.append(name)
        tensors[name] = w.contiguous()
    save_file(tensors, str(args.dst / fname), metadata={"format": "pt"})
    n = sum(1 for k in names if k in edited)
    del tensors
    console.print(f"  [{i:>2}/{len(plan)}] {fname}  {len(names)} tensors, [hi]{n}[/] writers orthogonalized")

# config + index from the layout (FP8: the bf16 repo's, so no quantization_config);
# tokenizer, templates, processor files from the source
for f in (layout / "config.json", layout / INDEX):
    if f.exists():
        shutil.copy2(f, args.dst / f.name)
for f in args.src.iterdir():
    if f.name.startswith(".") or f.suffix == ".safetensors" or (args.dst / f.name).exists():
        continue
    if f.is_file():
        shutil.copy2(f, args.dst / f.name)
    elif f.is_dir():
        shutil.copytree(f, args.dst / f.name, dirs_exist_ok=True)

meta = {}
for j in (args.vec.with_suffix(".json").name, "refusal_vec_all.json", "refusal_vec.json"):
    if (OUT / j).exists():
        meta = load_json(j)
        break
(args.dst / "dimmer_bake.json").write_text(json.dumps({
    "source": str(args.src), "source_fp8": fp8, "layout": str(args.layout) if fp8 else None,
    "vector": str(args.vec), "vector_meta": meta, "edited_tensors": len(edited),
    "max_residual": worst, "mtp": not args.no_mtp}, indent=1))
console.print(f"\n[ok]{len(edited)} tensors edited[/], max |W^T r| after edit {worst:.2e} (bf16 rounding)")
