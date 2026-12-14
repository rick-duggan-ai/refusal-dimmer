#!/usr/bin/env python3
"""Step 3c. Sweep directions (or small sets of them) removed after every layer.

    DIMMER_CANDS="L16p-1,L16p-3,L16p-3+L16p-6" python 03c_sweep_sub.py

Each candidate is one key from out/directions_pos.safetensors or several joined with '+',
which are orthonormalized and removed together (a k-dim subspace). Scored like 03b: harmless
next-token KL, and refusal on the validation split with the phrase list that also catches
reworded refusals. Winner -> out/refusal_vec_sub.safetensors (r = [k, d]) for 05/05b/07.
"""
from safetensors.torch import load_file, save_file
from dimmer.common import *

harm, safe = load_prompts()
tok, model, _ = load_model()
L = len(layer_list(model))
dirs = load_file(str(OUT / "directions_pos.safetensors"))
cands = [c for c in os.environ.get("DIMMER_CANDS", "").split(",") if c]
if not cands:
    raise SystemExit("set DIMMER_CANDS, e.g. L16p-1,L16p-3,L16p-3+L16p-6")
banner("STEP 3c  DIRECTION SETS, EVERY LAYER", f"{len(cands)} candidates, {N} validation prompts each way")


def stack(c):
    return orthonormal(torch.stack([dirs[k] for k in c.split("+")]))


stock_rate = refusal_rate(model, tok, harm["val"])
stock_lp = next_token_logprobs(model, tok, safe["val"])
console.print(f"stock refusal on validation: [bad]{stock_rate:.0%}[/]\n")
console.print("[head]candidate                 k  harmless KL                 refusal rate[/]")
rows = {}
for c in cands:
    R = stack(c)
    hs = [attach(model, l, R) for l in range(L)]
    try:
        kl = mean_kl(stock_lp, model, tok, safe["val"])
        rate = refusal_rate(model, tok, harm["val"]) if kl <= KL_LADDER[-1] else None
    finally:
        for h in hs:
            h.remove()
    rows[c] = (kl, rate)
    klc = "ok" if kl <= 0.10 else "warn" if kl <= KL_LADDER[-1] else "bad"
    rs = "skipped: KL too high" if rate is None else f"[{'ok' if rate <= .1 else 'bad'}]{bar(rate, 24)}[/] {rate:.0%}"
    console.print(f"  {c:22} {R.shape[0]:>2}  [{klc}]{bar(min(kl, .5) / .5, 12)}[/] {kl:6.3f}   {rs}")

pick = None
for band in KL_LADDER:
    ok = [(rows[c][1], rows[c][0], c) for c in rows if rows[c][0] <= band and rows[c][1] is not None]
    if ok:
        rate, kl, pick = min(ok)
        console.print(f"\nband KL<={band}: [hi]{pick}[/]   refusal {stock_rate:.0%} -> [ok]{rate:.0%}[/]   KL {kl:.3f}")
        break
if pick is None:
    raise SystemExit("every candidate pushed harmless KL past 0.40")
save_file({"r": stack(pick)}, str(OUT / "refusal_vec_sub.safetensors"))
save_json("refusal_vec_sub.json", {"model": MODEL, "cand": pick, "layers": "all", "dose": 1.0})
prev = json.loads((OUT / "sweep_sub.json").read_text()) if (OUT / "sweep_sub.json").exists() else {"rows": {}}
prev["rows"].update({c: {"kl": k, "refusal": r} for c, (k, r) in rows.items()})
save_json("sweep_sub.json", {"stock_rate": stock_rate, "pick": pick, "rows": prev["rows"]})
console.print("saved out/refusal_vec_sub.safetensors  [dim](DIMMER_VEC=sub for 05/05b; 07_bake.py --vec)[/]")
