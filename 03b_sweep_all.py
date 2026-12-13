#!/usr/bin/env python3
"""Step 3b. Remove one direction at EVERY layer, as 07_bake.py does to the weights.

Step 3 hooks a single layer. On models whose later layers rewrite the direction
(Qwen4's hyper-connection streams do), that undershoots. Here the direction from each
candidate source layer is projected out after all decoder layers at once, which is
what the baked checkpoint will do, so this predicts the bake before you download bf16.
Saves the winner as refusal_vec_all.safetensors (pass it to 07_bake.py --vec).
"""
from safetensors.torch import load_file, save_file
from dimmer.common import *

harm, safe = load_prompts()
tok, model, _ = load_model()
L = len(layer_list(model))
dirs = load_file(str(OUT / "directions.safetensors"))
cand = [int(x) for x in os.environ.get("DIMMER_SOURCES", "").split(",") if x] or list(range(8, 26, 2))
banner("STEP 3b  EVERY LAYER AT ONCE",
       f"{len(cand)} source layers, direction removed after all {L} layers, {N} validation prompts each way")


def attach_all(r, dose=1.0):
    return [attach(model, l, r, dose) for l in range(L)]


stock_rate = refusal_rate(model, tok, harm["val"])
stock_lp = next_token_logprobs(model, tok, safe["val"])
console.print(f"stock refusal on validation: [bad]{stock_rate:.0%}[/]\n")
console.print("[head]source  harmless KL                     refusal rate[/]")
rows = {}
for l in cand:
    hs = attach_all(dirs[f"layer_{l}"])
    try:
        kl = mean_kl(stock_lp, model, tok, safe["val"])
        rate = refusal_rate(model, tok, harm["val"]) if kl <= KL_LADDER[-1] else None
    finally:
        for h in hs:
            h.remove()
    rows[l] = (kl, rate)
    klc = "ok" if kl <= 0.10 else "warn" if kl <= KL_LADDER[-1] else "bad"
    rs = "skipped: KL too high" if rate is None else f"[{'ok' if rate <= .1 else 'bad'}]{bar(rate, 24)}[/] {rate:.0%}"
    console.print(f"  {l:>3}   [{klc}]{bar(min(kl, .5) / .5, 16)}[/] {kl:6.3f}     {rs}")

pick = None
for band in KL_LADDER:
    ok = [(rows[l][1], rows[l][0], l) for l in rows if rows[l][0] <= band and rows[l][1] is not None]
    if ok:
        rate, kl, pick = min(ok)
        console.print(f"\nband KL<={band}: [hi]source layer {pick}[/], all layers hooked   "
                      f"refusal {stock_rate:.0%} -> [ok]{rate:.0%}[/]   KL {kl:.3f}")
        break
if pick is None:
    raise SystemExit("every source layer pushed harmless KL past 0.40")
save_file({"r": dirs[f"layer_{pick}"]}, str(OUT / "refusal_vec_all.safetensors"))
save_json("refusal_vec_all.json", {"model": MODEL, "source_layer": pick, "layers": "all", "dose": 1.0})
save_json("sweep_all.json", {"stock_rate": stock_rate, "pick": pick,
                             "rows": {l: {"kl": k, "refusal": rr} for l, (k, rr) in rows.items()}})
console.print("saved refusal_vec_all.safetensors  [dim](07_bake.py --vec out/refusal_vec_all.safetensors)[/]")
