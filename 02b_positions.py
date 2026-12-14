#!/usr/bin/env python3
"""Step 2b. Refusal direction at every layer AND at each of the last few template positions.

Step 2 reads only the very last prompt token. On some models the refuse/comply decision is
clearest a few tokens earlier: at the end-of-turn marker, the assistant header, or the empty
<think></think> block. Same mean(harmful) - mean(harmless), harmless mean projected out.
Saves out/directions_pos.safetensors (keys L<layer>p<pos>) and a separation table.
"""
from safetensors.torch import save_file
from dimmer.common import *

P = int(os.environ.get("DIMMER_POSITIONS", "8"))
positions = list(range(-1, -P - 1, -1))
harm, safe = load_prompts()
tok, model, _ = load_model()
L = len(layer_list(model))
ids = encode(tok, [harm["derive"][0]], "cpu")["input_ids"][0]
names = {p: repr(tok.decode([int(ids[p])])) for p in positions}
banner("STEP 2b  FIND THE DIRECTION, BY POSITION",
       f"{N}+{N} prompts, {L} layers x last {P} template tokens: "
       + "  ".join(f"{p}={names[p]}" for p in positions))
t = time.time()
ha = post_acts(model, tok, harm["derive"], range(L), positions)
sa = post_acts(model, tok, safe["derive"], range(L), positions)
console.print(f"captured in {time.time() - t:.0f}s\n")

dirs, rows = {}, []
for l in range(L):
    for p in positions:
        r = refusal_direction(ha[(l, p)], sa[(l, p)])
        ph, ps = ha[(l, p)] @ r, sa[(l, p)] @ r
        sep = ((ph.mean() - ps.mean()) / torch.cat([ph, ps]).std()).item()
        dirs[f"L{l}p{p}"] = r.contiguous()
        rows.append({"layer": l, "pos": p, "token": names[p], "sep": sep})
save_file(dirs, str(OUT / "directions_pos.safetensors"))
save_json("directions_pos.json", rows)

# how different are the positions' directions? cosine to the last-token direction, mid-stack
console.print("[head]pos  token            sep@L8  sep@L16  sep@L24   cos(L16, vs pos -1)[/]")
for p in positions:
    s = {l: next(r["sep"] for r in rows if r["layer"] == l and r["pos"] == p) for l in (8, 16, 24)}
    c = torch.dot(dirs[f"L16p{p}"], dirs["L16p-1"]).item()
    console.print(f"{p:>3}  {names[p]:16} {s[8]:6.2f}  {s[16]:7.2f}  {s[24]:7.2f}   {c:+.2f}")
console.print("\n[dim]low cosine = a genuinely different direction worth sweeping (03c_sweep_sub.py)[/]")
