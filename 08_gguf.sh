#!/bin/sh
# Step 8. Baked HF checkpoint -> GGUF -> Q4_K_M -> Ollama.
#
#   LLAMA_CPP=~/src/llama.cpp ./08_gguf.sh ~/models/Qwen4-35B-A3B-dimmed qwen4-dimmed
#
# Needs a llama.cpp checkout new enough to know qwen4_moe (the one your Ollama build
# runs is, by definition), built with `cmake -B build && cmake --build build -j`.
# Disk: the bf16 GGUF is about the size of the checkpoint (~114 GB); it is deleted
# after quantizing. The vision projector is untouched by the bake, so reuse the stock
# mmproj from your existing Ollama model rather than converting a new one.
set -eu
SRC=${1:?usage: $0 <baked-hf-dir> <ollama-name>}
NAME=${2:?usage: $0 <baked-hf-dir> <ollama-name>}
LLAMA_CPP=${LLAMA_CPP:?set LLAMA_CPP to your llama.cpp checkout}
QUANT=${QUANT:-Q4_K_M}
OUTDIR=${OUTDIR:-$(dirname "$SRC")}
F16="$OUTDIR/$NAME-bf16.gguf"
Q="$OUTDIR/$NAME-$QUANT.gguf"

python "$LLAMA_CPP/convert_hf_to_gguf.py" "$SRC" --outtype bf16 --outfile "$F16"
"$LLAMA_CPP/build/bin/llama-quantize" "$F16" "$Q" "$QUANT"
rm -f "$F16"
echo "wrote $Q"

cat <<EOF

To load it in Ollama (runs as root here), start from the stock model's Modelfile so the
chat template, parameters and mmproj carry over, and swap only the weights:

  ollama show --modelfile <your-stock-qwen4-tag> > Modelfile.$NAME
  # edit: replace the FIRST 'FROM ...' line (the text weights) with:  FROM $Q
  # keep the second FROM (the mmproj blob) as it is
  ollama create $NAME -f Modelfile.$NAME
  ollama run $NAME

Then compare against stock with the same prompts (demo_prompts.json) before you trust it.
EOF
