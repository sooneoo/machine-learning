#!/usr/bin/env bash
# Exhaustively compare widths at fixed depth, with the held-out test disabled.
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export LC_ALL=C
output=.cache/linux_x86_64/iris-widths
mkdir -p "$output"
printf '%s\n' 'width,model,seed,parameters,parameter_bytes,inference_bytes,validation_loss,validation_accuracy,training_peak_mib' > "$output/runs.csv"

for width in {16..1}; do
    cache="$output/width-$width"
    make -s -j4 PLATFORM=linux_x86_64 CACHE="$cache" \
        EXTRA_CPPFLAGS="-DNN_WIDTH=$width -DNN_DEPTH=4" build
    for seed in 42 43 44 45 46; do
        for model in forward recursive; do
            log="$output/w$width-$model-s$seed.csv"
            "$cache/release/recursive_nn" "--$model" --epochs 1000 \
                --batch 16 --lr 0.001 --seed "$seed" --validation-only > "$log"
            awk -F, -v w="$width" -v model="$model" -v seed="$seed" '
                $1 ~ /^(parameters|parameter_bytes|inference_model_workspace_bytes|validation_loss|validation_accuracy|training_peak_mib)$/ && NF == 2 { value[$1]=$2 }
                $1 ~ /^test_(loss|accuracy)$/ { exit 1 }
                END {
                    if (length(value) != 6) exit 1
                    print w "," model "," seed "," value["parameters"] "," value["parameter_bytes"] "," value["inference_model_workspace_bytes"] "," value["validation_loss"] "," value["validation_accuracy"] "," value["training_peak_mib"]
                }
            ' "$log" >> "$output/runs.csv"
        done
    done
    printf 'Width %s complete\n' "$width"
done
