#!/usr/bin/env bash
# Keep the recurrent parameter count fixed and vary the number of steps.
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export LC_ALL=C
output=.cache/linux_x86_64/iris-depths
mkdir -p "$output"
metrics=parameters,parameter_bytes,training_trace_bytes,inference_model_workspace_bytes
metrics+=,forward_macs,training_peak_mib,training_seconds,training_samples_per_second
metrics+=,inference_mean_us,inference_us,inference_samples_per_second
metrics+=,training_loss,training_accuracy,validation_loss,validation_accuracy

printf 'depth,seed,%s\n' "$metrics" > "$output/runs.csv"
for depth in 1 2 4 8 16 32 64; do
    cache="$output/depth-$depth"
    make -s -j4 PLATFORM=linux_x86_64 CACHE="$cache" \
        EXTRA_CPPFLAGS="-DNN_WIDTH=2 -DNN_DEPTH=$depth" build test

    for seed in 42 43 44 45 46; do
        log="$output/k$depth-recursive-s$seed.csv"
        "$cache/release/recursive_nn" --recursive --epochs 1000 \
            --batch 16 --lr 0.001 --seed "$seed" --validation-only > "$log"
        awk -F, -v depth="$depth" -v seed="$seed" -v names="$metrics" '
            NF == 2 { value[$1] = $2 }
            $1 ~ /^test_(loss|accuracy)$/ { invalid = 1 }
            END {
                if (invalid || value["parameters"] != 29) exit 1
                n = split(names, keys, ",")
                row = depth "," seed
                for (i = 1; i <= n; i++) {
                    if (!(keys[i] in value)) exit 1
                    row = row "," value[keys[i]]
                }
                print row
            }
        ' "$log" >> "$output/runs.csv"
    done
    printf 'Depth %s complete\n' "$depth"
done
