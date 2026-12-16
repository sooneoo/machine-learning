#!/usr/bin/env bash
# Compare recurrent depths with a fixed or decreasing state width.
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export LC_ALL=C
depths=(1 2 4 8 16 32 64)
case "${1:-fixed}" in
    fixed)
        output=.cache/linux_x86_64/iris-depths
        widths=(2 2 2 2 2 2 2)
        columns=depth,seed
        ;;
    shrinking)
        output=.cache/linux_x86_64/iris-depth-width
        widths=(7 6 5 4 3 2 1)
        columns=depth,width,seed
        ;;
    *)
        printf 'Usage: %s [fixed|shrinking]\n' "$0" >&2
        exit 1
        ;;
esac
mkdir -p "$output"
metrics=parameters,parameter_bytes,training_trace_bytes,inference_model_workspace_bytes
metrics+=,forward_macs,training_peak_mib,training_seconds,training_samples_per_second
metrics+=,inference_mean_us,inference_us,inference_samples_per_second
metrics+=,training_loss,training_accuracy,validation_loss,validation_accuracy

printf '%s,%s\n' "$columns" "$metrics" > "$output/runs.csv"
for index in "${!depths[@]}"; do
    depth=${depths[index]}
    width=${widths[index]}
    parameters=$((2 * width * width + 9 * width + 3))
    cache="$output/depth-$depth"
    make -s -j4 PLATFORM=linux_x86_64 CACHE="$cache" \
        EXTRA_CPPFLAGS="-DNN_WIDTH=$width -DNN_DEPTH=$depth" build test

    for seed in 42 43 44 45 46; do
        coordinates="$depth,$seed"
        label="k$depth"
        if [[ "$columns" == depth,width,seed ]]; then
            coordinates="$depth,$width,$seed"
            label="k$depth-w$width"
        fi
        log="$output/$label-recursive-s$seed.csv"
        "$cache/release/recursive_nn" --recursive --epochs 1000 \
            --batch 16 --lr 0.001 --seed "$seed" --validation-only > "$log"
        awk -F, -v coordinates="$coordinates" -v parameters="$parameters" \
            -v names="$metrics" '
            NF == 2 { value[$1] = $2 }
            $1 ~ /^test_(loss|accuracy)$/ { invalid = 1 }
            END {
                if (invalid || value["parameters"] != parameters) exit 1
                n = split(names, keys, ",")
                row = coordinates
                for (i = 1; i <= n; i++) {
                    if (!(keys[i] in value)) exit 1
                    row = row "," value[keys[i]]
                }
                print row
            }
        ' "$log" >> "$output/runs.csv"
    done
    printf 'Depth %s, width %s complete\n' "$depth" "$width"
done
