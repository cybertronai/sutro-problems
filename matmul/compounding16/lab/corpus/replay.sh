#!/usr/bin/env bash
# Run from the repository root against an archive with the saved parents.
set -euo pipefail
folder=$(dirname "$0")
binary=${CORPUS_BIN:-$folder/../target/release/corpus}
if (( $# == 0 )); then set -- extra11 head12 tail12 wide14 full10; fi

run_corpus_case() {
    local group=$1
    shift
    "$binary" --jobs 1 --parents "@$folder/$group.parents" "$@"
}
replay_corpus_group() {
    case "$1" in
        full10)
            for batch in 0 16800; do
                local limit=16800
                if ((batch)); then limit=1700000; fi
                run_corpus_case full10 --width 10 --rank shape --seed 1293257 --beam 240 --alias 4 --offset "$batch" --limit "$limit"
            done ;;
        extra11)
            run_corpus_case extra11 --width 11 --rank spread --beam 300 --alias 7 --seed 1636846 --delay 2 --sums 2 --raw 1 --span 8 --limit 230000 ;;
        head12)
            run_corpus_case ends12 --width 12 --last 768 --beam 360 --alias 6 --seed 1296157 --limit 275000 ;;
        tail12)
            run_corpus_case ends12 --width 12 --first 3328 --beam 360 --alias 6 --seed 1296157 --limit 275000 ;;
        wide14)
            run_corpus_case wide14 --width 14 --rank reuse --beam 480 --alias 8 --seed 1527053 --limit 155000 ;;
        *)
            printf 'Unknown corpus %s\n' "$1" >&2
            return 2 ;;
    esac
}
for study in "$@"; do
    replay_corpus_group "$study" | jq -se --slurpfile saved "$folder/$study.json" \
      'map(del(.seconds)) == $saved[0]' >/dev/null
    printf 'Verified %s\n' "$study"
done
