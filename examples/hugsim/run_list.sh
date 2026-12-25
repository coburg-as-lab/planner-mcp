#!/bin/bash
# Run every CHUNKS-th scenario of a list, starting at INDEX:
#   run_list.sh <list> <CHUNKS> <INDEX>
# A line of the list: <scenario.yaml> TAB <tag> TAB <client flags>. Finished scenarios are skipped, so the
# same command resumes an interrupted run.
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/site.env"
mapfile -t RUNS < <(grep -v '^#' "$1" | grep .)
for ((i = $3; i < ${#RUNS[@]}; i += $2)); do
    IFS=$'\t' read -r SCENARIO TAG FLAGS <<< "${RUNS[$i]}"
    field() { awk -v key="$1:" '$1 == key {gsub(/["\x27]/, "", $2); print $2}' "$SCENARIO"; }
    DATASET=$(basename "$(dirname "$SCENARIO")")
    PREFIX=$(basename "$(awk '/^output_dir:/ {print $2}' "$HUGSIM_DIR/configs/sim/${DATASET}_base.yaml")")
    NAME=$(field scene_name)_$(field mode)
    OUT=$HUGSIM_OUTPUTS/$TAG
    RESULT=$OUT/${PREFIX}uniad/$NAME
    [ -s "$RESULT/eval.json" ] && continue
    mkdir -p "$OUT/logs" "$OUT/aborted"
    [ -d "$RESULT" ] && mv "$RESULT" "$OUT/aborted/${DATASET}__$NAME.$(date +%Y%m%d_%H%M%S)"
    START=$(date +%s)
    read -r -a ARGS <<< "$FLAGS"
    timeout --kill-after=60 "${SCENARIO_LIMIT:-560m}" \
        bash "$HERE/run_scenario.sh" "$SCENARIO" "$TAG" "${ARGS[@]}" > "$OUT/logs/${DATASET}__$NAME.log" 2>&1
    CODE=$?
    SECONDS_USED=$(($(date +%s) - START))
    if [ -s "$RESULT/eval.json" ]; then
        SCORE=$(grep -o '"hdscore": [0-9.]*' "$RESULT/eval.json" | cut -d' ' -f2)
        echo "ok: $DATASET $NAME, hdscore $SCORE, $SECONDS_USED s"
    else
        echo "FAILED: $DATASET $NAME, exit code $CODE, $SECONDS_USED s, log $OUT/logs/${DATASET}__$NAME.log"
    fi
    if [ -f "$RESULT/planner_mcp/ABORTED" ]; then
        echo "The agent gave up: $(cat "$RESULT/planner_mcp/ABORTED"). Stopping."
        break
    fi
done
