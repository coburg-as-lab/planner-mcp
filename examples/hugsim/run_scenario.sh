#!/bin/bash
# Run one HUGSIM scenario:  run_scenario.sh <scenario.yaml> <tag> [client flags...]
# Results: $HUGSIM_OUTPUTS/<tag>/<dataset>_uniad/<scene>_<mode>/. Needs one GPU.
set -eo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/site.env"
SCENARIO=$(realpath "$1")
TAG=$2
shift 2
export PLANNER_MCP_CLIENT_ARGS="$*"
DATASET=$(basename "$(dirname "$SCENARIO")")

# a copy of the dataset's base config with our output folder and client
CONFIGS=$HUGSIM_OUTPUTS/$TAG/configs
mkdir -p "$CONFIGS"
SOURCE=$HUGSIM_DIR/configs/sim/${DATASET}_base.yaml
PREFIX=$(basename "$(awk '/^output_dir:/ {print $2}' "$SOURCE")")
TEMPORARY=$(mktemp "$CONFIGS/$DATASET.XXXXXX")
sed -e "s#^output_dir:.*#output_dir: $HUGSIM_OUTPUTS/$TAG/$PREFIX#" \
    -e "s#^uniad_path:.*#uniad_path: $HERE/e2e.sh#" "$SOURCE" > "$TEMPORARY"
mv "$TEMPORARY" "$CONFIGS/${DATASET}_base.yaml"   # atomic: parallel runs share the file

export PATH=$HUGSIM_ENV/bin:$ZSH_DIR:$PATH CONDA_PREFIX=$HUGSIM_ENV CONDA_DEFAULT_ENV=HUGSIM CONDA_SHLVL=1
cd "$HUGSIM_DIR"
python "$HERE/run_closed_loop.py" \
    --scenario_path "$SCENARIO" \
    --base_path "$CONFIGS/${DATASET}_base.yaml" \
    --camera_path "configs/sim/${DATASET}_camera.yaml" \
    --kinematic_path configs/sim/kinematic.yaml \
    --ad uniad --ad_cuda 0
