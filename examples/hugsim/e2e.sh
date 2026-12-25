#!/usr/bin/env zsh
# HUGSIM starts this as: zsh e2e.sh <GPU index> <output folder>
source ${0:A:h}/site.env
unset PYTHONHOME CONDA_PREFIX CONDA_DEFAULT_ENV PIXI_PROJECT_ROOT PIXI_ENVIRONMENT_NAME
export PYTHONPATH=$UNIAD_PYTHONPATH PYTHONDONTWRITEBYTECODE=1
if [[ -n "$CUDA_VISIBLE_DEVICES" ]]; then
    devices=(${(s:,:)CUDA_VISIBLE_DEVICES})
    export CUDA_VISIBLE_DEVICES=${devices[$(( $1 + 1 ))]}
else
    export CUDA_VISIBLE_DEVICES=$1
fi
exec $UNIAD_PYTHON -u ${0:A:h}/client.py --output "$2" ${=PLANNER_MCP_CLIENT_ARGS}
