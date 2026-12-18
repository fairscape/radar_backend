#!/bin/bash
# run a pipeline command with the test environment: ./run.sh cli day 2026-12-11 | ./run.sh tests.test_module1
cd /bigtemp/nkw3mr/radar_deployment/noenv_cwd || exit 1
export PYTHONPATH="$(cd "$(dirname "$0")/.." && pwd)" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 TMPDIR=/bigtemp/nkw3mr/radar_deployment/tmp
if [[ "$1" == tests.* ]]; then
  export PIPELINE_DATA=/bigtemp/nkw3mr/radar_deployment/tmp/pipeline_t1; rm -rf "$PIPELINE_DATA"; mkdir -p "$PIPELINE_DATA"
fi
m="$1"; shift
exec /bigtemp/nkw3mr/radar_deployment/conda_env312/bin/python -m "pipeline.$m" "$@"
