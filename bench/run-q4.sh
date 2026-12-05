#!/bin/zsh
# q4speed launch wrapper (HOM-496): tinygrad NV backend + tgcu shim, own shim copy, shared data read-only.
source ~/.chestnut_env
SITE=$($HOME/tinygrad/.venv/bin/python -c "import site; print(site.getsitepackages()[0])")
export DEV=NV:PTX PYTHONPATH=$HOME/q4speed/shim:$HOME/shim:$HOME/tg-strata:$SITE PYTHONNOUSERSITE=1
exec ${Q4_BIN:?"Q4_BIN must name the engine executable"} "$@"
