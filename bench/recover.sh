#!/bin/zsh
# recover.sh: PCIe power cycle + USB drain of the Chestnut bridge, then a GPU smoke test (run only with no engine up)
source ~/.chestnut_env
pgrep -f "build/strata|bin-.*/strata" >/dev/null && { echo "engine running - not cycling"; exit 1; }
~/tinygrad/.venv/bin/python ~/shim/pcie_cycle.py 2>&1 | tail -1
~/tinygrad/.venv/bin/python ~/shim/usb_drain.py 2>&1 | tail -1
SITE=$(~/tinygrad/.venv/bin/python -c "import site; print(site.getsitepackages()[0])")
DEV=NV:PTX PYTHONPATH=$HOME/q4speed/shim:$HOME/shim:$HOME/tg-strata:$SITE PYTHONNOUSERSITE=1 perl -e "alarm 120; exec @ARGV" ~/tinygrad/.venv/bin/python ~/q4speed/smoke.py 2>&1 | tail -2
