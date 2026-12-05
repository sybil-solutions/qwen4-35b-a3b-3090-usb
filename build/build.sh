#!/bin/zsh
# q4speed build (HOM-496): device fatbins in the strata-cuda container (own src/build mounted at the paths the
# ninja file names), then the macOS host objects + link.  build.sh [device|host|all]
set -e
Q=$HOME/q4speed; A=$HOME/qwen4-35b-a3b-exl3-acceptance
export LIMA_HOME=$HOME/.colima/_lima
what=${1:-all}
if [[ $what == device || $what == all ]]; then
  $HOME/.local/bin/limactl shell colima -- docker run --rm --name q4speed-device --user $(id -u) \
    -v $HOME:$HOME -v $Q/src:$A/runtime/strata-q4lite -v $Q/build:$A/strata-mac-exl3-q4lite \
    -v $Q/deps:$A/strata-linux-q4lite -w $A/strata-mac-exl3-q4lite strata-cuda:latest ninja -f device.ninja -j3
fi
if [[ $what == host || $what == all ]]; then
  export PATH="$HOME/tinygrad/.venv/bin:$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
  export SDK=/Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk
  cd $Q/build && ninja -f host.q4.ninja -j8
  shasum -a 256 $Q/build/strata
fi
