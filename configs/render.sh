#!/bin/sh
# render.sh NAME [ROOT] [DATA]: configs/NAME.json.tmpl -> ROOT/configs/NAME.json
#   ROOT = the working directory on the Mac (default ~/q4speed), DATA = where the runtime pack lives (default ROOT/data)
set -e
name=${1:?config name, e.g. best-config}; root=${2:-$HOME/q4speed}; data=${3:-$root/data}
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$root/configs" "$root/logs"
sed -e "s|@DATA@|$data|g" -e "s|@ROOT@|$root|g" -e "s|@HOME@|$HOME|g" "$here/$name.json.tmpl" > "$root/configs/$name.json"
echo "$root/configs/$name.json"
