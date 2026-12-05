#!/bin/zsh
# abchain.sh TAG cfg:label [cfg:label ...]  - boot each config in turn (unless cfg is "-": keep what is serving) and run ab.sh.
tag=$1; shift
cd ~/q4speed; rm -f logs/abchain-$tag.done
for item in "$@"; do
  cfg=${item%%:*}; label=${item##*:}
  if [[ $cfg != "-" ]]; then ./boot.sh ~/q4speed/configs/$cfg.json $label || { echo "BOOT FAIL $label"; break; }; fi
  ./ab.sh $label
done > logs/abchain-$tag.log 2>&1
touch logs/abchain-$tag.done
