#!/bin/bash
# usage: MENTION=<mention phrase folder> bash run_negbio.sh
MENTION="${MENTION:?set MENTION to the mention phrase folder}"
cd ~/NegBio
MODEL=$HOME/.local/share/bllipparser
mkdir -p ~/negbio_out
ls ~/negbio_in/*.txt | split -l 200 - ~/negbio_out/chunk_
for c in ~/negbio_out/chunk_??; do
  out="$c.xml"
  if [ -s "$out" ]; then continue; fi
  start=$(date +%s)
  main_chexpert text --mention_phrases_dir="$MENTION" --bllip-model="$MODEL" --output="$out.tmp" $(cat "$c") > "$c.log" 2>&1 && mv "$out.tmp" "$out"
  echo "$(basename $c) finished in $(( $(date +%s) - start ))s"
done
echo ALL DONE
