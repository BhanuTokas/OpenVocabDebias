#!/bin/bash
# DISC's concept bank (224 concepts x 200 Stable Diffusion images), downloaded
# as the official concept_bank/download.py does: two Google Drive zips, texture
# and non-texture.  Run on the login node from the repo root (no GPU needed):
#
#   CONCEPT_BANK=/scratch/$USER/disc_concepts bash scripts/disc_concept_bank.sh
#
# The size is not stated anywhere; the script prints it after each download.
# Put it on /scratch, not on the shared /data disk.  The zips are deleted after
# unpacking.  Then pass the same CONCEPT_BANK to scripts/disc_discover.sh.
set -euo pipefail
: "${CONCEPT_BANK:?set CONCEPT_BANK to the folder for the concept images (e.g. /scratch/\$USER/disc_concepts)}"
export PATH="$HOME/.local/bin:$PATH"   # uv (uvx runs gdown without adding it to the project)
mkdir -p "$CONCEPT_BANK"
cd "$CONCEPT_BANK"
for pair in "texture 1EX0MP39xvUaYprCIReuTQWVZPj7xsops" \
            "exclude_texture 1h-9uS7kDjDZSbbZc90da3lzMjPpwLj_g"; do
    set -- $pair
    zip=synthetic_concepts_$1.zip
    if [ -f ".unpacked_$1" ]; then  # a rerun (e.g. after a Drive quota error) skips it
        echo "$1: already unpacked"
        continue
    fi
    if [ ! -f "$zip" ]; then
        # Drive answers "Too many users have viewed or downloaded this file
        # recently" for up to a day: rerun later, or download $2 in a browser
        # and put it here as $zip
        uvx gdown "$2" -O "$zip"
    fi
    du -h "$zip"
    unzip -q -n "$zip"
    touch ".unpacked_$1"
    rm -f "$zip"
done
echo "concept folders found: $(find . -maxdepth 3 -type d -name positives | wc -l)"
du -sh .
