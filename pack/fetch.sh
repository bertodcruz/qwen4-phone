#!/usr/bin/env bash
# Download the model pack and check every file's sha256 against pack/manifest.json.
# usage: pack/fetch.sh DEST_DIR      (set HF_TOKEN while the pack repo is private)
set -eu
cd "$(dirname "$0")/.."; DEST=$1; mkdir -p "$DEST"
URL=$(python3 -c "import json;print(json.load(open('pack/manifest.json'))['url'])")
python3 -c "import json;[print(x['sha256'],x['name']) for x in json.load(open('pack/manifest.json'))['sha256']]" > "$DEST/SHA256SUMS"
while read -r sum name; do
  [ -f "$DEST/$name" ] && echo "$sum  $DEST/$name" | sha256sum -c --quiet 2>/dev/null && { echo "ok   $name"; continue; }
  echo "get  $name"; curl -L -C - --fail ${HF_TOKEN:+-H "Authorization: Bearer $HF_TOKEN"} -o "$DEST/$name" "$URL/$name"
done < "$DEST/SHA256SUMS"
cd "$DEST" && sed 's/ /  /' SHA256SUMS | sha256sum -c
