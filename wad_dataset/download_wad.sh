#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

DATA_URL="https://sprproxy-1258344707.cos.ap-shanghai.myqcloud.com/seraphyuan/ilabel/blind_vlm/wad_dataset.tar"
ARCHIVE_NAME="wad_dataset.tar"

if ! command -v tar >/dev/null 2>&1; then
    echo "Install tar before downloading WAD." >&2
    exit 1
fi

echo "Downloading WAD (129 GB)..."
if command -v wget >/dev/null 2>&1; then
    wget --continue --output-document="$ARCHIVE_NAME" "$DATA_URL"
elif command -v curl >/dev/null 2>&1; then
    curl --fail --location --continue-at - --output "$ARCHIVE_NAME" "$DATA_URL"
else
    echo "Install wget or curl before downloading WAD." >&2
    exit 1
fi

echo "Extracting WAD into $PWD ..."
tar -xzf "$ARCHIVE_NAME"
rm -f -- "$ARCHIVE_NAME"
echo "WAD is ready in $PWD."
