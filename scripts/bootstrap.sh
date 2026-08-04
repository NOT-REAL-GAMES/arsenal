#!/usr/bin/env sh
set -eu

version='2026.14.1'
archive_name="slang-${version}-linux-x86_64-glibc-2.28.zip"
expected_hash='9319f6b6f62eb98300e8d4f6a45ecc71431e83b7b990cdd4f4fde8cd47ae9444'
script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
repository_root=$(dirname "$script_dir")
tool_root="$repository_root/.cache/tools"
archive="$tool_root/$archive_name"
destination="$tool_root/slang"
url="https://github.com/shader-slang/slang/releases/download/v${version}/${archive_name}"

mkdir -p "$tool_root"
if [ ! -f "$archive" ]; then
    echo "Downloading Slang $version..."
    curl -L --fail --retry 3 --output "$archive" "$url"
fi

actual_hash=$(sha256sum "$archive" | cut -d ' ' -f 1)
if [ "$actual_hash" != "$expected_hash" ]; then
    echo "Slang archive checksum mismatch: $actual_hash" >&2
    exit 1
fi

if [ ! -x "$destination/bin/slangc" ]; then
    mkdir -p "$destination"
    unzip -q -o "$archive" -d "$destination"
fi

echo "Slang ready at $destination/bin/slangc"
echo 'CMake will build the matching pinned SPIR-V validator.'
