#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

if [[ $# -ne 2 ]]; then
    echo "Usage: $0 Python-3.12.13.tgz OUTPUT_DIR" >&2
    exit 2
fi

archive=$(realpath -- "$1")
mkdir -p -- "$2"
output_dir=$(realpath -- "$2")
python_version=3.12.13
python_prefix=/usr/local/python${python_version}
library=libpython3.12.so.1.0
source_sha256=0816c4761c97ecdb3f50a3924de0a93fd78cb63ee8e6c04201ddfaedca500b0b
printf '%s  %s\n' "$source_sha256" "$archive" | sha256sum --check

build_dir=$(mktemp -d "$output_dir/.cpython-pgo.XXXXXX")
trap 'rm -rf -- "$build_dir"' EXIT
tar -xzf "$archive" -C "$build_dir"
cd "$build_dir/Python-${python_version}"
./configure --prefix="$python_prefix" --enable-shared --enable-optimizations --with-lto \
    LDFLAGS="-Wl,-rpath,$python_prefix/lib"
make -j"${PGO_BUILD_JOBS:-8}" profile-opt
LD_LIBRARY_PATH="$PWD" ./python -c 'import sys; assert sys.version_info[:3] == (3, 12, 13)'
mv -T -- "$library" "$output_dir/$library"
sha256sum -- "$output_dir/$library"
