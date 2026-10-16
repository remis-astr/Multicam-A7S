#!/bin/sh
# Build libdevelop.so (Halide preview rendering) on the board.
# Needs Debian libhalide19-dev. Without it, Multicam falls back to numpy.
set -e
cd "$(dirname "$0")"
inc=/usr/include/halide19
lib=/usr/lib/aarch64-linux-gnu
tmp=$(mktemp -d)
g++ -O2 -std=c++17 -I$inc develop_gen.cpp -o "$tmp/develop_gen" \
	-Wl,--whole-archive $lib/libHalide_GenGen19.a -Wl,--no-whole-archive \
	-lHalide19 -lpthread -ldl
"$tmp/develop_gen" -g develop_half -o "$tmp" -e static_library,h target=host
g++ -O2 -std=c++17 -shared -fPIC -I$inc -I"$tmp" develop.cpp "$tmp/develop_half.a" \
	-o libdevelop.so -lpthread -ldl
rm -r "${tmp:?}"
echo built libdevelop.so
