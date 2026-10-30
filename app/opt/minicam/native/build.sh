#!/bin/sh
# Build libdevelop.so (Halide preview rendering) and libstreakprep.so
# (per-pixel work of the streak detector) on the board.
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
g++ -O2 -std=c++17 -I$inc streakprep_gen.cpp -o "$tmp/streakprep_gen" \
	-Wl,--whole-archive $lib/libHalide_GenGen19.a -Wl,--no-whole-archive \
	-lHalide19 -lpthread -ldl
# three pipelines, one shared Halide runtime
for g in streak_gray streak_bg streak_feat; do
	"$tmp/streakprep_gen" -g $g -o "$tmp" -e static_library,h target=host-no_runtime
done
"$tmp/streakprep_gen" -r halide_runtime -o "$tmp" target=host
g++ -O2 -std=c++17 -shared -fPIC -I$inc -I"$tmp" streakprep.cpp "$tmp/streak_gray.a" \
	"$tmp/streak_bg.a" "$tmp/streak_feat.a" "$tmp/halide_runtime.a" \
	-o libstreakprep.so -lpthread -ldl
rm -r "${tmp:?}"
echo built libdevelop.so libstreakprep.so
