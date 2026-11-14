#!/bin/sh
# Build the plate-solving service (Rust, Skyshot Solver pinned in Cargo.toml)
# on the board, as radxa (Rust in ~/.cargo, installed with rustup). The first
# build downloads the dependencies (network needed) and takes a few minutes;
# later builds are skipped when the binary is newer than the sources.
set -e
cd "$(dirname "$0")"
cargo="$HOME/.cargo/bin/cargo"
[ -x "$cargo" ] || { echo "Rust absent (~/.cargo) : service de plate solving non construit"; exit 0; }
if [ -x minicam-platesolve ] && [ -z "$(find src Cargo.toml Cargo.lock -newer minicam-platesolve)" ]; then
	echo "minicam-platesolve à jour"
	exit 0
fi
# rustc needs up to ~1.5 GB: install.sh runs this script in a memory-capped unit
PATH="$HOME/.cargo/bin:$PATH" "$cargo" build --release --locked -j4
cp target/release/minicam-platesolve minicam-platesolve.new
mv minicam-platesolve.new minicam-platesolve
echo built minicam-platesolve
