#!/usr/bin/env bash
# Trains the networks on this computer, in the background.
#
#   ./train.sh              10 hours
#   ./train.sh 8            8 hours
#   ./train.sh 8 second     8 hours, with the results in runs/second instead of runs/night
#
# Run the same command again to go on after a stop. bots/src/bin/train.rs has more options, which
# can follow, such as --threads 20.
set -euo pipefail
cd "$(dirname "$0")"
hours=${1:-10}
folder=runs/${2:-night}
shift $(($# < 2 ? $# : 2))
log=$folder/log.txt
mkdir -p "$folder"

running() { kill -0 "$(cat "$folder/pid")" 2>/dev/null; }
if [ -f "$folder/pid" ] && running; then
    echo "It is already running. Follow it with: tail -f $log"
    exit 1
fi
if ! command -v cc >/dev/null; then
    echo "A C compiler is missing. On Ubuntu: sudo apt install build-essential"
    exit 1
fi

# Its own Rust, so that it does not matter which one is installed.
export CARGO_HOME=$PWD/.tools/cargo RUSTUP_HOME=$PWD/.tools/rustup
if [ ! -x "$CARGO_HOME/bin/cargo" ]; then
    echo "Fetching Rust ..."
    mkdir -p .tools
    curl --fail --silent --show-error --location --retry 3 --output .tools/rustup-init \
        "https://static.rust-lang.org/rustup/dist/$(uname -m)-unknown-linux-gnu/rustup-init"
    chmod +x .tools/rustup-init
    .tools/rustup-init -y --quiet --profile minimal --no-modify-path >/dev/null
fi
echo "Building ..."
RUSTFLAGS="-C target-cpu=native" "$CARGO_HOME/bin/cargo" build --release --quiet

# After a crash, it goes on from what was saved. Other programs on this computer come first.
keep_going='
    for _ in $(seq 20); do
        nice "$@"
        result=$?
        [ $result -gt 2 ] || exit $result # finished, or it could not start
        echo "It has crashed. It goes on in a minute from what was saved."
        sleep 60
    done'
nohup setsid bash -c "$keep_going" train target/release/train "$folder" --hours "$hours" "$@" \
    >>"$log" 2>&1 </dev/null &
echo $! >"$folder/pid"
sleep 5
if ! running; then
    tail -n 10 "$log"
    echo "It has stopped. The lines above should say why."
    exit 1
fi
cat <<END
Started. It goes on when you log out. In the end, the networks are in $folder/network.trix
Follow it:   tail -f $log
See graphs:  ./graphs.py
Stop it:     kill -- -$(cat "$folder/pid")
END
