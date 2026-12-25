#!/usr/bin/env bash
# Trains the network on this computer, in the background.
#
#   ./train.sh              10 hours
#   ./train.sh 8            8 hours
#   ./train.sh 8 second     8 hours, with the results in runs/second instead of runs/night
#
# More options can follow. This shows them: .tools/venv/bin/python -m trix.train --help
#
# The first start takes a few minutes, because it fetches everything it needs into .tools: Python,
# Rust and JAX, about 6 GB. Run the same command again to go on after a stop.
set -euo pipefail
cd "$(dirname "$0")"
hours=${1:-10}
folder=runs/${2:-night}
shift $(($# < 2 ? $# : 2))
log=$folder/log.txt
tools=$PWD/.tools
python=$tools/venv/bin/python
mkdir -p "$folder" "$tools"

if [ -f "$folder/pid" ] && kill -0 "$(cat "$folder/pid")" 2>/dev/null; then
    echo "It is already running. Follow it with: tail -f $log"
    exit 1
fi
if ! command -v cc >/dev/null; then
    echo "A C compiler is missing. On Ubuntu: sudo apt install build-essential"
    exit 1
fi

fetch() { curl --fail --silent --show-error --location --retry 3 "$1"; }
machine=$(uname -m)
export UV_CACHE_DIR=$tools/cache UV_PYTHON_INSTALL_DIR=$tools/python
export CARGO_HOME=$tools/cargo RUSTUP_HOME=$tools/rustup
export PATH=$tools:$CARGO_HOME/bin:$PATH
if [ ! -x "$tools/uv" ]; then
    echo "Fetching uv, which brings Python ..."
    fetch "https://github.com/astral-sh/uv/releases/latest/download/uv-$machine-unknown-linux-musl.tar.gz" |
        tar --extract --gzip --strip-components=1 --directory "$tools"
fi
if [ ! -x "$CARGO_HOME/bin/cargo" ]; then
    echo "Fetching Rust ..."
    fetch "https://static.rust-lang.org/rustup/dist/$machine-unknown-linux-gnu/rustup-init" >"$tools/rustup-init"
    chmod +x "$tools/rustup-init"
    "$tools/rustup-init" -y --quiet --profile minimal --no-modify-path >/dev/null
fi

# JAX for the graphics card. The newer kind needs a driver from version 580 on.
driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -n 1 | cut -d . -f 1) || true
if [ "${driver:-0}" -ge 580 ]; then
    jax="jax[cuda13]"
elif [ "${driver:-0}" -ge 525 ]; then
    jax="jax[cuda12]"
else
    jax=jax
    echo "No Nvidia card with a driver from version 525 on. The processor has to do everything."
fi
echo "Building the engine and installing $jax ..."
[ -x "$python" ] || uv venv --quiet --python 3.13 "$tools/venv"
RUSTFLAGS="-C target-cpu=native" uv pip install --quiet --python "$python" --reinstall-package trix . "$jax>=0.12,<0.13"

if [ "$jax" != jax ]; then
    # The card that is least in use. One is enough: it is the processor that takes the time.
    card=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | sort -t , -k 2 -n | head -n 1 | cut -d , -f 1)
    export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-$card}
    export JAX_PLATFORMS=cuda # rather stop than learn on the processor
    unset LD_LIBRARY_PATH # other CUDA versions would get in the way
    if ! error=$("$python" -c "import jax; jax.numpy.ones(9).sum()" 2>&1); then
        echo "$error"
        echo
        echo "JAX cannot use graphics card $CUDA_VISIBLE_DEVICES. The lines above should say why."
        exit 1
    fi
fi

# After a crash, it goes on from what was saved. That could happen when someone else takes all the
# memory of the card.
keep_going='
    for _ in $(seq 20); do
        "$@" && exit
        [ -f "$0" ] || exit 1 # it did not even get going
        echo "It has crashed. It goes on in a minute from what was saved."
        sleep 60
    done'
seen=$(wc -l 2>/dev/null <"$log" || echo 0)
nohup setsid bash -c "$keep_going" "$folder/state.npz" \
    "$python" -m trix.train "$folder" --hours "$hours" "$@" >>"$log" 2>&1 </dev/null &
echo $! >"$folder/pid"

echo "Started. Soon it says here how the learning goes:"
for _ in $(seq 180); do
    sleep 1
    if [ "$(wc -l <"$log")" -ge $((seen + 2)) ] || ! kill -0 "$(cat "$folder/pid")" 2>/dev/null; then
        break
    fi
done
tail -n +$((seen + 1)) "$log"
if ! kill -0 "$(cat "$folder/pid")" 2>/dev/null; then
    echo "It has stopped. The lines above should say why."
    exit 1
fi
echo
echo "It goes on when you log out. In the end, the network is in $folder/network.trix"
echo "Follow it:  tail -f $log"
echo "Stop it:    kill -- -$(cat "$folder/pid")"
