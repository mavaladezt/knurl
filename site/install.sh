#!/bin/sh
set -eu

fail() { printf '%s\n' "$*" >&2; exit 1; }
prefix=$HOME/.local/share/knurl
dry=no
modify=yes
upgrade=no
version=${KNURL_VERSION:-v0.2.0}
while [ "$#" -gt 0 ]; do
    case $1 in
        --dry-run) dry=yes ;;
        --no-modify-path) modify=no ;;
        --upgrade) upgrade=yes ;;
        --version) [ "$#" -ge 2 ] || fail 'Missing --version ref'
                   version=$2; shift ;;
        --version=*) version=${1#*=} ;;
        --prefix) [ "$#" -ge 2 ] || fail 'Missing --prefix directory'
                  prefix=$2; shift ;;
        --prefix=*) prefix=${1#*=} ;;
        *) fail "Unknown option: $1" ;;
    esac
    shift
done
case $prefix in
    /*) ;;
    *) fail 'Use an absolute --prefix directory' ;;
esac
case $prefix in
    *"'"*|*:*|*'
'*) fail 'Unsupported character in prefix' ;;
esac
[ -n "$version" ] || fail 'Empty --version'
case $version in
    -*) fail 'Unsupported character in --version' ;;
    *"'"*|*' '*|*'
'*) fail 'Unsupported character in --version' ;;
esac

platform=$(uname -s)-$(uname -m)
case $platform in
    Darwin-arm64) bytes=$(sysctl -n hw.memsize 2>/dev/null || echo 0)
                  mib=$((bytes / 1048576)) ;;
    Linux-x86_64|Linux-aarch64) mib=$(awk '/^MemTotal:/ {print int($2/1024)}' /proc/meminfo) ;;
    *) fail "Unsupported platform: $platform" ;;
esac

# Match knurl up: Linux tiers follow the largest GPU's memory, not system RAM.
vram=0
largest() {
    case $1 in ''|*[!0-9]*) return ;; esac
    if [ "$1" -gt "$vram" ]; then vram=$1; fi
}
case $platform in
    Linux-*)
        if command -v nvidia-smi >/dev/null 2>&1; then
            for value in $(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null || true); do
                largest "$value"
            done
        fi
        if [ "$vram" -eq 0 ]; then
            for file in /sys/class/drm/card*/device/mem_info_vram_total; do
                [ -r "$file" ] || continue
                value=$(cat "$file" 2>/dev/null || echo 0)
                case $value in ''|*[!0-9]*) continue ;; esac
                largest "$((value / 1048576))"
            done
        fi ;;
esac

nano='Knurl Nano (Qwen3.5-9B + 0.8B draft, ~6.6 GB download)'
bolt='Knurl Bolt (Gemma 4 26B-A4B, ~13.9 GB download)'
if [ "$vram" -ge 15360 ]; then
    echo "$platform · $vram MiB VRAM · suggested tier: $bolt"
elif [ "$vram" -gt 0 ]; then
    echo "$platform · $vram MiB VRAM · suggested tier: $nano"
elif [ "$mib" -eq 0 ]; then
    echo "$platform · RAM unavailable. Suggested tier: $nano"
elif [ "$platform" = Darwin-arm64 ] && [ "$mib" -ge 24576 ]; then
    echo "$platform · $mib MiB RAM · suggested tier: $bolt"
else
    echo "$platform · $mib MiB RAM · suggested tier: $nano"
    case $platform in Linux-*) echo 'No GPU memory detected. Use --tier bolt on 16+ GB GPUs.' ;; esac
    if [ "$mib" -lt 16384 ]; then echo 'Below recommended 16 GB RAM (Nano runs at 8K context on 8 GB GPUs/laptops).'; fi
fi
case $platform in
    Linux-*) command -v bwrap >/dev/null 2>&1 ||
        echo 'Sidekick checks and repairs on Linux require bubblewrap (e.g. sudo apt install bubblewrap). The /v1 endpoint does not.' ;;
esac
if ! command -v llama-server >/dev/null 2>&1; then
    echo 'Missing llama-server. Install llama.cpp (e.g. brew install llama.cpp on macOS) before live inference.'
fi

python=
for candidate in python3 python3.14 python3.13 python3.12 python3.11; do
    if "$candidate" -I -c 'import sys; sys.exit(sys.version_info < (3,11))' 2>/dev/null; then
        python=$candidate
        break
    fi
done
if [ -z "$python" ]; then
    if python3 -I -c 'import sys; sys.exit(sys.version_info < (3,10))' 2>/dev/null; then
        echo 'Python 3.10 detected. Knurl requires Python >=3.11 per pyproject.toml.'
    else
        echo 'Missing Python >=3.11. Install Python >=3.11 for Knurl.'
    fi
    [ "$dry" = yes ] || exit 1
    python=python3.11
fi

run() {
    if [ "$dry" = yes ]; then
        printf '  "%s"' "$@"
        printf '\n'
    else
        "$@"
    fi
}

# Check out just the CLI, release inventory, and verifiers. No model weights are downloaded here.
url=${KNURL_REPO_URL:-https://github.com/mavaladezt/knurl.git}
src=$prefix/src
marker=$src/.knurl-managed

need_clone=no
if [ ! -e "$src" ] && [ ! -L "$src" ]; then
    need_clone=yes
elif [ ! -x "$src/knurl" ] || [ ! -f "$src/cli/knurl_up.py" ] || [ "$upgrade" = yes ]; then
    need_clone=yes
elif [ -d "$src/.git" ] && [ "$(sed -n 2p "$marker" 2>/dev/null)" != "$version" ]; then
    need_clone=yes
fi
# Only the marker proves that this installer created src. A Git remote can belong to a user's own clone.
if [ "$need_clone" = yes ] && { [ -e "$src" ] || [ -L "$src" ]; } && { [ -L "$src" ] || [ ! -f "$marker" ]; }; then
    fail "Refusing to overwrite existing non-Knurl directory: $src (no .knurl-managed marker). Move it or choose another --prefix."
fi
if [ "$need_clone" = yes ] && ! git --version >/dev/null 2>&1; then
    [ "$dry" = yes ] || fail 'Missing git. Install git, then run this installer again.'
    echo 'Missing git. Install git before running this installer.'
fi

run mkdir -p "$prefix/bin"

tmp_stage=
prev_stage=
activated=no
# Until the new install passes its checks, any failure restores the previous one.
cleanup_stage() {
    if [ -n "$tmp_stage" ] && [ -d "$tmp_stage" ]; then rm -rf "$tmp_stage"; fi
    if [ "$activated" = yes ]; then rm -rf "$src"; fi
    if [ -n "$prev_stage" ] && [ -e "$prev_stage" ] && [ ! -e "$src" ]; then mv "$prev_stage" "$src"; fi
}
trap cleanup_stage EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

if [ "$need_clone" = yes ]; then
    staging=$prefix/.src.staging.$$
    if [ "$dry" = no ]; then tmp_stage=$staging; fi
    run git clone --depth 1 --branch "$version" --filter=blob:none --no-checkout "$url" "$staging"
    run git -C "$staging" checkout HEAD -- knurl cli verifier configs pyproject.toml
    if [ "$dry" = yes ]; then
        printf '  "mv" "%s" "%s"\n' "$staging" "$src"
    else
        [ -x "$staging/knurl" ] && [ -f "$staging/cli/knurl_up.py" ] ||
            fail "Incomplete Knurl CLI checkout at $staging"
        printf 'knurl-managed\n%s\n' "$version" > "$staging/.knurl-managed"
        if [ -e "$src" ]; then
            prev_stage=$prefix/.src.prev.$$
            mv "$src" "$prev_stage"
        fi
        mv "$staging" "$src" || fail "Failed to activate Knurl installation at $src"
        tmp_stage=
        activated=yes
    fi
fi

# Create the environment at its final path, which pip writes into its scripts.
run "$python" -m venv "$src/.venv"
run "$src/.venv/bin/python" -m pip install -q 'httpx>=0.27.0' 'pyyaml>=6.0.2' 'pytest>=8.3.0'

if [ "$dry" = yes ]; then
    echo "Check $src/knurl --version, up --help, doctor --help, and init --help"
else
    "$src/knurl" --version >/dev/null
    "$src/knurl" up --help >/dev/null
    "$src/knurl" doctor --help >/dev/null
    "$src/knurl" init --help >/dev/null
fi
activated=no
if [ -n "$prev_stage" ]; then
    rm -rf "$prev_stage"
    prev_stage=
fi

launcher=$prefix/bin/knurl
if [ -e "$launcher" ] && ! grep -Fxq '# Knurl CLI launcher' "$launcher"; then
    fail "Existing file: $launcher"
fi
if [ "$dry" = yes ]; then
    echo "Write executable $launcher pointing to $prefix/src/knurl"
else
    printf '%s\n' '#!/bin/sh' '# Knurl CLI launcher' "exec '$prefix/src/knurl' \"\$@\"" > "$launcher"
    chmod 755 "$launcher"
fi
case ${SHELL:-} in
    */zsh) profile=$HOME/.zshrc ;;
    */bash) case $platform in
        Darwin-*) profile=$HOME/.bash_profile ;;
        *) profile=$HOME/.bashrc ;;
    esac ;;
    *) profile=$HOME/.profile ;;
esac
line="export PATH='$prefix/bin':\$PATH"
case :$PATH: in
    *:"$prefix/bin":*) ;;
    *)
        if [ "$modify" = yes ] && ! grep -Fxq "$line" "$profile" 2>/dev/null; then
            if [ "$dry" = yes ]; then
                echo "Would append to $profile: $line"
            else
                printf '\n%s\n' "$line" >> "$profile"
                echo "Added $prefix/bin to PATH in $profile"
            fi
        fi
        echo "For this shell: $line"
        ;;
esac
if [ "$dry" = yes ]; then
    echo 'Next steps after installing:'
else
    echo "Installed Knurl CLI to $prefix (uninstall: rm -rf '$prefix')."
    echo 'Next steps (usable immediately in this shell):'
fi
printf '%s\n' \
    "$prefix/bin/knurl up --pull" \
    "$prefix/bin/knurl doctor --json" \
    "$prefix/bin/knurl verify --smoke --json"
if [ "$dry" = yes ]; then echo 'Preview complete. No changes made.'; fi
