#!/usr/bin/env bash
# Set up the third-party forecasting code for T-ML-11 (calendar edges on ETTh1/ETTm1):
#   third_party/Time-Series-Library @ 4e938a1767106324dd753b2a44832bf870a0252e
#   third_party/TimeKAN             @ 3a7c366a9e8547fd8840c5d27f25ee3e30615e33
# and apply experiments/forecasting-calendar-edges/patches/ (see patches/README.md). tslib-calendar-kan.patch
# creates models/CalendarKAN.py in the TSLib checkout. Idempotent: an existing checkout at the pinned
# commit with the patches already applied is left as is; a checkout with other local changes stops it.
#
#   bash tools/setup_tslib.sh                  # clone from GitHub (network)
#   TSLIB_URL=/path/to/clone TIMEKAN_URL=/path/to/clone bash tools/setup_tslib.sh   # offline / mirror
#
# Datasets are not downloaded: put ETTh1.csv and ETTm1.csv into
# third_party/Time-Series-Library/dataset/ETT-small/ (TimeKAN reads them through a symlink made here);
# when present, their sha256 are checked against experiments/DATA-MANIFEST.sha256.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TP="$ROOT/third_party"
PATCHES="$ROOT/experiments/forecasting-calendar-edges/patches"
TSLIB_URL="${TSLIB_URL:-https://github.com/thuml/Time-Series-Library}"
TIMEKAN_URL="${TIMEKAN_URL:-https://github.com/huangst21/TimeKAN}"
TSLIB_COMMIT=4e938a1767106324dd753b2a44832bf870a0252e
TIMEKAN_COMMIT=3a7c366a9e8547fd8840c5d27f25ee3e30615e33

die() { echo "setup_tslib: $*" >&2; exit 1; }

# checkout DIR URL COMMIT PATCH...
checkout() {
  local dir=$1 url=$2 commit=$3; shift 3
  if [[ ! -d "$dir/.git" ]]; then
    git clone -q "$url" "$dir" || die "git clone $url failed"
  fi
  if [[ "$(git -C "$dir" rev-parse HEAD)" != "$commit" ]]; then
    [[ -z "$(git -C "$dir" status --porcelain --untracked-files=no)" ]] \
      || die "$dir has local changes and is not at $commit; move it away and rerun"
    git -C "$dir" -c advice.detachedHead=false checkout -q "$commit" || die "checkout $commit in $dir failed"
  fi
  local p f files=()
  for p in "$@"; do
    while read -r _ _ f; do files+=("$f"); done < <(git -C "$dir" apply --numstat "$PATCHES/$p.patch")
  done
  if [[ -z "$(git -C "$dir" status --porcelain --untracked-files=no)" ]] && ! any_exists "$dir" "${files[@]}"; then
    for p in "$@"; do git -C "$dir" apply "$PATCHES/$p.patch" || die "$p.patch does not apply to $dir"; done
    echo "$dir: at ${commit:0:7}, applied: $*"
    return 0
  fi
  # not pristine: accept only if it equals the pinned commit + the patches (built in a scratch worktree)
  local tmp; tmp="$(mktemp -d)/ref"
  git -C "$dir" worktree add -q --detach "$tmp" "$commit" || die "scratch worktree in $dir failed"
  for p in "$@"; do git -C "$tmp" apply "$PATCHES/$p.patch" || { cleanup "$dir" "$tmp"; die "$p.patch does not apply"; }; done
  local ok=1
  for f in "${files[@]}"; do cmp -s "$tmp/$f" "$dir/$f" || { echo "differs: $dir/$f" >&2; ok=0; }; done
  for f in $(git -C "$dir" diff --name-only); do
    [[ " ${files[*]} " == *" $f "* ]] || { echo "unexpected change: $dir/$f" >&2; ok=0; }
  done
  cleanup "$dir" "$tmp"
  (( ok )) || die "$dir has local changes other than the patches ($*); reset the checkout and rerun"
  echo "$dir: at ${commit:0:7}, patches already applied"
}

any_exists() {   # DIR FILE... : true if some FILE is an untracked file that the patches would create
  local d=$1 f; shift
  for f in "$@"; do
    [[ -e "$d/$f" ]] && ! git -C "$d" ls-files --error-unmatch -- "$f" >/dev/null 2>&1 && return 0
  done
  return 1
}

cleanup() { git -C "$1" worktree remove --force "$2" >/dev/null 2>&1 || true; rm -rf "$(dirname "$2")"; }

[[ -d "$PATCHES" ]] || die "patch directory $PATCHES not found"
mkdir -p "$TP"
checkout "$TP/Time-Series-Library" "$TSLIB_URL" "$TSLIB_COMMIT" tslib-seed tslib-calendar-kan tslib-instrument
checkout "$TP/TimeKAN" "$TIMEKAN_URL" "$TIMEKAN_COMMIT" timekan-seed-droplast
[[ -f "$TP/Time-Series-Library/models/CalendarKAN.py" ]] || die "models/CalendarKAN.py missing after patching"

# TimeKAN reads ./dataset/ETT-small/ relative to its checkout: share the TSLib copy
DS="$TP/Time-Series-Library/dataset/ETT-small"
mkdir -p "$DS" "$TP/TimeKAN/dataset"
[[ -e "$TP/TimeKAN/dataset/ETT-small" ]] || ln -s ../../Time-Series-Library/dataset/ETT-small "$TP/TimeKAN/dataset/ETT-small"
for f in ETTh1.csv ETTm1.csv; do
  if [[ ! -f "$DS/$f" ]]; then
    echo "note: $DS/$f is missing; place the ETT-small data there before running T-ML-11"
    continue
  fi
  # sha256 of the files used by the published runs (experiments/DATA-MANIFEST.sha256)
  want=$(awk -v f="third_party/Time-Series-Library/dataset/ETT-small/$f" '$2 == f {print $1}' \
         "$ROOT/experiments/DATA-MANIFEST.sha256" 2>/dev/null || true)
  [[ -n "$want" ]] || { echo "note: no checksum for $f in experiments/DATA-MANIFEST.sha256"; continue; }
  have=$(shasum -a 256 "$DS/$f" 2>/dev/null | awk '{print $1}' || sha256sum "$DS/$f" | awk '{print $1}')
  [[ "$have" == "$want" ]] || die "$DS/$f: sha256 $have differs from the published runs ($want)"
  echo "$f: sha256 matches the published runs"
done
echo "done. Python packages for the forecasting runs: pip install -r requirements-tslib.txt"
