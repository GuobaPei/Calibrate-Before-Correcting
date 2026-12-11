#!/usr/bin/env bash
# Fetch the compared backbones at the commits we trained from, apply our patches,
# and link the benchmark folders into each checkout.
#
#   bash baselines/setup.sh        # -> third_party/<name>
#
# The patches add the composed-protocol data path and the training scripts we ran;
# baselines/README.md lists the few changes they make to network code. UTAL, for the
# UTAL control, is used unmodified: baselines/utal/ imports it.
set -euo pipefail
TOP=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$TOP/third_party"

fetch() {  # name url commit [patch]
  local d=$TOP/third_party/$1
  [ -d "$d/.git" ] || git clone -q "$2" "$d"
  git -C "$d" checkout -q "$3"
  if [ -n "${4:-}" ]; then
    local p=$TOP/baselines/patches/$4
    # A patch that reverses cleanly is already in place (a re-run); otherwise apply it, stopping on conflicts.
    git -C "$d" apply --reverse --check "$p" 2>/dev/null || git -C "$d" apply --whitespace=nowarn "$p"
  fi
  mkdir -p "$d/data"
  for b in cave_x4 cave_x8 Harvard_x4 Harvard_x8; do ln -sfn "$TOP/data/$b" "$d/data/$b"; done
  echo "$1 @ ${3:0:8}: ready"
}

fetch Efficient-MIF https://github.com/294coder/Efficient-MIF.git                       134434abbabc894da07a3e10841729c668b0290a efficient-mif.diff
fetch KNLNet        https://github.com/Evangelion09/KNLNet.git                         b1ed73bd89ddeeab981e7bbb3405fd158c939ab7 knlnet.diff
fetch OTIAS         https://github.com/shangqideng/OTIAS.git                           d4c2014a8af76cb7ee9fb2ce3a92267776f885ec otias.diff
fetch SpecSolver    https://github.com/weili419/SpecSolver.git                         00d1cb276a211064c9dce9d0ab0f4e86a8f708a0 specsolver.diff
fetch S3O           https://github.com/GuobaPei/Selective-Spatial-Spectral-Operator.git 381ff6f626a3a34d4d4fb74c745d4bd98c0e4859 s3o.diff
fetch UAL           https://github.com/JiangtaoNie/UAL.git                             1b4fd2934ac4bc87bb67c47ad212cf725d587174
