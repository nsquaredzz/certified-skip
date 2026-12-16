#!/usr/bin/env bash
# Extra evidence for the paper, run on your own computer (Apple MPS, CUDA or CPU; the model code picks the device).
# From the repository root:   bash desktop/run_extra_evidence.sh [smoke|tokens|davis|all]
# Each stage skips itself if its output file already exists, so you can stop and restart. Delete the file to redo.
set -euo pipefail
cd "$(dirname "$0")/.."
STAGE="${1:-all}"

setup() {
  [ -d .venv ] || python3 -m venv .venv
  # shellcheck disable=SC1091
  source .venv/bin/activate
  pip -q install -r requirements-e2e.txt || { echo "pinned versions failed; installing unpinned"; pip -q install -r requirements.txt torch torchvision transformers accelerate qwen-vl-utils; }
  python scripts/fetch_data.py all
  python scripts/fetch_data.py all --verify
}
run() {  # run <output-json> <command...>
  local out="$1"; shift
  if [ -f "$out" ]; then echo "skip (exists): $out"; else echo ">>> $*"; "$@"; fi
}
smoke()  { run out/token_reuse_smoke.json python scripts/token_reuse.py --clips hall --frames 3 --context ring --out out/token_reuse_smoke; cat out/token_reuse_smoke.txt | head -40; }
tokens() {
  run out/token_reuse_ring.json  python scripts/token_reuse.py --clips hall,lobby,virat --frames 15 --context ring --trials 0  --out out/token_reuse_ring
  run out/token_reuse_none.json  python scripts/token_reuse.py --clips hall,lobby,virat --frames 15 --context none --trials 0  --out out/token_reuse_none
  run out/token_reuse_fade.json  python scripts/token_reuse.py --clips hall,lobby,virat --frames 15 --context ring --trials 12 --out out/token_reuse_fade
}
davis() {
  if [ ! -d data/davis/DAVIS ]; then
    mkdir -p data/davis
    curl -L -o data/davis/davis.zip https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-trainval-480p.zip
    (cd data/davis && unzip -q -o davis.zip)
  fi
  run out/moving_davis_rebuild.json python scripts/moving_bench.py davis --root data/davis/DAVIS --strict --out out/moving_davis_rebuild
}

setup
case "$STAGE" in
  smoke) smoke;; tokens) smoke; tokens;; davis) davis;; all) smoke; tokens; davis;;
  *) echo "usage: $0 [smoke|tokens|davis|all]"; exit 2;;
esac
echo "Done. New files: out/token_reuse_*  out/moving_davis_rebuild*"
