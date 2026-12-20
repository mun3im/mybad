#!/usr/bin/env bash
# run_build.sh — MyBAD build driver (BUILD_PLAN.md). Runs the automatic stages
# and stops at the human ones with instructions.
#
#   ./run_build.sh queue-birds        Stage 4b  bird annotation queue (15k + reserve)
#   ./run_build.sh nonbird-meta       Stage 1b  non-bird XC metadata (needs XENO_API_KEY)
#   ./run_build.sh nonbird-download   Stage 3b  non-bird originals (idempotent: rerun freely until 2026-12-31)
#   ./run_build.sh birds-native       Stage 3b  replace 16 kHz bird clones with native originals (idempotent)
#   ./run_build.sh queue-nonbirds     Stage 4b  non-bird annotation queue
#   ./run_build.sh post               Stages 6-8, then draws the audit sample (Stage 9) and stops
#   ./run_build.sh audit-report       Stage 9   report + exclusions, then re-balances (Stage 8)
#   ./run_build.sh release <version>  Stage 10  release package
#   ./run_build.sh test               all tests
#
# Annotation (Stage 5) and listening (Stage 9) are human steps; the driver
# prints the exact command for each.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PLC="$ROOT/positive-label-curation"; BUILD="$ROOT/build"; ANN="$ROOT/annotation"
PY="${PYTHON:-python3}"
META="$($PY -c "import sys; sys.path.insert(0,'$PLC'); import config; print(config.METADATA_DIR)")"

echo "MyBAD build @ $(git -C "$ROOT" rev-parse --short HEAD)$( [ -n "$(git -C "$ROOT" status --porcelain)" ] && echo +dirty )"

case "${1:-help}" in
  queue-birds)      (cd "$PLC" && $PY Stage4b_build_annotation_queues.py --kind birds "${@:2}") ;;
  nonbird-meta)     (cd "$PLC" && $PY Stage1b_xc_fetch_nonbird_metadata.py "${@:2}") ;;
  nonbird-download) (cd "$PLC" && $PY Stage3b_download_originals.py "${@:2}") ;;
  birds-native)
    BIRDMETA="$META/Stage1out_xc_bird_metadata.csv"
    [ -f "$BIRDMETA" ] || BIRDMETA="$META/v0_import/Stage1out_xc_bird_metadata.csv"
    echo "bird metadata: $BIRDMETA"
    (cd "$PLC" && $PY Stage3b_download_originals.py --metadata "$BIRDMETA" --group-dir birds \
        --replace-nonnative --output-csv "$META/Stage3bout_birds_native.csv" "${@:2}") ;;
  queue-nonbirds)   (cd "$PLC" && $PY Stage4b_build_annotation_queues.py --kind nonbirds "${@:2}")
                    echo; echo "NEXT (human): annotate non-birds:"
                    echo "  $PY $ANN/StageA_pair_annotate_qt.py --list $META/queues/nonbirds_all.txt --annotator <id>" ;;
  post)
    $PY "$BUILD/stage6_extract_clips.py"
    $PY "$BUILD/stage7_split.py"
    $PY "$BUILD/stage8_balance.py"
    if [ -f "$META/Stage9_audit.csv" ]; then
      echo "Audit sample already exists: $META/Stage9_audit.csv (kept)."
    else
      $PY "$BUILD/stage9_audit.py" sample
    fi
    echo; echo "NEXT (human, second listener — blind audit):"
    echo "  $PY $BUILD/stage9_audit.py listen --auditor <id>"
    echo "then:  ./run_build.sh audit-report" ;;
  audit-report)
    $PY "$BUILD/stage9_audit.py" report
    $PY "$BUILD/stage8_balance.py" --exclude-clips "$META/Stage9_audit_exclusions.txt"
    echo; echo "NEXT:  ./run_build.sh release <version>" ;;
  release)          $PY "$BUILD/stage10_manifest.py" --version "${2:?version required, e.g. 0.1-phase0}" ;;
  test)
    (cd "$ANN" && $PY -m unittest test_pair_core && QT_QPA_PLATFORM=offscreen $PY test_pair_gui_smoke.py)
    (cd "$PLC" && $PY -m unittest test_stage3b)
    (cd "$BUILD" && $PY -m unittest test_build_stages -v) ;;
  *) sed -n '2,17p' "$0" ;;
esac
