#!/usr/bin/env bash
set -uo pipefail
SEMDIR="${AUTORESEARCH_SEM:-/tmp/autoresearch-sem}"
SLOTS="${AUTORESEARCH_SEM_SLOTS:-8}"
SIMCLI="${SIMCLI:-./target/release/sim-cli}"
[ -x "$SIMCLI" ] || SIMCLI="$(command -v sim-cli 2>/dev/null || echo "$SIMCLI")"

case "${1:-}" in
  run-to|step|watch|bench) : ;;
  *) exec "$SIMCLI" "$@" ;;
esac

mkdir -p "$SEMDIR" 2>/dev/null
HELD=""
release() { [ -n "$HELD" ] && rm -rf "$HELD" 2>/dev/null; HELD=""; }
trap release EXIT INT TERM

acquire() {
  local i pf p
  while :; do
    for i in $(seq 1 "$SLOTS"); do
      if mkdir "$SEMDIR/slot.$i" 2>/dev/null; then
        echo $$ > "$SEMDIR/slot.$i/pid"; HELD="$SEMDIR/slot.$i"; return 0
      fi
    done
    for i in $(seq 1 "$SLOTS"); do
      pf="$SEMDIR/slot.$i/pid"
      if [ -f "$pf" ]; then
        p="$(cat "$pf" 2>/dev/null)"
        if [ -n "$p" ] && ! kill -0 "$p" 2>/dev/null; then rm -rf "$SEMDIR/slot.$i" 2>/dev/null; fi
      fi
    done
    sleep $(( (RANDOM % 3) + 1 ))
  done
}

acquire
"$SIMCLI" "$@"; RC=$?
release
exit $RC
