#!/bin/bash

cd "$(dirname "$0")"

MAX_ITERS=15
ITER=0

while [ $ITER -lt $MAX_ITERS ]; do
    ITER=$((ITER + 1))
    echo "=================================================="
    echo "Spawning agy Ralph Loop (100k Finalization) #$ITER..."
    echo "=================================================="

    cat PROMPT.md | agy --dangerously-skip-permissions

    if grep -q "\[x\] \*\*Task 7: Rewrite Final Results Section" PROMPT.md; then
        echo "✅ All 100k-update training, Hybrid ablation, evaluation, and report updates complete."
        if command -v osascript &> /dev/null; then
            osascript -e 'display notification "100k MeanFlow finalization and results are complete." with title "agy Ralph Loop"'
        fi
        break
    fi

    echo "Cycle #$ITER complete. Restarting in 3 seconds..."
    sleep 3
done

if [ $ITER -eq $MAX_ITERS ]; then
    echo "⚠️ Reached MAX_ITERS ($MAX_ITERS). Check PROMPT.md and PROGRESS_LOG.md."
fi