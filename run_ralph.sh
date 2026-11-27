#!/bin/bash

cd "$(dirname "$0")"

MAX_ITERS=25
ITER=0

while [ $ITER -lt $MAX_ITERS ]; do
    ITER=$((ITER + 1))
    echo "=================================================="
    echo "Spawning agy Ralph Loop session #$ITER..."
    echo "=================================================="

    # Pass the prompt and bypass interactive permission prompts
    cat PROMPT.md | agy --dangerously-skip-permissions

    # Circuit Breaker: Check if the final task is checked off
    if grep -q "\[x\] \*\*Task 9: Write Final Results Section" PROMPT.md; then
        echo "✅ All project tasks and results complete. Halting Ralph Loop."
        if command -v osascript &> /dev/null; then
            osascript -e 'display notification "MeanFlow project implementation and results are complete." with title "agy Ralph Loop"'
        fi
        break
    fi

    echo "Cycle #$ITER complete. Restarting in 3 seconds to prevent rate limits..."
    sleep 3
done

if [ $ITER -eq $MAX_ITERS ]; then
    echo "⚠️ Reached MAX_ITERS ($MAX_ITERS). Check PROMPT.md and PROGRESS_LOG.md."
fi