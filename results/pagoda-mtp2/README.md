# Diagnostic with checkpoints disabled

This preliminary ODP low run used `-ctxcp 0`. It completed both review rounds in 2,751 seconds, including 2,096 seconds of prompt processing. All 70 follow-ups had a shared prefix, but the hybrid model could not rewind its recurrent state to the previous prompt. The server processed 5,440,511 prompt tokens in total. The main sweep uses `-ctxcp 1` and excludes this diagnostic.

[Timing summary](summary.csv) | [Per-turn measurements](turns.csv) | [Browser replay](odp-low.mp4) | [Final screenshot](odp-low.png)
