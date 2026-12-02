# Drop pat02, a duplicate of pat04

pat02's 781 frames are pixel-identical to frames 900–1680 of pat04: the pat02 video is the last 13 minutes of the pat04 surgery, the only overlap between any two surgeries. The two annotations disagree on 26% of those shared frames (183 frames are **Preperitoneal dissection** in pat02 but **Hernia sac dissection** in pat04), because pat02 starts mid-surgery and was labelled without the earlier context. We dropped pat02 and kept pat04, whose labels were placed with the whole surgery in view, leaving 14 surgeries: 12 for leave-one-surgery-out and the two **Test surgeries**.

## Considered Options

- Keep both and treat them as one surgery in the splits: rejected because it keeps two contradictory labels for the same frames.
- Relabel pat04 from pat02: rejected because pat02's labels are the ones made without context.

## Consequences

- Every leave-one-surgery-out result before this change leaked about 13 minutes between the pat02 and pat04 folds and trained on contradictory labels; those runs are archived in `results/evaluation__v2/` and the 15-surgery annotations in `assets/annotations/default__v2/`. Test-surgery scores did not leak, but the configurations behind them were selected on the leaky folds, so they are rerun as well.
