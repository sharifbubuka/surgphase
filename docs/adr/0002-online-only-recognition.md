# Online-only recognition

The thesis is about **Online** recognition, where the prediction for a frame may use only that frame and earlier ones, as a live operating-room system must. Every decoder in the project is therefore causal by construction: smoothing windows trail the current frame, the HMM is used only as a forward filter, and the TCN sequence head always pads its convolutions on the past side. There is no flag to turn this off.

## Considered Options

- Centred smoothing windows, Viterbi decoding and a non-causal TCN were implemented and evaluated as experiments, then removed: they use future frames, so their scores describe a system that cannot run live and would overstate what the thesis claims.

## Consequences

- Reported scores may be lower than offline methods in the literature that decode whole videos; comparisons must be made against online baselines.
- The `causal` column was dropped from `metrics.csv`; older runs that still contain centred or Viterbi rows are archived in `results/evaluation__v1/`.
