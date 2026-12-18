# Reactive defenders

A transformer ("v2 anchored", `code/dr_model2.py`, class `Net2`) predicts where defenders will be. It sees attackers and ball up to *t*, and defenders only up to *t* − 1 s (history H = 20 frames, horizon 10 frames).

- `code/`: parsing (`dr_parse.py`), samples (`dr_samples.py`), training (`dr_train2.py`), evaluation (`dr_eval2.py`, `dr_prec_v2.py`) and ghost experiments (`dr_ghost*.py`). `code/LEGGIMI.md` gives the run order.
- `dr_net2.pt`: trained weights (13 training matches; 5 matches held out).
- `react.py`: applies the model to the ghosts of the moment finder. Each ghost move is fed in as a ramp over the last second; the reaction is the difference between the predictions with and without the ghost, 1 s ahead. The ghost's lanes are then rechecked with the 1.5 m rule against the moved defenders. It writes `tool/data/react.json`, which the moment finder shows in orange.
- `REPORT_RIASSUNTIVO_difensori_reattivi.md`: full report (Italian).

Results on the 5 held-out matches:
- error 1 s ahead: 0.31 m, against 0.58 m for constant velocity;
- error 3 s ahead: 2.85 m, against 5.83 m;
- with defenders reacting, the ghost still holds in 97% of fans and 84% of escapes.

The reaction to a single moved attacker cannot be observed, so it is plausible, not measured.
