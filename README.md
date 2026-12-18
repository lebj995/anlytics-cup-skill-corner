# Protect and escape: the shapes of passing options under pressure

*SkillCorner Analytics Cup 2.0 · 20 A-League 2024/25 matches · tracking and Dynamic Events only*

**Open the moment finder in your browser (nothing to install):** https://lebj995.github.io/anlytics-cup-skill-corner/tool/

## The question

A player under pressure has two free teammates. If they can also pass to each other, the shape is a **triangle**; if not, a **fan**. Does the shape change what happens next, do players use it, and when does it backfire?

## Definitions

- **Options.** SkillCorner `passing_option` events, at the frame of each possession with the most active options.
- **Free lane.** No opponent is within 1.5 m of the carrier→option segment.
- **Link.** Two free options are under 25 m apart and the lane between them is also free.
- **Shapes.** Triangle: two linked options; fan: no link. With three options: fan, one link, chain, full diamond. **Connected** means more than half of the possible links.
- **Pressure.** `overall_pressure_start`: medium, high or very high.

![Figure 1](figures/fig1_motifs.png)
*Figure 1. The motifs we track and how often each occurs. Fans with three or more options are rare.*

**Method.** One-to-one matching of triangles and fans on exact pressure level and number of free options, plus:
- mean xPass of the free options (±0.1);
- carrier–option distance (±5 m);
- opponents within 10 m (±2);
- distance to the nearest opponent (±3 m);
- pitch position (±15 m).

Bootstrapped intervals; robust means significant in at least 4 of 5 matching orders. The main analysis was fixed in advance; everything else is robustness.

## Results

**1. Protect: under pressure, the triangle keeps the ball.**
- **Main estimate:** with two free options under medium or high pressure, triangles lose the ball **5.6 points less** often than matched fans (861 pairs; 95% interval −9.6 to −1.8).
- **Three independent checks agree:**
  - a regression on every 0.5 s with team fixed effects gives −4.5;
  - organised possession alone gives −4.3, so the effect is not driven by transitions;
  - the pressure episodes defined below give −6.1.
- **Lane threshold:** robust at 1 and 2 m too (−5.4 and −4.9).
- **Defender reach:** a physical "average defender" lane rule gives the same sign in all 11 settings.
- **No cost in progression:** under pressure, triangles do not break fewer lines (+0.1).

**2. Use: players actually play through the link.** With the A–B lane free, A passes on to B **11.6 points** more often than at the same distance with it closed (7,697 pairs), with or without pressure. Third-man passes and one-twos halve losses (−3.9), an association rather than an effect.

**3. Escape: to beat the press you need a free option beyond it.** We define **pressure episodes**:
- **Start:** a reception under medium or high pressure in the team's own half.
- **Pressers:** opponents within 10 m of the carrier.
- **Outcome within 8 s:** a *clean exit* (a teammate receives at least 1 m beyond every presser, not under high pressure), a *loss*, or a *neutral* outcome.

In 1,322 organised episodes, each free option beyond the pressure line adds **+9.5 points** of clean exits (±3.7). It survives a permutation test; a placebo with transplanted teammates halves it, so defenders' set-up matters too. The triangle protects; the option beyond gets you out.

**4. The cost: too much connection removes verticality.**
Under low pressure, connected shapes break **2.9 fewer lines** (2,392 pairs; −5 to −8 under the physical rule) and play fewer forward passes. With three free options under pressure, 2–3 links break 5.1 fewer lines than 0–1, but not robustly.

## The tool: a moment finder for analysts

Each insight becomes a **lens** in an interactive page:
- **Fan under pressure** (995 moments);
- **Option beyond the press** (1,632 episodes without an exit);
- **Too much connection** (676 moments);
- **Third man** (397 positive examples).

For every moment the analyst gets three things:
1. **Replay:** 9 s of tracking with free lanes, links, pressers and pressure line.
2. **Ghost:** the smallest move of one teammate (1–5 m, never offside, ending unmarked with lanes clear by 2.5 m) that links the options or opens an option beyond the press.
3. **Twin:** the real matched counterpart, played alongside with its outcome, next to the population estimate.

![Figure 2](figures/fig2_tool.png)
*Figure 2. Moment finder, "fan under pressure" lens. Left: a fan that loses the ball; a 3 m move of a teammate (ghost) gives him a clear lane and a link, forming a triangle. Right: its matched twin, a triangle that keeps the ball.*

**Reactive defenders.** Frozen defenders make the ghost optimistic, so we trained a transformer to predict defenders, seeing attackers and ball up to *t* but defenders only up to *t* − 1 s. On 5 held-out matches:
- it halves constant-velocity error up to 3 s (2.85 vs 5.83 m);
- it reproduces marker co-movement (0.33 vs 0.37 observed);
- with reacting defenders, our ghosts still hold in 97% of fans and 84% of escapes on unseen matches; a 3 m ghost gains +4.9 instead of +5.7 exit-probability points.

The tool shows this reaction. A reaction to a lone move is plausible, not measured.

## Limitations

- **Sample:** 20 matches and one league; standard errors are clustered on only 20 matches.
- **Pressure labels:** SkillCorner's own. The 1.5 m lane rule is a modelling choice; alternative rules keep the sign but weaken some effects.
- **Causality:** matching removes observable differences only. Players may pick triangles when they already feel safe.
- **Ghost and twin** illustrate; they are not predictions.

## Repository

Run in order after `pip install -r requirements.txt`:

1. `src/download.py`: SkillCorner open data into `data/`.
2. `src/motifs.py`, then `src/matching.py`: snapshots, motifs, main result and robustness (`outputs/results_matching.csv`).
3. `src/episodes.py`, `src/mechanism.py`, `src/episodes_effects.py`: pressure episodes, link use, option beyond the press.
4. `src/finder_prep.py`, `src/finder_build.py`, `src/finder_index.py`: moment finder data, already in `tool/data/`. Offline: run `python -m http.server` inside `tool/`, open `localhost:8000`.
5. `src/figures.py`: Figures 1 and 2.
6. `defender_model/`: reactive-defender transformer, weights and `react.py` (reactions to the ghosts).

Licence: see `LICENSE.md`.
