# labelrefinery

Offboard auto-labeling for construction sites, built from papers up. Classical
geometry and learned perception, implemented in [Mojo](https://www.modular.com/mojo),
assembled into a loop that starts with **no labels at all** and improves.

---

## The question

An auto-labeling pipeline that "starts unlabeled and improves" is only a
meaningful claim if something can score it. No public dataset lets you: they
either have no labels, so there is nothing to measure against, or they have
them, so you are not really starting unlabeled.

So the data came first — a synthetic construction scene carrying its own
held-out oracle, on the rule that **only the scorer ever reads the truth**. Then
the components, then the loop.

## What came out

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/labelrefinery/.github/main/profile/assets/footprints-dark.png">
  <img alt="Three panels showing every labelled box centre over a 60-second scene, for round 0, round 1 and round 2. Round 0 has a dense cluster of phantom labels inside the dashed stockpile footprints; round 1 still has them; round 2's stockpiles are empty." src="https://raw.githubusercontent.com/labelrefinery/.github/main/profile/assets/footprints-light.png">
</picture>

Round 0 is pure geometry: no model, no checkpoint, no training. It finds the
machines and the workers, and it also fits confident, vehicle-shaped boxes to
slivers of stockpile that survived ground removal — 92.6% of its false
positives sit within three metres of a pile toe. Round 2, trained on its own
filtered output, leaves the piles alone.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/labelrefinery/.github/main/profile/assets/rounds-dark.png">
  <img alt="Line chart of precision, recall and F1 across three rounds. All three dip at round one and rise sharply at round two, with precision reaching 0.921 and F1 0.766." src="https://raw.githubusercontent.com/labelrefinery/.github/main/profile/assets/rounds-light.png">
</picture>

| | TP | FP | precision | recall | F1 |
| --- | --- | --- | --- | --- | --- |
| round 0 — geometry only | 1552 | 824 | 0.653 | 0.647 | 0.650 |
| round 1 — unfiltered labels | 1424 | 953 | 0.599 | 0.593 | 0.596 |
| **round 2 — filtered labels** | **1574** | **136** | **0.921** | **0.656** | **0.766** |

**Round one made things worse.** Trained on the raw pseudo-labels it inherited
the systematic error and amplified it — 29.5% of teacher rows sat on a
stockpile, 37.4% of round-one output did. The label filter is not a refinement
on the loop; it is what makes the loop work at all.

## The result worth reading twice

```
training labels   precision 0.865   recall 0.547
student output    precision 0.921   recall 0.656
```

The student is **better than its own supervision on both axes**. It recovered
objects the filter had discarded and rejected false positives the filter had
let through. Given clean enough examples the model's inductive bias works *for*
you; below some label-precision threshold it works against you. Somewhere
between 0.653 and 0.865 is where this one flips — which is a more useful thing
to know than any single score.

And the filter that did it was not the obvious one. Teacher/student agreement
barely helps, because a student trained on those labels corroborates their
errors rather than exposing them. What works is **motion**: a phantom is an
artifact of which slivers survived one sweep, so it neither persists nor
travels — median path length 0.75 m against 8.26 m for real objects.

## The repos

**Data and assembly**

| | |
| --- | --- |
| [`sitegen`](https://github.com/labelrefinery/sitegen) | Synthetic construction MCAP with held-out ground truth. An articulated 20 t excavator, a hauler, workers, stockpiles at the angle of repose, dust. Difficulty lives in the sensor: 1/r² falloff, range-dependent noise, quadratic dropout. A worker at 14 m gets ~20 points. |
| [`Refinery`](https://github.com/labelrefinery/Refinery) | The pipelines, and the scoring. Cold start from geometry; bootstrap loop to a distilled student. Wiring, not algorithms — every stage below does the work. |

**Classical geometry** — no checkpoints, runs on a scene it has never seen

| | |
| --- | --- |
| [`Stone.mojo`](https://github.com/labelrefinery/Stone.mojo) | Annotation-free terrain traversability, after [STONE](https://arxiv.org/abs/2603.09175) (ICRA 2026). Per-cell plane fits calibrated from the machine's own driven path. |
| [`Hungarian.mojo`](https://github.com/labelrefinery/Hungarian.mojo) | Jonker-Volgenant rectangular linear assignment, with a distance gate — so a track whose object left the scene goes unmatched instead of being welded to whatever is cheapest. |
| [`Kalman.mojo`](https://github.com/labelrefinery/Kalman.mojo) | Filtering and RTS smoothing. The backward pass is the offboard advantage: every frame conditioned on the whole trajectory, so early distant detections inherit later close-range accuracy. |
| [`OfflinePoly.mojo`](https://github.com/labelrefinery/OfflinePoly.mojo) | Learning-free offline 3D MOT, after [Offline-Poly](https://arxiv.org/abs/2602.13772) (2026). Fuses tracklets from several upstream trackers. |

**Learned perception** — PyTorch reference plus from-scratch Mojo inference, verified for numerical parity

| | |
| --- | --- |
| [`CenterPillars.mojo`](https://github.com/labelrefinery/CenterPillars.mojo) · [`.py`](https://github.com/labelrefinery/CenterPillars.py) | Anchor-free 3D LiDAR detection: [PointPillars](https://arxiv.org/abs/1812.05784) encoder, [SECOND](https://www.mdpi.com/1424-8220/18/10/3337) backbone, [CenterPoint](https://arxiv.org/abs/2006.11275) head. |
| [`LabelFormer.mojo`](https://github.com/labelrefinery/LabelFormer.mojo) · [`.py`](https://github.com/labelrefinery/LabelFormer.py) | Trajectory refinement for offboard perception, after [LabelFormer](https://arxiv.org/abs/2311.01444) (CoRL 2023). |
| [`TrackPermanence.mojo`](https://github.com/labelrefinery/TrackPermanence.mojo) · [`.py`](https://github.com/labelrefinery/TrackPermanence.py) | Occlusion recovery, after [Offline Tracking with Object Permanence](https://arxiv.org/abs/2310.01288). |
| [`GroundingDino.mojo`](https://github.com/labelrefinery/GroundingDino.mojo) | Open-set detection from a text prompt, after [Grounding DINO](https://arxiv.org/abs/2303.05499) (ECCV 2024). For the classes the detector has no name for. |

## See it yourself

The scene and the labels are published, and everything renders in
[Foxglove](https://foxglove.dev) with no custom panel:

```sh
curl -O https://samples.magmalake.org/sitegen/v0.2.0/site_seed1_60s.mcap    #  86 MB
curl -O https://samples.magmalake.org/sitegen/v0.2.0/labels_rounds.mcap     # 471 KB

foxglove site_seed1_60s.mcap labels_rounds.mcap    # or drag both in at once
```

Foxglove merges multiple local files into one playback timeline, so the labels
line up with the recording frame for frame. In a **3D** panel with *display
frame* `map`, turn on `/lidar/points`, `/ground_truth/actors`, and the
`/pred/*` topics — one per round, each independently toggleable.

Scrub to t≈25 s and watch round 0 invent objects on the stockpile while round 2
leaves them alone. Turn on `/ego/joint_states` in a **Plot** panel for the dig
cycle; the flat stretch at t≈26–34 s is the machine walking to its second
station.

Predictions live in their own file on purpose — the recording stays immutable,
and one 86 MB scene serves any number of pipeline runs.

`sitegen generate` reproduces the scene byte for byte from a seed
(`sha256 b3140981…`); `sitegen overlay` writes the label file from any
tracker-schema CSV.

## How it fits together

```
sitegen scene
  │
  ├─ proprioception ──────────┐   the machine's own joint angles are free,
  │                           │   exact labels: 15% of every sweep is the
  │                           │   ego looking at itself, and it masks it
  ▼                           │
Stone  ──▶ cluster ──▶ Hungarian + Kalman ──▶ pseudo-labels   ← round 0
                                                   │
                                    motion filter ─┤
                                                   ▼
                              CenterPillars (train ──▶ infer)  ← round 2
                                                   │
                                                   ▼
                                     Hungarian + Kalman ──▶ score
```

Nothing human-labelled enters at any point. The oracle is read only by the
scorer, never by a labeler.

## The write-up

`Refinery/docs/JOURNAL.md` is the build log — seventeen sections of what broke
and what the numbers said. The through-line: **every design change was forced
by a measurement, and five times the measurement contradicted what had been
written down first.** The sensor mount that fired two thirds of its beams into
its own cab. The recall metric that was measuring the LiDAR rather than the
labeler. Thresholding cells when the question was connectivity. "More
refinement will help" — it didn't. And the label filter that was supposed to
work.

---

*Not affiliated with any of the papers implemented here.*
