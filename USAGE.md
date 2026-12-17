# Using defscan

This file holds the technical detail that the competition README leaves out
because of its 1,000-word limit.

## Reproducing the entry

Tested with Python 3.13, and with both the oldest and the
newest library versions that `requirements.txt` allows.

```
pip install -r requirements.txt
python scripts/download_data.py      # SkillCorner A-League 2024/25 open data, about 90 MB, into data/
python scripts/run_all.py            # all numbers and both figures, into results/
python scripts/robustness.py         # optional: alternative grid, stop rule and settings splits
```

No data is stored in the repository: `download_data.py` fetches the match
sheets and dynamic-event files from SkillCorner's public repository, and the
raw tracking files are not needed. `run_all.py` takes up to about six minutes
and writes to `results/` the file `results.json` (every number quoted above), `teams.csv`
(the two parts of every defence, from passes and from tracking, with the shots,
goals and opponent possessions it conceded), `learning_curve.csv`,
`maps_full.npy` and the two figures.

Every setting is chosen by cross-validation on 16 training matches with event
data only: the reception exposure and smoothing of the map by the held-out
likelihood of pass outcomes, and the penalty of the structure model by its
held-out log-likelihood. The comparison with tracking (the ladder in
`results.json`) predicts every match from models fitted on the other matches,
five folds over all 20, and is scored on passes in the three block phases only:
SkillCorner's other phase labels are partly defined by what happens to the ball
(the stop rate is 0.52 in `chaotic` and 0.67 in `disruption`), so a model given
them would be scored with knowledge of the outcome.

Chances conceded (`chances` in `results.json`) come from the same event files:
a team possession starts at each `player_possession` flagged
`first_player_possession_in_team_possession`, and a shot is a
`player_possession` whose `end_type` is `shot`. The analysis relates shots per
opponent possession to the two scores of each team-match (least squares, in
sample and with each team predicted from the other twelve, with a match
bootstrap), to each team's season scores, and across 2,000 random halves of
every team's matches. `tracking_gap` gives, by block, the AUC of xpass minus that
of the structure model from passes, with a match bootstrap.

## Installing the library

```
pip install git+https://github.com/KuanYan666/defscan            # numpy, pandas, scipy, matplotlib
pip install "defscan[kloppy] @ git+https://github.com/KuanYan666/defscan"   # adds the kloppy reader
```

Python 3.10 or newer. A clean virtual environment installs both lines and
imports the package; `CITATION.cff` gives the citation.

## Using the methods on other event data

Everything needs only a table of passes, so it runs on any event feed once
coordinates are in metres on a 105 x 68 m pitch, attacking towards x = 105
(`defscan.percent_to_metres` converts percentage coordinates). Data loaded with
[kloppy](https://kloppy.pysport.org), PySport's standard loader for event data
from most providers, converts in one call:

```python
passes = defscan.from_kloppy(dataset)          # or a list of datasets
```

It keeps completed and incomplete open-play passes, turns each into the
defending team's frame, and fills `sx, sy, ex, ey, stopped, lofted, match_id,
att_team, def_team, period`. Most feeds give where a stopped pass was cut out
but not where it was aimed, so `tx, ty` stay empty; a structure model or a team
expectation fitted on `ex, ey` alone then sees part of the outcome and will look
more accurate than it is. Give `tx, ty` whenever the feed has an intended
end point.

```python
import pandas as pd
import defscan

passes = pd.read_csv("my_passes.csv")          # columns sx, sy, ex, ey, stopped [, tx, ty, lofted, match_id, def_team]
d = defscan.directional_scan(passes)           # one map per direction of travel, 10 m reception exposure
d.completion(30, 34, 60, 20)                   # chance that a pass on that lane is not stopped
T = defscan.team_profiles(passes)              # structure and positioning of every defence
m = defscan.scan(passes)                       # the single isotropic map of version 0.2
s = defscan.structure_model(passes, phase="phase")   # risk fixed by start, target and block
s.predict(new_passes)                          # stop probability of each pass
```

`structure_model` is the logistic regression of the entry (cubic terms in start
and target, one indicator per phase, penalty C = 10); fitted on the 12,748 block
passes with five folds by match it gives AUC 0.844 and log loss 0.238, the
numbers in the README.

`stopped` is 1 when the defending team ended the pass and 0 when it reached a
team mate; `ex, ey` is where the ball stopped and `tx, ty` the intended end
point (the ball's end point is used when it is missing). `team_profiles` fits
the league map without each team in turn; `structure` is how much riskier than
the league's the passes a defence faced were, and `positioning` is how many more
of them it stopped than that map predicts. With a `phase` column and
`by_phase=True` it fits one map per phase and direction. `defscan.reference_scan`
fits the isotropic map to passing options that carry a completion probability
(columns `sx, sy, ox, oy, xpass`).

## Tests

```
python -m unittest discover -s tests -v
```

Twenty-three checks run in a few seconds and need no data: exact segment lengths
per cell, the roughness penalty, recovery of a simulated defensive block by both
scans (correlation above 0.95 with the true map, front within 4 m), recovery of
a simulated forward excess by the direction-aware map, the reception exposure,
the logistic fit, the two team parts on simulated defences, input validation,
the length-controlled rank correlation, the structure model on simulated
passes, and the kloppy reader on a hand-built dataset (skipped when kloppy is
not installed).

Code layout:

- `defscan/data.py`: download and loading
- `defscan/tables.py`: passes, passing-option rays, possession value
- `defscan/grid.py`: pitch grid, exact segment lengths per cell, roughness penalty
- `defscan/models.py`: interception density (pooled and by direction), reception exposure, structure model, avoidance density, reference ray scan
- `defscan/validate.py`: fronts, partial rank correlation, AUC, match bootstrap
- `defscan/pipeline.py`: settings by cross-validation, cross-fitted ladder, direction effect, learning curve, team decomposition
- `defscan/figures.py`: the two figures
- `defscan/api.py`: the interface above, including `structure_model`
- `defscan/io.py`: `from_kloppy`, the reader for kloppy event datasets
- `tests/test_defscan.py`: the checks above

