# Reading the defensive block from passes

*Pass records alone uncover how a defence is organised, as well as tracking cameras do.*

Video: VIDEO_LINK

Football analytics depends on two kinds of data: event data log every on-ball action, such as where a pass started and ended and whether it arrived, whereas tracking data record every player's position many times per second and cost far more. This project shows that event data alone disclose how a defence is organised, which has so far needed tracking. In fact, a model learned from pass outcomes identifies the passes a defence will cut out as precisely as the same model learned from tracking, and four matches of passes suffice. Beyond this, the technique gives each defence two scores, which agree with their tracking counterparts at correlations of 0.91 and 0.90, where 1 is perfect agreement, and it is released as defscan, an open-source Python library for any event data.

## Why it matters

A defensive block is the compact shape a team holds without the ball, high, medium or low by how far up the pitch it sits; it works by closing passing lanes. Measuring it has needed pass-risk models such as SkillCorner's xpass, the estimated probability that a pass is completed, which need every player's position. The Cup data offer both for the same passes, so the worth of passes alone can be tested directly.

## Data

SkillCorner's open A-League 2024/25 release covers 20 matches, 16,000 passes and 48,306 passing options, the team-mates a passer could have chosen, each with its xpass. A pass is stopped when the defending team ends it by an interception, a block or a tackle on the receiver. Only the 12,748 passes against a block are kept, because SkillCorner's labels for other phases of play partially encode the outcome, with 52% of passes stopped in its chaotic phase and 67% in disruption against 8 to 14% in a block.

## Method

The technique reads a defence as a CT scanner reads a body: each pass is a ray, and where passes are stopped discloses the defence's density along each path. The pitch is divided into 294 squares of 5 m, each with a stopping density, the stops per metre of ball travel through it. Following the Beer–Lambert law, which describes how X-rays fade, a pass survives with probability

$$\Pr(\text{pass } g \text{ survives}) = \exp\Big(-\sum_{c=1}^{294} \lambda_c \, I_{gc}\Big),$$

where $\lambda_c$ is the density of square $c$ and $I_{gc}$ the metres pass $g$ travels through it. Separate maps cover forward, sideways and backward passes in each block.

Part of a pass's risk is fixed before it is played, by its start, target and block. A structure model learns this part by logistic regression, which converts a weighted sum of inputs into a probability, once from real outcomes and once from xpass. What xpass adds beyond structure is the momentary layer, such as a defender stepping into the lane at that instant, which only tracking sees. Each defence then receives two scores, namely structure, how risky the passes it allows are relative to the league, and positioning, how many more of them it stops than the league map predicts.

## Results

Accuracy is the AUC on matches withheld from training: the probability that a model rates a randomly chosen stopped pass as riskier than a completed one, where 0.5 is guessing and 1 is perfect. Pass length alone scores 0.635, the author's earlier single map 0.760, the new maps by block and direction 0.814, and the structure model 0.844 from passes against 0.842 from tracking, while xpass reaches 0.914 (Figure 2a). Both versions thus recover three quarters of the gap from length to xpass, 75% against 74%:

$$R = \frac{\mathrm{AUC}_{\text{model}} - \mathrm{AUC}_{\text{length}}}{\mathrm{AUC}_{\text{xpass}} - \mathrm{AUC}_{\text{length}}}.$$

The 90% interval of their difference, the range containing the true value nine times in ten, runs from −0.001 to 0.006, so passes and tracking cannot be told apart; the remaining quarter is the momentary layer.

Direction is what the new maps capture. From the same spot, xpass rates a forward pass 3.17 times as risky per metre as a sideways one against a high block; the maps from passes find 4.29, a map without direction only 1.78 (Figure 1e). Trained on one match, the model from passes scores 0.833; it equals tracking at four matches, 0.859 against 0.857, and leads at sixteen, 0.864 against 0.860 (Figure 2b).

Each of the 13 defences has about 980 passes from three matches (Figures 2c, 2d). Its two scores barely correlate (−0.16 from events, −0.02 from tracking), so they represent separate dimensions of defending, and their agreement with tracking survives adjusting for opponents (0.90, 0.84) and dropping the phase labels (0.94, 0.86).

![Figure 1](figures/fig1_direction.png)

**Figure 1.** Stopping density against a medium block from passes (a forward, b sideways, c backward) and tracking (d forward); (e) forward-to-sideways risk ratio.

![Figure 2](figures/fig2_validation.png)

**Figure 2.** (a) AUC by model; (b) AUC by training matches; (c, d) team scores from passes against tracking.

## defscan

defscan, the library behind every number, carries the MIT licence, so anyone may employ and adapt it. From each pass's start, end, outcome and defending team, three function calls build the maps, give the survival probability of any passing lane and score every defence.

## Limits and prior work

The findings rest on one league and 20 matches, and xpass is itself a model, so real outcomes serve as the independent check. The map extends the author's Defensive Density work on WhoScored data; the direction-aware maps, structure model, team scores and tracking comparison are new.

## Running the analysis

```
pip install -r requirements.txt
python scripts/download_data.py      # open data, about 90 MB
python scripts/run_all.py            # all findings and figures, about 6 minutes
python -m unittest discover -s tests # 19 tests, no data needed
```

Tested with Python 3.13; the outputs and how to run defscan on other event data are described in `USAGE.md`. MIT licence (`LICENSE.md`); the data are SkillCorner's, under their own MIT licence.
