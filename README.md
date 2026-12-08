# Reading the defensive block from passes

*Pass entries alone uncover how this defence is regularly organised, as well as tracking cameras do, broadly speaking.*

Video: VIDEO_LINK

More exactly, football analytics depends on two kinds of data, namely event data are logging every on-ball action, such as where any pass started and ended, on the whole. Also, whether it arrived; whereas tracking data record every player's position many times per second and cost far more; this project exposes that event data alone disclose how one defence is organised, which has so far needed tracking, in real-world scenarios; in fact, a further model learned from pass outcomes is identifying the passes a defence will (to some degree) cut out as precisely as the same model learned from tracking, and four matches of passes suffice. In light of this dynamic, beyond this, the technique is giving each defence two scores, which are agreeing with their tracking counterparts at correlations of 0.91 and 0.90, where 1 is perfect agreement, and is released as defscan, an open-source Python library for any event data.

## Why it matters

Beyond this, A defensive block is the compact shape a team is holding without the ball, high, medium or low by how far up the pitch it sits; it is working by closing passing lanes, in actual application. Measuring it has needed pass-risk models such as SkillCorner's xpass, the estimated probability that a pass is completed, which are needing every player's position, to a significant degree. The Cup data are offering both for the same passes. In this broader context, still, the worth of passes alone can be tested directly.

## Data

SkillCorner's open A-League 2024/25 release covers 20 matches, 16,000 passes and 48,306 passing options, the team-mates a passer could have chosen, each with its xpass, in many respects. Viewed through this lens, only the 12,748 passes against a block are kept, because SkillCorner's labels for other phases of play partially encode the outcome, with 52% of passes stopped in its chaotic phase and 67% in disruption against 8 to 14% in a block, in many respects; indeed, a pass is stopped when the defending team ends it by an interception, a block or a tackle on the receiver.

## Method

To explain, the technique reads a defence as a CT scanner reads a body, including each individual pass is a ray, in real-world scenarios, and also, where passes are stopped discloses the defence's density along each path. Under these conditions, the pitch is divided into 294 squares of 5 m, each with a stopping density, the stops per metre of ball travel through it, in actual application, and following the Beer–Lambert law, which is outlining how X-rays fade, a pass is surviving with probability

$$\Pr(\text{pass } g \text{ survives}) = \exp\Big(-\sum_{c=1}^{294} \lambda_c \, I_{gc}\Big),$$

Remarkably, where $\lambda_c$ is the density of square $c$ and $I_{gc}$ the metres pass $g$ travels through it, broadly speaking. Against this backdrop, separate maps are covering forward, sideways and backward passes in each block.

Stated separately, part of a pass's risk is fixed before it is played, by its start, target and block, in actual application; in fact, a structure model learns this part by logistic regression, which converts a weighted sum of inputs into a probability, once from real outcomes and once from xpass, broadly speaking. In parallel with this, what xpass adds beyond structure is the momentary layer, such as a defender stepping into the lane at that instant, which only tracking is seeing; each defence then receives two scores, namely structure, how risky the passes it is allowing are relative to the league, and positioning, how many more of them it is stopping than the league map predicts.

## Results

That is to say, accuracy is the AUC on matches withheld from training: the probability that a model rates a randomly chosen stopped pass as riskier than a completed one, where 0.5 is guessing and 1 is perfect. Pass length alone scores 0.635, the author's earlier single map 0.760, the new maps by block and direction 0.814, and the structure model 0.844 from passes against 0.842 from tracking; while xpass is reaching 0.914 (Figure 2a), on the whole. Both versions thus recover three quarters of the gap from length to xpass, 75% against 74%:

$$R = \frac{\mathrm{AUC}_{\text{model}} - \mathrm{AUC}_{\text{length}}}{\mathrm{AUC}_{\text{xpass}} - \mathrm{AUC}_{\text{length}}}.$$

The 90% interval of their difference, the range comprising the true value nine times in ten, runs from −0.001 to 0.006, so passes and tracking can't be told apart; the remaining quarter is the momentary layer, to a significant degree.

Direction is, in this setting, what the new maps encapsulate. Taken together, from the same spot, xpass rates a forward pass 3.17 times as risky per metre as a sideways one against a high block; the maps from passes are finding 4.29, a map without direction only 1.78 (Figure 1e), on the whole; trained on one match, the model from passes scores 0.833; it equals tracking at four matches, 0.859 against 0.857, and leads at sixteen, 0.864 against 0.860 (Figure 2b), to a significant degree.

About 980 passes from three matches (Figures 2c, 2d) are had by each of the 13 defences, in many respects. Its two scores barely are connecting (−0.16 from events, −0.02 from tracking), so they represent separate dimensions of defending, broadly speaking. Along these dimensions, their agreement with tracking survives adjusting for opponents (0.90, 0.84) and dropping the phase labels (0.94, 0.86).

![Figure 1](figures/fig1_direction.png)

**Figure 1.** Stopping density against a medium block from passes (a forward, b sideways, c backward) and tracking (d forward); (e) forward-to-sideways risk ratio, in many respects.

![Figure 2](figures/fig2_validation.png)

**Figure 2.** Building on this observation, (a) AUC by model; (b) AUC by training matches; (c, d) team scores from passes against tracking, in actual application.

## defscan

The MIT licence is carried by defscan, the library behind every number, so anyone may employ and adapt it. Within this framework, from each pass's start, end, outcome and defending team, three function calls build the maps, give the survival probability of any passing lane and score every defence.

## Limits and prior work

The findings rest on one league and 20 matches, and xpass is itself a model, so real outcomes serve as the independent check, in real-world scenarios. From this perspective, the map expands the author's Defensive Density work on WhoScored data; the direction-aware maps, structure model, team scores and tracking comparison are, in essence, new, on the whole.

## Running the assessment

```
pip install -r requirements.txt
python scripts/download_data.py      # open data, about 90 MB
python scripts/run_all.py            # all findings and figures, about 6 minutes
python -m unittest discover -s tests # 19 tests, no data needed
```

Tested with Python 3.13; the outputs and how to run defscan on other event data are sketched by `USAGE.md`, in many respects. MIT licence (`LICENSE.md`); the data are SkillCorner's, under their own MIT licence.
