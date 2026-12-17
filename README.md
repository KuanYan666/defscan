# Evaluating the Defence of Spaces from Passing and Tracking Data

Video: VIDEO_LINK

## Analysis question and overview

In this study, I explore how much of what tracking reveals about a defensive block can be recovered from pass events alone. As tracking data is only available to limited leagues and matches, understanding the potential discrepancy and similarities of the two approaches is vital for the many clubs and analysts without tracking.

Event data log every on-ball action, such as where a pass started and ended and whether it arrived, whereas tracking data record every player's position many times per second. A defensive block is the compact shape a team holds without the ball, high, medium or low by how far up the pitch it sits; it works by closing passing lanes. Measuring it has needed pass-risk models such as SkillCorner's xpass, the estimated probability that a pass is completed, which need every player's position.

A pass is stopped when the defence ends it by an interception, a block or a tackle on the receiver. I utilize AUC, the probability that a model rates a randomly chosen stopped pass as riskier than a completed one, to measure accuracy. 0.5 means random guessing while 1 means a perfect model. The main highlights:

- **Passes match tracking:** A structure model trained on pass outcomes recovers 75% of the AUC gain of SkillCorner's xpass over pass length; the same model trained on xpass recovers 74% (AUC 0.844 against 0.842).
- **Every defence gets two scores:** its positioning and structure scores agree with their tracking counterparts at correlations of 0.91 and 0.90, where 1 is perfect agreement.
- **The scores predict chances conceded:** positioning correlates −0.80 with the shots a defence allows per possession, more strongly than its tracking version (−0.66).
- **It is open:** the technique is released as defscan, a pip-installable Python library for any event data.

## Data

SkillCorner's open A-League 2024/25 release covers 20 matches and 16,000 passes, each with its xpass. Only the 12,748 passes against a block are kept, because SkillCorner's labels for other phases of play partially encode the outcome.

## Method

The technique reads a defence as an analogy of a CT scanner reading a body: each pass is a ray, and the locations where passes are stopped reveal the defence's density along each path. The pitch is divided into 294 squares of 5 m × 5 m, each with a stopping density, the stops per metre of ball travel through it. Following the Beer–Lambert law, which describes how X-rays fade, a pass survives with probability

$$\Pr(\text{pass } g \text{ survives}) = \exp\Big(-\sum_{c=1}^{294} \lambda_c \, I_{gc}\Big),$$

where $\lambda_c$ is the density of square $c$ and $I_{gc}$ the metres pass $g$ travels through it. Separate maps cover forward, sideways and backward passes in each block, and each pass also counts 10 m of exposure in its target square, because the receiver can be tackled there.

Part of a pass's risk is fixed before it is played, by its start, target and block. A structure model learns this part by logistic regression, which converts a weighted sum of inputs into a probability, once from real outcomes and once from xpass. What xpass adds beyond structure is the momentary layer, such as a defender stepping into the lane at that instant, which only tracking sees. Each defence then receives two scores:

- **Structure:** how risky the passes it allows are, relative to the league.
- **Positioning:** how many more of those passes it stops than the league map predicts.

## Results

AUC on matches withheld from training (Figure 2a):

- **Pass length alone:** 0.635
- **The author's earlier single map:** 0.760
- **New maps by block:** 0.814, with or without direction
- **Structure model:** 0.844 from passes, 0.842 from tracking
- **xpass:** 0.914

The 90% interval of the difference between the two structure models, the range containing the true value nine times in ten, runs from −0.001 to 0.006, so passes and tracking cannot be told apart; the remaining quarter is the momentary layer. Tracking adds most against a medium block, where passes recover 66% of xpass's gain, against 79% for a high block.

Direction is what the new maps capture. From the same spot, xpass rates a forward pass 3.17 times as risky per metre as a sideways one against a high block; the maps from passes find 4.29, a map without direction only 1.78 (Figure 1e).

Each of the 13 defences has about 980 passes from three matches (Figure 2c). Positioning from passes counts real stops while tracking uses xpass, so their agreement is not built in (90% interval 0.81 to 0.97; structure 0.82 to 0.97).

Positioning also predicts how many chances a defence allows, measured as shots conceded per 100 opponent possessions (13.2 on average). Across the 13 defences the correlation is −0.80, against −0.60 for the raw stop rate (Figure 2d): Melbourne City rank first on positioning and allow 6.0 shots, Wellington 20.6. Positioning is a stable team trait too: across random halves of each team's matches it correlates 0.62 with itself and −0.46 with shots conceded in the other half.

![Figure 1](figures/fig1_direction.png)

**Figure 1.** Stopping density against a medium block from passes (a forward, b sideways, c backward) and tracking (d forward); (e) forward-to-sideways risk ratio.

![Figure 2](figures/fig2_validation.png)

**Figure 2.** (a) AUC by model; (b) AUC by training matches; (c) positioning from passes against tracking; (d) positioning against shots conceded.

## defscan

defscan is MIT-licensed and installs with `pip install git+https://github.com/KuanYan666/defscan`. From each pass's start, end, outcome and defending team, three function calls build the maps, give the survival probability of any passing lane and score every defence. `from_kloppy` reads any provider kloppy supports, and 25 tests run without data.

## Prior work

The map extends the author's Defensive Density work on WhoScored data. The direction-aware maps, structure model, team scores and tracking comparison are new.

## Running the analysis

```
pip install -r requirements.txt
python scripts/download_data.py
python scripts/run_all.py
python -m unittest discover -s tests
```
