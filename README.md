# Evaluating the Defence of Spaces from Passing and Tracking Data

Video: https://youtu.be/Ca6ar9WkqMc

## Analysis question and overview

In this study, I explore how much of what tracking reveals about a defensive block can be recovered from pass events alone. As tracking data is only available to limited leagues and matches, understanding the potential discrepancy and similarities of the two approaches (passing data vs passing and tracking data) is vital for most rooted analysis.

Event data log every on-ball action, such as where a pass started and ended and whether it arrived, whereas tracking data record every player's position many times per second. A defensive block is the compact shape a team holds without the ball, high, medium or low by how far up the pitch it sits; it works by closing passing lanes. Measuring it has needed pass-risk models such as SkillCorner's xpass, the estimated probability that a pass is completed, which need every player's position. The Cup data provide both for the same passes, enabling the reliability of passes to be directly tested.

A pass is cut out, or stopped, when the defence ends it by an interception, a block or a tackle on the receiver. I utilize AUC, the probability that a model rates a randomly chosen cut-out pass as riskier than a completed one, to measure the accuracy. 0.5 indicates random allocation while 1 conveys perfectness. These are the main highlights:

- **Passes match tracking:** Using a structure model (see Method) trained on pass outcomes, I recovered 75% of the AUC gain of SkillCorner's xpass over pass length; the same model trained on xpass recovered 74%.
- **Every defence gets two scores:** its positioning and structure scores from passes account for 83% and 81% of the differences that tracking finds between teams, respectively.
- **The scores predict chances conceded:** positioning accounts for 64% of the differences between teams in shots conceded per possession, while its tracking version accounts for 44%.
- **It is open:** the technique is released as defscan, a pip-installable Python library for any event data.

## Data

SkillCorner's open A-League 2024/25 release covers 20 matches and 16,000 passes. Only the 12,748 passes against a block that have an xpass are kept, because SkillCorner's labels for other phases of play partially encode the outcome.

## Method

The technique reads a defence as an analogy of a CT scanner reading a body: each pass is a ray, and the locations where passes are cut out reveal the defence's density along each path. The pitch is divided into 294 squares of 5 m × 5 m, each with a stopping density, the cut-outs per metre of ball travel through it. Following the Beer–Lambert law, which describes how X-rays fade, a pass survives with probability

$$\Pr(\text{pass } g \text{ survives}) = \exp\Big(-\sum_{c=1}^{294} \lambda_c \, I_{gc}\Big),$$

where $\lambda_c$ is the density of square $c$ and $I_{gc}$ the metres pass $g$ travels through it. Separate maps cover forward, sideways and backward passes in each block (Figure 1a–c, medium block), and each pass also counts 10 extra metres of travel in its target square, because the receiver can be tackled there.

Part of a pass's risk is fixed before it is played, by its start, target and block. A structure model learns this part by logistic regression, which converts a weighted sum of inputs into a probability, once from real outcomes and once from xpass. Each defence then receives two scores:

- **Structure:** how risky the passes it allows are, relative to the league.
- **Positioning:** how many more of those passes it cuts out than the league map predicts.

## Results

On matches withheld from training, each model rates a cut-out pass riskier than a completed one this often (Figure 2a):

- **Pass length:** 64%
- **My earlier single map:** 76%
- **New maps by block:** 81%, with or without direction
- **Structure model:** 84% from passes and from tracking
- **xpass:** 91%

The 90% interval of the AUC difference between the two structure models, the range containing the true value nine times in ten, runs from −0.1 to 0.6 percentage points, so passes and tracking cannot be told apart; the remaining quarter of the gap to xpass is the momentary layer, such as a defender stepping into the lane at that instant, which only tracking sees.

Moreover, against a high block, xpass rates a forward pass 3.2 times as likely to be cut out per metre as a sideways one from the same spot, while the maps from passes find 4.3 times and a map without direction only 1.8 times (Figure 1e).

Each of the 13 defences has about 980 passes from three matches (Figure 2c). Positioning from passes counts real cut-outs while its tracking version uses xpass, so their agreement is not built in. Passes account for 65% to 93% of the differences tracking finds between teams in positioning and 67% to 94% in structure (90% intervals).

Positioning also predicts how many chances a defence allows, measured as shots conceded per 100 opponent possessions (13.2 on average). Across the 13 defences the correlation is −0.80 (Figure 2d), indicating that teams cutting out more passes than expected concede fewer shots: Melbourne City rank first on positioning and concede 6.0 shots per 100 possessions, while Wellington concede the most, 20.6.

![Figure 1](figures/fig1_direction.png)

**Figure 1.** Direction in the maps from passes and from tracking.

![Figure 2](figures/fig2_validation.png)

**Figure 2.** Accuracy of each model and the team scores.

## defscan

defscan is MIT-licensed and installs with `pip install git+https://github.com/KuanYan666/defscan`. From each pass's start, end, outcome and defending team, three function calls build the maps, give the survival probability of any passing lane and score every defence. `from_kloppy` reads any provider kloppy supports, and 25 tests run without data.

## Prior work

The map extends my Defensive Density work on WhoScored data. The direction-aware maps, structure model, team scores and tracking comparison are new.

## Running the analysis

```
pip install -r requirements.txt
python scripts/download_data.py
python scripts/run_all.py
python -m unittest discover -s tests
```
