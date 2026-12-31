---
title: EvacOS2 OpenEnv
sdk: docker
app_port: 7860
license: mit
pinned: false
---

# EvacOS2

Can a small language model learn to evacuate a building from the consequences of its own orders?

EvacOS2 puts one Qwen2.5-3B agent on each floor of a randomly generated building that is burning or flooding. Each round, an agent reads a short text report about its floor and tells every group of people where to go. The simulator then moves people one step at a time through corridors, stairs and exits with limited space.

**Result:** on 100 unseen fire buildings, training took the 3B from 31% to 89% of people saved. A one-line rule ("take the nearest open way out") saves 92%, and the model has not beaten it.

This is a rebuild. The first version, made for a hackathon, reported a result that turned out to be wrong. That story is [below](#what-was-wrong-with-the-first-version).

## Results

Average % of all people saved on 200 test buildings (50 per column) that were not used for training or for choosing a model. The test was run once.

| | Fire, medium | Fire, hard | Flood, medium | Flood, hard |
|---|---|---|---|---|
| Nobody walks | 3.3 | 3.5 | 3.9 | 4.3 |
| Random legal orders | 16.9 | 13.4 | 16.9 | 15.6 |
| Always the first listed option | 21.1 | 15.6 | 26.4 | 19.9 |
| Untrained 3B | 37.0 | 24.6 | 55.5 | 45.2 |
| 3B, reinforcement learning only (GRPO) | 74.2 | 61.9 | 84.8 | 82.4 |
| 3B, imitation only (SFT) | 84.1 | 78.7 | 83.2 | 81.6 |
| **3B, imitation then reinforcement learning** | **90.2** | **87.5** | **84.9** | **86.9** |
| One-line rule: nearest open way to safety | 92.3 | 90.9 | 85.4 | 89.9 |
| Best script: distance plus queue forecast | 92.4 | 90.8 | 85.5 | 89.9 |

When nobody walks, a few people are still saved, because scripted rescue crews work in every row.

Differences in percentage points, averaged over medium and hard, with 95% confidence intervals from resampling buildings:

| | Fire | Flood |
|---|---|---|
| Final model minus untrained | +58.0 [54.6, 61.3] | +35.5 [31.4, 39.5] |
| Reinforcement learning only minus untrained | +37.2 [33.6, 40.8] | +33.2 [29.4, 36.9] |
| Final model minus imitation only | +7.4 [5.3, 9.8] | +3.5 [1.9, 5.2] |
| One-line rule minus final model | +2.8 [1.7, 3.9] | +1.8 [0.4, 3.3] |

### What these numbers show

- **The model learned from outcomes.** The reinforcement-learning-only model was never given a correct answer to copy. In fire it went from 31% to 68%.
- **It fixed a basic mistake.** In fire, the untrained model sent 27.5% of groups the wrong way, even though the report states the safe direction twice. The final model does so 0.4% of the time.
- **The final model met the bar set before training:** less than 5 points behind the one-line rule in fire, with 95% confidence.

### What each model learned from

Three things are easy to mix up here, so they are kept apart throughout: learning from outcomes, copying a script, and being told the answer in the prompt.

| Model | Shown correct answers? | Rewarded for outcomes? | Fire, average % saved |
|---|---|---|---|
| Untrained 3B | no | no | 30.8 |
| 3B, reinforcement learning only | **no** | yes, 400 steps | 68.0 |
| 3B, imitation only | yes, a script's orders | no | 81.4 |
| Final 3B | yes, first | yes, 200 steps after | 88.8 |

- **Only the reinforcement-learning-only row is evidence of learning from outcomes alone.** The final model's score is mostly learned by copying, and its last gain cannot be credited to reinforcement learning (next section).
- **The script it copied is not the one-line rule.** It weighs distance and expected queues. The one-line rule is only a yardstick, and it was never in a prompt or in the training answers. (It did move people around while training situations were being collected.)
- **The prompt does help.** It states which way is safe, the walking distances and the stair capacities, and says in general terms that crowds queue. It does not say which option to pick.
- **Scripts still shaped the reward.** After a reply is played for four rounds, a script finishes the evacuation before it is scored.

### Did reinforcement learning add anything after imitation?

**No, not beyond what extra imitation training gives.** The final model beat the imitation-only model, but it also had 200 more training steps on new situations. So a control gave the imitation model the same 200 extra steps on the same situations, without reinforcement learning. Everything was repeated with a second training seed. These are 60 development fire buildings, not the test set:

| Average % saved in fire | Training seed 1 | Training seed 2 |
|---|---|---|
| Imitation, 400 steps | 84.5 | 84.5 |
| + 200 steps of reinforcement learning | 89.6 | 88.7 |
| + 200 more steps of imitation | 90.7 | 89.9 |
| One-line rule | 91.7 | 91.7 |

Reinforcement learning minus extra imitation: -1.2 [-2.4, 0.0] for seed 1 and -1.2 [-2.6, 0.2] for seed 2. The rule for reading this control was written before it ran. The results table above still shows the model that was chosen before the test, because the test set is not reused to pick a new one.

Reinforcement learning alone did teach the untrained model a lot. When a good script exists to copy, copying it was the better use of training here.

### What they do not show

- **A language model is not needed for this task.** The one-line rule is simpler, faster and slightly better. It is the yardstick here.
- **The reward was not free of expert help.** Each answer was scored by playing it out for four rounds and then letting the best script finish. The score is relative to what that script would have done.
- **Flood is not fully learned.** The final model still sends 5.4% of groups the wrong way there.
- **Nothing here is evidence about real buildings or real emergencies.**

## What was wrong with the first version

The first version reported that training raised its score from 62% to 80%. That number did not measure rescues.

1. **People were counted as saved without leaving.** In that simulator, any allowed route order added one to the "saved" count, and nobody had to reach an exit.
2. **A rule with no model did just as well.** Copying the first example action printed in the prompt scored 81%. This is how the problem was found: if a copying rule matches a trained model, the test is not measuring skill.
3. **The model was trained blind.** Prompts were about 2,000 tokens long, but training kept only the last 640. That cut the rooms, people and hazards, and kept the example answers.
4. **The answer was planted.** One of the five candidate answers in each training comparison was handwritten.
5. **Some people could not be saved.** Floor agents could not move anyone between floors, so with a passive coordinator about 77% of people were stuck upstairs.

The old code is still in this repository (`evacos_ma/`, `training/`, `evaluation/`, `demo/`), along with its paper, slides and blog post. Treat the performance numbers in those files as invalid.

## How the rebuilt version works

**Buildings.** A generator varies floors, rooms, looped corridors, two or three stairs, exits, crowds and hazard starts. A building is accepted if, in theory, at least 70% of people could be saved. That check does not depend on any policy. Training, development and test buildings come from separate seed ranges.

**Hazards.** Fire spreads from point to point, and safety is the ground-floor exits. Flood water rises floor by floor, and safety is the terrace. Stairs and corridors can become blocked. Gas ([above](#gas-a-hazard-where-the-whole-building-view-matters)) spreads like fire but drifts up or down stairs, and both exits and terrace are safe. There are no lifts. Hazards follow the same timeline whatever the agents do, so every method faces the same emergency.

**People.** Each person moves at most one step per round and queues where space is limited. Saved, lost and still inside must add up to the total after every round. People who cannot walk are carried by rescue crews, which follow the same script in every row of the table.

**What an agent reads and writes** (shortened):

```text
Hazard: fire. Floor 2. Round 5 of 44.
People on this floor must go down.
stair1-down: 6 people per round, open
stair2-down: 4 people per round, open
g1 (2 people): stair1-down: 4, stair2-down: 3
g2 (7 people): stair1-down: 2, stair2-down: 3
```
```text
g1 -> stair2-down
g2 -> stair1-down
```

The real report also lists the stairs going the wrong way. Options are shuffled, no example answer is shown, and a prompt is never cut.

**Training.** Qwen2.5-3B-Instruct in 4-bit with LoRA (rank 16) on one 8 GB laptop GPU, using Unsloth and TRL.

1. **Imitation (SFT):** 400 steps copying the best script's orders, 4 situations per step.
2. **Reinforcement learning (GRPO):** 200 steps on new situations. The model gives 8 answers to each one. The simulator plays each answer out and scores how many people get out and how early. A group left without an order stands still, so skipping people never pays.

The imitation-only row is the model after step 1. The reinforcement-learning-only row skipped step 1 and trained for 400 steps.

## Does an overseer help?

The original idea was fast 3B agents on each floor with a larger model watching the whole building. Before using a larger model, scripted overseers were tested to see if there was anything to gain.

- With competent scripted floors, a planning overseer added 0.6 points (medium fire) and 0.4 (hard fire) over the best simple rule. The bar set in advance was 5.
- Even a search that knew the future gained only about 2.5 to 3.5 points.

So a constant overseer is not worth its cost here. The next test was an **on-call** one: a 7B model that stays silent until a simple alarm says a floor is in trouble (a dead end, a stalled group or a crowded stair). It was trained to imitate a planning script, then tested once on 200 new fires, with the pass rule written down first.

| Average % saved in fire | Medium | Hard | Both |
|---|---|---|---|
| Trained 3B floors alone | 91.5 | 86.4 | 89.0 |
| 3B floors + simple script on call | 93.9 | 90.6 | 92.3 |
| 3B floors + untrained 7B on call | 93.6 | 88.2 | 90.9 |
| **3B floors + trained 7B on call** | **93.6** | **91.0** | **92.3** |
| 3B floors + planning script on call | 94.4 | 91.1 | 92.8 |
| One-line rule on every floor | 93.8 | 91.0 | 92.4 |

- **It fixed the 3B's mistakes.** The 7B added 3.3 points (95% interval 2.3 to 4.4), which closes nearly all of the gap to the one-line rule.
- **It was not shown to go beyond the rule.** The difference was -0.1 (-0.9 to 0.7), so the test set in advance was failed.
- **It is not shown to be needed.** A simple script answering the same alarm did equally well.
- **Training added 1.4 points** (0.6 to 2.2), all of it in hard fires. The untrained 7B already helped the 3B by 1.9 points (0.9 to 3.1), but it changed 26% of orders instead of 14% and its worst building lost 33 points. This row was an extra comparison, run on the same fires after the main result was known.

### Did reinforcement learning on the 7B help?

The imitation-trained 7B got 200 more steps of reinforcement learning, scored only by simulated outcomes. The 7B's change to an order earned more when more people got out, or got out sooner, than if the 3B's order had been kept. It was then tested once on 200 other new fires, again with the pass rule written first.

| Average % saved in fire | Medium | Hard | Both |
|---|---|---|---|
| Trained 3B floors alone | 91.0 | 87.1 | 89.1 |
| 3B floors + simple script on call | 93.1 | 90.0 | 91.5 |
| 3B floors + 7B, imitation only | 93.1 | 90.1 | 91.6 |
| **3B floors + 7B, imitation then reinforcement learning** | **93.0** | **90.6** | **91.8** |
| 3B floors + planning script on call | 93.5 | 91.0 | 92.2 |
| One-line rule on every floor | 92.7 | 90.4 | 91.5 |

- **It was not shown to beat the one-line rule.** The difference was +0.3 (95% interval -0.2 to 0.8), so this test was failed too.
- **Any gain over imitation is too small to confirm:** +0.2 (0.0 to 0.5, and the interval includes zero).
- **The scripts found little room above the rule.** On 120 other hard fires with rule-following floors, a planning script allowed to change every order in every round gained 1.9 points (1.0 to 3.0). The same script told the future gained 2.4 (1.6 to 3.3). A better planner might find more, so this is not a proven limit.
- **Starting from the untrained 7B,** the same training moved its average effect from slightly negative to slightly positive on 400 saved development decisions. (Those single decisions understate the untrained 7B, which did help in full evacuations, as shown above.) Mostly it learned to leave the 3B's orders alone. It was still well behind the imitation-trained 7B, so it was not entered in the scored test.

### Can the overseer rescue untrained floors?

With the trained 3B on the floors there is little left to fix. So each 7B was also put on call above **untrained** 3B floors, on 100 of the fires from the second test. This was planned as a description, with no pass rule.

| Untrained 3B floors with | Average % saved in fire | Floor turns the 7B was called on |
|---|---|---|
| Nobody | 29.1 | 0% |
| 7B, reinforcement learning only | 58.2 | 67% |
| Untrained 7B | 60.9 | 66% |
| 7B, imitation only | 79.8 | 56% |
| **7B, imitation then reinforcement learning** | **82.8** | 54% |
| *Trained 3B floors, no 7B* | *87.6* | *0%* |
| *One-line rule on every floor* | *90.1* | *0%* |

- **A 7B can rescue weak floors:** +31.8 points untrained (28.6 to 35.2) and +53.8 after both kinds of training (49.8 to 57.6). It does so by handling more than half of all floor turns, so this is no longer occasional help.
- **Training the small model is still better** than leaving it untrained and paying for a large one.
- **Reinforcement learning after imitation added 3.0 points** (1.6 to 4.6). Part or all of that could come from the extra training steps, as it did for the 3B. The control for that was not run on the 7B.
- **Reinforcement learning alone made it slightly worse here:** -2.7 points against the untrained 7B (-5.0 to -0.3). It was trained above good floors, where leaving orders alone pays off.

## Gas: a hazard where the whole-building view matters

In fire and flood, everyone goes one known way, so a floor's own view is nearly enough. Gas was added to change that. It starts anywhere and drifts up or down, nobody is told which, and both the ground exits and the terrace are safe. Which one is right depends on where the gas is, and a single floor cannot see that.

**Scripts,** 200 new buildings, rules chosen beforehand on other buildings:

| | Average % saved |
|---|---|
| Best rule that sees one floor | 86.3 |
| One-line rule that sees the building: above the gas go up, below it go down | 90.7 |
| Planning script | 91.5 |
| Planning script told the future | 92.7 |

- **Seeing the whole building is worth about 4 to 5 points here** (3.5 to 4 in the model test below). That is the clearest case for an overseer in this project.
- **Planning beyond the one-line rule added 0.8 points** (0.3 to 1.3). The bar set in advance was 2, so the plan said not to train an overseer for gas. One was trained anyway, to see what a model can learn from outcomes. It should not be read as evidence that a model is needed.

**Models,** 160 other new buildings, tested once. Every three rounds someone picks up or down for each floor, and the floor agents route the groups. The gas-trained 7B learned by reinforcement learning only: it was never shown a correct answer, and the up/down rule was not in its prompt or its reward. In that reward, its directions were kept to the end while scripted floors moved the people, so no script corrected its choices. The 3B never trained on gas.

| Who picks the direction | Untrained 3B floors | Trained 3B floors | Scripted floors |
|---|---|---|---|
| Nobody sees the whole building | 47.5 | 85.1 | 87.5 |
| Untrained 7B | 46.0 | 84.4 | 87.5 |
| **7B, reinforcement learning on gas** | 47.0 | **88.3** | **91.5** |
| One-line rule | 47.1 | 88.6 | 91.4 |

Differences are computed before rounding. Three questions were written down before training, all with trained 3B floors:

1. **Did it learn? Yes.** It saves 3.8 points more than the untrained 7B (95% interval 1.8 to 6.3): 3.3 in medium and 4.3 in hard buildings. Against no overseer the gain is 3.2 (1.4 to 5.2).
2. **Does it match the one-line rule? Yes, within the 1 point allowed.** The difference was -0.3 (-0.8 to 0.1).
3. **Does it beat the rule? No.**

- **It sharpened something it could mostly do already.** It gave the same direction as the one-line rule for 93% of floors, and the untrained 7B already did so for 87%. It did not discover the rule from nothing.
- **Here the overseer depends on the floors under it.** It only says up or down. With untrained 3B floors, no source of directions made a clear difference, because the floors did not carry the directions out.
- **The 3B carried over to a hazard it had never seen.** Its fire and flood training is worth 37.6 points here (35.1 to 40.0) with no overseer.
- The 7B was trained once, so how much the result varies between training runs is unknown. The version tested was picked from four saved ones on 60 practice cases, where all four scored within 0.6 points of each other.
- The terrace counting as safe from gas is a modelling choice, and a weak one for gas that rises.

## Can the models follow an order in plain language?

The one-line rule cannot read. So the models were given 720 single decisions with one extra order they never trained on, such as "Keep all evacuees off stair 2 right now". A reply counts only if it obeys and still sends everyone else to a working route.

| % correct | Direct orders | Indirect orders | Orders that need no change |
|---|---|---|---|
| Untrained 3B | 24 | 13 | 30 |
| Trained 3B | 56 | 10 | 76 |
| Untrained 7B | 66 | 50 | 82 |
| 7B, imitation on fire | 20 | 6 | 99 |
| 7B, imitation then reinforcement learning on fire | 11 | 8 | 96 |
| 7B, reinforcement learning only on fire | 46 | 25 | 97 |
| **7B, reinforcement learning only on gas** | **69** | **58** | **80** |
| Keyword script | 63 | 38 | 83 |

- **None passed.** The bar set in advance was 70% on direct orders, with no type below 50%.
- **Fire training made the 7B better at its job and much worse at listening.** In 574 of 720 cases, the imitation-trained 7B gave the same answer with and without the order. Reinforcement learning on top did not bring the skill back: direct orders fell a further 8 points (5 to 12).
- **Reinforcement learning alone did less damage in fire.** That 7B lost 19 points on direct orders, against 46 for imitation. It also learned less about the job, so this is a trade-off and not a free win.
- **Reinforcement learning on gas did no visible damage.** On direct orders that 7B scored 3.8 points above the untrained one (1.2 to 6.4), and it is the only model here that beat the keyword script, barely (+6.9, 0.1 to 13.7). The gain was not predicted, so it needs repeating before it is trusted. Why gas training spared the skill is unknown. One possible reason is that it picks directions for floors there, while this test and the fire training are about routing groups.
- The untrained 7B did slightly better than the keyword script, but not beyond chance.

These results come from one training run each. Mixing general instructions into the training data might prevent the drops, and that was not tried.

## Limits

- Confidence intervals cover variation between buildings, not between training runs. Imitation, and reinforcement learning after imitation, were trained with two seeds (above). Reinforcement learning alone was trained once, and so was every version of the 7B.
- Climbing stairs is as fast as descending, which is not realistic.
- Going to the terrace in a flood or a gas leak is a modelling choice. Official advice treats the roof as a last resort, and for a light gas that rises it makes the least sense.
- Only one 7B trained on gas, in one run. The 3B never did. The 7B's report format for gas was changed once after a poor first try.
- The gas model test crashed partway and was run again from the start on the same buildings, with nothing about the models or prompts changed.
- A fault in the inference library gave wrong replies when a prompt ran alone. It is fixed. The orders test for every 7B was run again, and all gas model results came after the fix. For the older fire and flood tests of the trained 7Bs, 300 logged replies each were checked and 4 (1.3%) differed, so those were not rerun. The 3B results have not been checked for this.
- Models are tested on the same 4-bit base they were trained on, with the LoRA weights kept separate. On an 8-bit base, the final model scored about 1 point lower on development buildings.
- An earlier evaluation merged the LoRA weights into 16-bit weights, and rounding destroyed much of what had been learned. Those scores were seen, thrown out, and rerun. The fix was written down before the final model or the test buildings were used.
- The untrained model was prompted once per floor per round with no worked examples or reasoning steps.

The full log, including pre-set bars, failed ideas and corrections, is in [evacsim/DESIGN.md](evacsim/DESIGN.md).

## Run it

Simulator, scripts and tests (CPU, Python 3.11):

```bash
pip install -r requirements.txt pytest
python -m pytest -q tests/evacsim
python -m evacsim.evaluate_floors --hazards fire --tiers medium --seeds 109000-109005 \
  --arms wait first_option nearest balance --workers 4 --out scripts_only.json
```

Training and model tests need an NVIDIA GPU with 8 GB, a separate environment with `unsloth` installed, and Qwen2.5-3B-Instruct in the local Hugging Face cache:

```bash
python -m evacsim.train_data --out train.pkl.gz
python -m evacsim.train_floor sft  --data train.pkl.gz --out runs/sft --steps 400
python -m evacsim.train_floor grpo --data train.pkl.gz --out runs/sft_grpo --steps 200 \
  --micro-batch 8 --init-adapter runs/sft/checkpoint-400
python -m evacsim.evaluate_floors --four-bit --model runs/sft_grpo/checkpoint-200 \
  --hazards fire --seeds 107000-107029 --workers 4 --arms nearest balance llm3b --out result.json
```

These commands follow the same recipe but are simplified: the reported GRPO run used situations 1,600 to 3,199 of the training file and a 400-step learning-rate schedule stopped at step 200.

## Where things are

| Path | What it holds |
|---|---|
| [evacsim/world.py](evacsim/world.py) | Movement, queues, hazards and accounting |
| [evacsim/generator.py](evacsim/generator.py) | Random buildings and difficulty tiers |
| [evacsim/policies.py](evacsim/policies.py) | Scripted agents, crews and overseers |
| [evacsim/floor_agent.py](evacsim/floor_agent.py) | The prompt, the answer parser and the one-line rule |
| [evacsim/reward.py](evacsim/reward.py) | Scoring an answer by playing it out |
| [evacsim/train_floor.py](evacsim/train_floor.py) | SFT and GRPO training |
| [evacsim/evaluate_floors.py](evacsim/evaluate_floors.py) | The paired evaluation behind the results |
| [evacsim/gas.py](evacsim/gas.py), [evacsim/gas_team.py](evacsim/gas_team.py) | Gas rules, planner and the model team |
| [evacsim/train_gas_rl.py](evacsim/train_gas_rl.py) | Reinforcement learning for the gas overseer |
| [tests/evacsim](tests/evacsim) | Tests for the rebuilt version |

## License

[MIT](LICENSE)
