---
title: EvacOS2 OpenEnv
sdk: docker
app_port: 7860
license: mit
pinned: false
---

# EvacOS2

Small language models learning to evacuate a building. One 3B model runs each floor of a randomly generated building
on fire, flooding or filling with gas. A 7B model watches the whole building and steps in when a floor is in trouble.
Orders are judged by who gets out.

It began as a hackathon project. Its main result turned out to be wrong, so I rebuilt it from the simulator up.

<p align="center"><img src="docs/media/fire-untrained-vs-trained.gif" width="820" alt="The same fire with untrained and trained 3B floor agents"></p>

<p align="center"><b>Where it is now:</b> the same unseen fire, run by the untrained 3B (39 of 97 saved) and the trained 3B
(87 of 97).<br><sub>Replayed from the orders the models gave in the final test. This is the medium fire closest to both averages, not the best one.</sub></p>

| Floors: 200 unseen buildings, % saved | Fire | Flood |
|---|---|---|
| Untrained 3B | 31 | 50 |
| **Trained 3B** | **89** | **86** |
| One-line rule: nearest open way to safety | 92 | 88 |

| Overseer, above the trained 3B floors, % saved | Fire (200 buildings) | Gas (160 buildings) |
|---|---|---|
| No overseer | 89.1 | 85.1 |
| **With the trained 7B** | **91.8** | **88.3** |
| One-line rule | 91.5 (every floor) | 88.6 (as overseer) |

**In short:** both models learned their jobs, and neither was shown to beat a one-line rule. The rules are the yardstick here. The
question was how much of the job a model can learn, and from what.

## From the first version to now

### Phase 1: a result that was too good

The hackathon version reported that training raised its score from 62 % to 80 %. Then I tried a rule with no model at
all: copy the first example action printed in the prompt. It scored 81 %. If copying beats a trained model, the test
isn't measuring skill.

**What was wrong:**

- **Nobody had to leave.** Any allowed route order added one to "saved", even if no one reached an exit.
- **The model trained blind.** Prompts were about 2,000 tokens, but training kept only the last 640. That cut the rooms,
  the people and the hazards, and kept the example answers.
- **The answer was planted.** One of the five candidate answers in each training comparison was handwritten.
- **Most people couldn't be saved.** Floor agents couldn't move anyone between floors, so with a passive coordinator
  about 77 % were stuck upstairs.

I withdrew the first version's paper, blog post, slides and brief because they report that number. They're still in the git
history. The old code and its raw results stay here (`evacos_ma/`, `training/`, `evaluation/`, `demo/`), and **the
performance numbers in them are invalid.**

### Phase 2: a new simulator, scripts first

Now people walk. Each person moves at most one step per round, queues where space is limited, and counts as saved only
after reaching safety. Saved, lost and still inside must add up after every round.

| Hazard | How it moves | Safety |
|---|---|---|
| Fire | spreads from place to place | ground-floor exits |
| Flood | rises floor by floor | the terrace |
| Gas (added in phase 9) | spreads like fire, drifts up or down the stairs | exits or terrace |

Buildings are random: floors, rooms, looped hallways, two or three stairs, exits and crowds. Stairs and hallways can get
blocked. There are no lifts. Scripted rescue crews carry people who can't walk. The hazard follows the same timeline
whatever the agents do, so every method faces the same emergency.

<p align="center"><img src="docs/media/fire-copying-vs-rule.gif" width="760" alt="Two scripts in the same fire"><br>
<sub>No model here, just two scripts in the same fire. Always taking the first listed option saves 18 of 92, the one-line rule 86. Copying doesn't work anymore.</sub></p>

Before using any model, I tested with scripts whether an overseer had anything to do.

**Setback:** it mostly didn't. In the first build the floors saved 96 to 98 % alone. After I added rescue crews and looped
hallways, a planning overseer added 0.6 points in medium fires and 0.4 in hard ones. My bar was 5. Even a search that
knew the future gained only 2.5 to 3.5. So the floors came first, and the overseer had to wait.

### Phase 3: an untrained 3B on every floor

Each round, a model reads a short report about its own floor and answers with one line per group:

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

This is shortened. The real report also lists the stairs going the wrong way. Options are shuffled, no example answer is
shown, and a prompt is never cut.

| 60 practice fires, % saved | Medium | Hard |
|---|---|---|
| Always the first listed option | 21.6 | 13.9 |
| Untrained 3B | 37.0 | 29.0 |
| One-line rule | 92.5 | 90.8 |

**Setbacks.** With numbered options it answered g1 → option 1, g2 → option 2, so the options got real names. It still
sent 20 % of groups the wrong way, although the report states the safe direction. I then let a script replace
its bad orders. That won back 36 points and still left it about 20 behind the rule, so it also chose badly among safe
options. It needed training.

### Phase 4: training the 3B

Three ways of training, all on one 8 GB laptop GPU (Qwen2.5-3B-Instruct in 4-bit, LoRA rank 16, Unsloth and TRL):

- **Imitation (SFT):** copy the orders of a script that weighs distance and expected queues. 400 steps.
- **Reinforcement learning (GRPO):** never shown a correct answer. It gives 8 answers to each situation, the simulator plays
  each one out, and the score is how many people get out and how early. 400 steps.
- **Both:** imitation, then 200 steps of reinforcement learning on new situations.

**Making the reward mean something.** Scoring one round by people saved gave almost no signal: a wrong-way order changed
the outcome in only about 10 % of situations. Now an answer is held for 4 rounds, a script finishes the evacuation, and getting
out earlier counts too. A wrong-way order then scores worse in 76 to 79 % of situations.

**Setback:** the first scores of the trained models were wrong. Merging the learned weights into the base model rounded much
of the training away. I had already seen those scores. I threw them out, kept the weights separate, and wrote the fix
down before the final model or the test buildings were used.

**The final test,** run once on 200 unseen buildings (50 per column):

| % of all people saved | Fire, medium | Fire, hard | Flood, medium | Flood, hard |
|---|---|---|---|---|
| Nobody walks | 3.3 | 3.5 | 3.9 | 4.3 |
| Random legal orders | 16.9 | 13.4 | 16.9 | 15.6 |
| Always the first listed option | 21.1 | 15.6 | 26.4 | 19.9 |
| Untrained 3B | 37.0 | 24.6 | 55.5 | 45.2 |
| Reinforcement learning only | 74.2 | 61.9 | 84.8 | 82.4 |
| Imitation only | 84.1 | 78.7 | 83.2 | 81.6 |
| **Imitation, then reinforcement learning** | **90.2** | **87.5** | **84.9** | **86.9** |
| One-line rule | 92.3 | 90.9 | 85.4 | 89.9 |
| Best script: distance plus queues | 92.4 | 90.8 | 85.5 | 89.9 |

<p align="center"><img src="docs/media/flood-untrained-vs-trained.gif" width="760" alt="The same flood with untrained and trained 3B floor agents"><br>
<sub>A flood from the final test: the untrained 3B saves 44 of 66, the trained 3B 55. The untrained one usually does worse than this (see the table).</sub></p>

- **It learned from outcomes.** With no answers to copy, reinforcement learning alone added 37.2 points in fire (95 %
  interval 33.6 to 40.8) and 33.2 in flood (29.4 to 36.9).
- **It stopped sending people the wrong way:** 27.5 % of groups before, 0.4 % after in fire. In flood it's still 5.4 %.
- **It's close to the rule, not past it:** 2.8 points behind in fire (1.7 to 3.9), 1.8 in flood (0.4 to 3.3).

The one-line rule was never in a prompt or in the training answers. It did move people around while I collected
training situations.

### Phase 5: was it really the reinforcement learning?

The best model beat imitation by 7.4 points in fire, but it had also trained 200 steps longer. So I gave the imitation model
the same 200 extra steps on the same situations, without reinforcement learning, and did everything again with a second
training seed.

| 60 practice fires, % saved | Seed 1 | Seed 2 |
|---|---|---|
| Imitation, 400 steps | 84.5 | 84.5 |
| + 200 steps of reinforcement learning | 89.6 | 88.7 |
| + 200 more steps of imitation | **90.7** | **89.9** |
| One-line rule | 91.7 | 91.7 |

**Setback:** no. Plain extra imitation did at least as well. Reinforcement learning can teach this job without examples, but when
there's a good script to copy, copying it was the better use of training. The final model stays the one I chose before
the test, because the test isn't reused to pick a new one.

### Phase 6: a 7B on call

A constant overseer wasn't worth it, so this one stays silent until a simple alarm says a floor is in trouble: a dead end, a
stalled group or a crowded stair. Then it may rewrite that floor's orders.

**Setbacks.** On saved practice alarms, the untrained 7B did no better than leaving the 3B's orders alone. On crowded stairs it
did worse, often by sending the whole floor to another single stair. None of five prompt versions fixed it, and letting it think first made it worse. So I trained it to imitate a
planning script.

| 200 new fires, % saved | Medium | Hard | Both |
|---|---|---|---|
| Trained 3B floors alone | 91.5 | 86.4 | 89.0 |
| + simple script on call | 93.9 | 90.6 | 92.3 |
| + untrained 7B on call | 93.6 | 88.2 | 90.9 |
| **+ trained 7B on call** | **93.6** | **91.0** | **92.3** |
| + planning script on call | 94.4 | 91.1 | 92.8 |
| One-line rule on every floor | 93.8 | 91.0 | 92.4 |

- **It fixed the 3B's mistakes:** +3.3 points (2.3 to 4.4), nearly the whole gap to the rule.
- **It didn't beat the rule** (−0.1, −0.9 to 0.7), which was the goal I had set, and a simple script on the same alarm did
  equally well.
- **Training added 1.4 points** (0.6 to 2.2), all in hard fires. Over full evacuations the untrained 7B did help, but its worst
  building lost 33 points. That row was added after the main result was known.

### Phase 7: can it follow an order in plain language?

A one-line rule can't read, so this is where a model should win. I gave the models 720 single decisions, each with an extra order
they never trained on, such as "Keep all evacuees off stair 2 right now". An answer counts only if it obeys and still
sends everyone else to a working route.

| % correct | Direct orders | Indirect orders | No change needed |
|---|---|---|---|
| Untrained 3B | 24 | 13 | 30 |
| Trained 3B | 56 | 10 | 76 |
| Untrained 7B | 66 | 50 | 82 |
| 7B after imitation | **20** | 6 | 99 |
| Keyword script | 63 | 38 | 83 |

**Setback:** nobody reached my bar of 70 % on direct orders, and training made the 7B much worse at listening. In 574 of the 720
cases it gave the same answer with and without the order. It got better at its job and stopped reading.

### Phase 8: reinforcement learning on the 7B

200 more steps on top of imitation, scored only by the simulator: the 7B earned more when its change got more people out, or got them out
sooner, than keeping the 3B's order.

| 200 other new fires, % saved | Medium | Hard | Both |
|---|---|---|---|
| Trained 3B floors alone | 91.0 | 87.1 | 89.1 |
| + simple script on call | 93.1 | 90.0 | 91.5 |
| + 7B, imitation only | 93.1 | 90.1 | 91.6 |
| **+ 7B, imitation then reinforcement learning** | **93.0** | **90.6** | **91.8** |
| + planning script on call | 93.5 | 91.0 | 92.2 |
| One-line rule on every floor | 92.7 | 90.4 | 91.5 |

**Setback:** +0.3 over the rule (−0.2 to 0.8) and +0.2 over imitation (0.0 to 0.5), both too small to confirm. The scripts
found little room here anyway: on 120 other hard fires, a planner gained 1.9 points over the rule, and 2.4 when told the
future. Listening didn't come back either: direct orders fell further, to 11 %.

Starting from the untrained 7B instead, reinforcement learning mostly taught it to leave the 3B's orders alone.

### Phase 9: gas, a hazard one floor can't judge

In fire and flood everyone goes one known way, so a floor's own view is nearly enough. Gas changes that. It starts
anywhere, drifts up or down without anyone being told which, and both the exits and the terrace are safe. The right way
depends on where the gas is, and a single floor can't see that.

| Scripts on 200 new buildings | % saved |
|---|---|
| Best rule that sees one floor | 86.3 |
| One-line rule that sees the building: above the gas go up, below it go down | 90.7 |
| Planning script | 91.5 |
| Planning script told the future | 92.7 |

Seeing the whole building is worth 4 to 5 points. This is the clearest case for an overseer in the project.

**Setback:** planning added only 0.8 points over the one-line rule (0.3 to 1.3), and my bar for training a model was 2. I trained one
anyway, to see what it could learn from outcomes. It isn't evidence that gas needs a model.

### Phase 10: a 7B that learned gas from outcomes alone

Every three rounds the 7B says up or down for each floor, and the floor agents route the groups. It was never shown a
correct answer, and the up/down rule was not in its prompt or its reward.

**Setbacks, all before the real training run.** My first test said the untrained 7B added nothing, but its replies were being cut after
four lines, so the top floors never got an answer. That result is invalid. The inference library also garbled replies
when a prompt ran alone. And at first only 4 of 24 training situations taught it anything, because all 8 answers scored the
same. Training then used only buildings with people on at least four floors.

| 160 new buildings, % saved | Untrained 3B floors | Trained 3B floors | Scripted floors |
|---|---|---|---|
| No overseer | 47.5 | 85.1 | 87.5 |
| Untrained 7B | 46.0 | 84.4 | 87.5 |
| **7B, reinforcement learning only** | 47.0 | **88.3** | **91.5** |
| One-line rule | 47.1 | 88.6 | 91.4 |

<p align="center"><img src="docs/media/gas-overseer.gif" width="760" alt="The same gas leak without an overseer and with the trained 7B"><br>
<sub>A gas leak with scripted floors: 46 of 81 saved without an overseer, 71 with the 7B. I picked this one because the difference is easy to see. Over all
160 buildings the 7B did better in 53, the same in 100 and worse in 7.</sub></p>

Three questions, written down before training, all with trained 3B floors:

| Question | Answer | Difference in points |
|---|---|---|
| Did it learn? | **yes** | +3.8 over the untrained 7B (1.8 to 6.3) |
| Does it match the one-line rule, within 1 point? | **yes** | −0.3 (−0.8 to 0.1) |
| Does it beat the rule? | **no** | |

- **It sharpened a skill, it didn't discover one.** It agrees with the rule on 93 % of floors. The untrained 7B already did on
  87 %.
- **It needs floors that listen.** It only says up or down, and untrained 3B floors didn't carry that out.
- **The 3B never trained on gas,** and its fire and flood training was still worth 37.6 points here (35.1 to 40.0).

### Phase 11: mixing trained and untrained

What if the floors are bad and only the overseer is good? I put each 7B above **untrained** 3B floors, in 100 of the phase 8 fires.

| Untrained 3B floors with | % saved | Floor turns the 7B was called on |
|---|---|---|
| Nobody | 29.1 | 0 % |
| 7B, reinforcement learning only | 58.2 | 67 % |
| Untrained 7B | 60.9 | 66 % |
| 7B, imitation only | 79.8 | 56 % |
| **7B, imitation then reinforcement learning** | **82.8** | 54 % |
| *Trained 3B floors, no 7B* | *87.6* | *0 %* |
| *One-line rule on every floor* | *90.1* | *0 %* |

**A 7B can rescue bad floors, but training the small model is still better** than leaving it untrained and paying for a big
one. Reinforcement learning added 3.0 points over imitation here (1.6 to 4.6). After phase 5 I don't credit that to the method: it
also had more training steps, and I didn't run that control on the 7B.

I also gave every 7B the phase 7 orders:

| % correct on direct orders | |
|---|---|
| Untrained 7B | 66 |
| Imitation on fire | 20 |
| Imitation, then reinforcement learning on fire | 11 |
| Reinforcement learning only, on fire | 46 |
| **Reinforcement learning only, on gas** | **69** |

Reinforcement learning alone did less damage than imitation, and on gas none that I could see. I didn't predict that, so it needs repeating
before I trust it.

## What I take from it

1. **Check a model against a rule with no model.** That is how the first version fell apart.
2. **Training the small model mattered most.** On its own it beats untrained floors with any 7B on top.
3. **An overseer helps when it sees something the floors can't, or has mistakes to fix.** Otherwise it adds little.
4. **Learning from outcomes works, but it was not the best recipe here.** It taught both models without a single answer to copy.
   Copying a good script got the 3B further.

## Limits

- No language model is needed for this task. The one-line rules are simpler, faster, and about as good or better.
- The intervals cover differences between buildings, not between training runs. Imitation on the 3B, alone and followed by
  reinforcement learning, was trained twice. Everything else was trained once.
- The reward in fire and flood had expert help: a script finished each evacuation. For gas, scripted floors moved the people,
  but no script corrected the 7B's directions.
- Climbing stairs is as fast as going down, which isn't realistic.
- Using the terrace in a flood or a gas leak is a modelling choice. Official advice treats the roof as a last resort, and it
  makes the least sense for gas that rises.
- The garbled-reply fault is fixed. The gas results and the orders tests of the 7Bs come from after the fix. In the older fire and flood
  tests of the trained 7Bs, 4 of 300 checked replies differed each time, so those weren't rerun. The 3B results haven't been checked.
- The gas test crashed partway and was run again from the start on the same buildings, with the same models and prompts.
- Nothing here is evidence about real buildings or real emergencies.

## Next

1. Train the gas 7B again with other seeds, to see how much the result moves.
2. Mix plain-language orders into the training, to see if a model can learn the job and keep listening.

## Where things are

- **Simulator:** [`world.py`](evacsim/world.py) (movement, queues, hazards), [`generator.py`](evacsim/generator.py) (random
  buildings), [`policies.py`](evacsim/policies.py) (scripts and rescue crews).
- **Floor agent:** [`floor_agent.py`](evacsim/floor_agent.py) (prompt, answer parser, one-line rule), [`reward.py`](evacsim/reward.py)
  (plays an answer out), [`train_floor.py`](evacsim/train_floor.py) (both kinds of training),
  [`evaluate_floors.py`](evacsim/evaluate_floors.py) (the final test).
- **Overseer:** [`oncall.py`](evacsim/oncall.py) (the alarm and the 7B's prompt), [`evaluate_oncall.py`](evacsim/evaluate_oncall.py) (its
  tests).
- **Gas:** [`gas.py`](evacsim/gas.py) (rules and planner), [`gas_team.py`](evacsim/gas_team.py) (the model team),
  [`train_gas_rl.py`](evacsim/train_gas_rl.py) (its training).
- **Tests:** [`tests/evacsim`](tests/evacsim).
- **The GIFs** are rendered from the saved orders in [`docs/media`](docs/media) with [`render_gif.py`](evacsim/experiments/render_gif.py),
  which plays them through the simulator again and stops if the score doesn't match.

## Setup

Simulator, scripts and tests (CPU, Python 3.11):

```bash
pip install -r requirements.txt pytest
python -m pytest -q tests/evacsim
python -m evacsim.evaluate_floors --hazards fire --tiers medium --seeds 109000-109005 \
  --arms wait first_option nearest balance --workers 4 --out scripts_only.json
```

Training and model tests need an NVIDIA GPU with 8 GB, a separate environment with `unsloth`, and Qwen2.5-3B-Instruct in
the local Hugging Face cache:

```bash
python -m evacsim.train_data --out train.pkl.gz
python -m evacsim.train_floor sft  --data train.pkl.gz --out runs/sft --steps 400
python -m evacsim.train_floor grpo --data train.pkl.gz --out runs/sft_grpo --steps 200 \
  --micro-batch 8 --init-adapter runs/sft/checkpoint-400
python -m evacsim.evaluate_floors --four-bit --model runs/sft_grpo/checkpoint-200 \
  --hazards fire --seeds 107000-107029 --workers 4 --arms nearest balance llm3b --out result.json
```

These are simplified. The reported reinforcement learning run used situations 1,600 to 3,199 of the training file and a 400-step
learning-rate schedule stopped at step 200. The gas model test ran on a rented 24 GB GPU.

## Not in the repository

Trained weights, raw logs, training data and my working notes are kept locally.

## License

[MIT](LICENSE)
