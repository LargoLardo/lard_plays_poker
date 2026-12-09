<h1 align="center">Lard Plays Poker</h1>

<p align="center">
  <a href="https://lard-plays-poker.vercel.app"><img alt="play online" src="https://img.shields.io/badge/play-online-brightgreen?logo=vercel&logoColor=white"></a>
  <a href="cpp/README.md#v5-recommended-for-new-runs"><img alt="V3 model: 1B hands trained" src="https://img.shields.io/badge/V3%20model-1B%20hands%20trained-blue"></a>
  <img alt="algorithm: Linear MCCFR" src="https://img.shields.io/badge/algorithm-Linear%20MCCFR-blueviolet">
  <img alt="C++17" src="https://img.shields.io/badge/C%2B%2B-17-00599C?logo=cplusplus&logoColor=white">
  <img alt="python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-orange?logo=python&logoColor=white">
</p>

A heads-up no-limit Texas Hold'em bot that learned by playing a billion hands against itself.

Lard is trained with Monte Carlo counterfactual regret minimization (MCCFR), the
family of algorithms behind poker AIs like Libratus and Pluribus. It plays against
itself, keeps track of how much it regrets each choice it didn't make, and shifts
toward the choices that would have won more. The newest model, V3, comes from a C++
trainer that ran 1 billion hands and learned 4,033,844 decision points.

<p align="center">
  <a href="https://lard-plays-poker.vercel.app"><img alt="Playing Lard heads-up in the browser" src=".github/readme/play.jpg" width="820"></a>
</p>

## What's in it

- **Play** heads-up against Lard in the browser, starting at 100 BB. Bet with the
  presets, the slider, or by typing any size.
- **Study** Lard's preflop strategy on a 13×13 chart for any position, stack depth,
  and line. V3 can split its raises into small, pot, and all-in.
- **Arena** pits two checkpoints against each other on duplicate deals: every deal
  is played twice with the seats swapped, so the luck of the cards mostly cancels
  out. It reports BB/100 with a 95% interval.
- **Trainers.** The C++ trainer uses every CPU core on one shared node table, with
  learned card clusters and five betting actions. The original Python trainers,
  built on [pokerkit](https://github.com/uoft-cs/pokerkit), are still here.

## Against a solver

The big blind facing an open from the small blind. Red is raise, green is call,
blue is fold. The solver plays 100 BB stacks against a 2.5 BB open; Lard's chart is
for deep stacks, and its tree opens to about 2 BB.

| GTO solver | Lard V3 after 1B hands |
| :---: | :---: |
| <img alt="GTO solver strategy for the big blind facing an open" src="https://github.com/user-attachments/assets/95acaf64-fece-4b42-a582-ac05a70b3279" width="400"> | <img alt="Lard V3 strategy for the big blind facing an open" src=".github/readme/v3-bb-vs-open.jpg" width="400"> |

Lard lands on a similar shape: it 3-bets premiums and suited connectors, calls the
middle of its range, and folds weak offsuit hands. Overall it folds 37.5%, calls
41.8%, and raises 20.7%.

In a 100,000-hand duplicate match, an early V5 run, only 1M hands in, beat the
500M-hand V2 model by +135 BB/100 (95% interval +120 to +150). Part of that edge
comes from V5's extra bet sizes, which fall outside V2's tree. See
[TRAINING_REVIEW.md](TRAINING_REVIEW.md#measured-local-results) for that and other matchups.

## Models

| Model | Trainer | Hands trained | Checkpoint |
| --- | --- | --- | --- |
| V1 | Python full-game MCCFR | 10M | `checkpoints/v1.pkl` |
| V2 | C++ V4 | 500M | `checkpoints/v2.bin` |
| V3 | C++ V5, Linear MCCFR | 1B | `checkpoints/v3.bin` |

## Running it

Start the web app at `http://localhost:8000`:

```bash
npm install
npm run dev
```

Train a new C++ model. Build the card abstraction once, then train:

```bash
python cpp/run.py --model v5 --build-abstraction nodesets/cpp/v5-cards.abs
python cpp/run.py --model v5 --abstraction nodesets/cpp/v5-cards.abs \
  --iterations 10000000 --snapshot-every 1000000 --output nodesets/cpp/new-v3.bin
```

Play two checkpoints against each other:

```bash
python agent_arena.py checkpoints/v3.bin checkpoints/v2.bin --hands 100000 --seed 1
```

Run the checks:

```bash
python -m unittest discover -s tests -v
npm run test:web
npx playwright install chromium && npm run test:ui
```

## Docs

- [GUIDE.md](GUIDE.md): the web app, checkpoints, Vercel deployment,
  Python trainers, and Arena options.
- [cpp/README.md](cpp/README.md): the C++ trainers, memory, and resuming.
- [TRAINING_REVIEW.md](TRAINING_REVIEW.md): the algorithm review, model audits,
  and measured results.
