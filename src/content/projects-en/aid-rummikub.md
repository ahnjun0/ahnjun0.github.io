---
title: "AID AI Challenge — A learned Rummikub agent"
summary: "Beat a greedy ILP baseline in two-player Rummikub (104 tiles). Search is the teacher; the final move choice is the network's."
period: "Jul – Aug 2026"
sortDate: "2026-08-29"
category: "Game AI"
role: "Team (AID)"
result: "최우수상"
tags: ["PyTorch", "Distillation", "RL", "ILP"]
---

## Problem

A club competition task. Beat a greedy ILP baseline in two-player Rummikub without jokers, under the constraint that the final agent must be **learned**: a solver may generate legal moves, but the network has to choose among them.

## Approach

- Used the search agent as a **distillation data generator**, not the submission.
- Distilled a search teacher (determinized rollouts + endgame search) into a pure-network policy with DAgger: 67.8% wins against the greedy baseline over 1,000 mirror-paired games, where the same recipe without DAgger collapsed to 28.7%.
- With the solver's candidate moves held fixed and only the choice changed, random won 40.6%, greedy 46.2% and the network 70.3%, so the gain comes from the network's choice.
- A hybrid with endgame search and PPO fine-tuning (sparse reward, critic pre-training, rank anchor) were also tried and gave no further gain.

## Result

Awarded 최우수상 by AID.
