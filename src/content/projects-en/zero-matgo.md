---
title: "Zero-Matgo — Tree search and self-play for a card game with hidden hands"
summary: "A rules engine, a determinized MCTS and a two-level Transformer for Matgo. The first training runs failed; an audit traced it to a sign error in the search."
period: "Nov 2025 – Jan 2026"
sortDate: "2026-01-08"
category: "Game AI"
role: "Solo"
tags: ["PyTorch", "MCTS", "Self-play", "Imperfect information"]
featured: 4
repo: "https://github.com/ahnjun0/zero-matgo"
---

## Problem

Matgo is the two-player form of the Korean card game Go-Stop. I wanted to apply AlphaZero-style search and self-play to it. Three things differ from Go: **the opponent's hand and the deck order are hidden**, every turn flips an unknown card, and the payout of a win ranges from 7 to several hundred points, so win/loss alone does not describe what go/stop is about.

## Approach

- **Rules engine.** Ppeok, jjok, ttadak, bombs, gukjin conversion, go/stop and the bak multipliers, as one implementation shared by the environment, the search and the tests.
- **Determinized MCTS.** Each simulation shuffles the cards the player has not seen, deals them to the opponent and the deck, and searches that world. One tree is shared across worlds, so the visit counts average over what the player does not know.
- **Two-level Transformer.** The first level treats the 48 cards of one observation as tokens. The second runs over the player's past observations. Playing a card, choosing a floor card and go/stop each have their own policy head.
- **Self-play.** Games are searched in batches; the value target is the payout squashed with tanh.

## What happened

The training runs of December 2025 and January 2026 did not produce a working agent. I noticed the symptom then (the model would not play cards that matched the floor) and changed features, heads and loss weights without fixing it.

Before publishing the code in December 2026 it was audited end to end. The cause was a sign error in the selection step of the search: values were stored from the point of view of the player to move in each node, and selection read them without converting to the player who was choosing, so the search preferred moves that were good for the opponent. Two old checkpoints play a capturing card in 5–6% of the positions where they have the choice; uniform random play does so in 57–59%.

With the corrected search and a hand-written evaluator (no learning), the agent wins 328 of 400 games (82.0%) against random play and 251 of 400 (62.7%) against a rule-based player at 400 simulations per move. With the original selection rule the same agent wins 34.0% against random play. After the fix, three CPU training runs of about 35 minutes each, with different seeds, produced policies that play the capturing card in 74–92% of those positions and, guiding the search, win 246–258 of 400 games (61.5–64.5%) against the rule-based player. These runs are a check of the pipeline; I have not trained a large model. Repeating them without the observation history showed no measurable difference in playing strength at this scale: head to head, the networks with history won 615 of 1,200 games.

The audit also found that the temporal input had contained the opponent's observations, and two wrong capture rules in the engine. All fixes have regression tests.

## What I learned

- A falling loss says nothing about whether the targets are right. The policy loss went down while the agent learned to lose.
- Test the search without the network. A hand-written evaluator against a random player would have exposed the sign error on the first day.
- In a game of imperfect information, each observation has to be checked for what it reveals. Stacking both players' frames into one sequence leaked the opponent's hand.
