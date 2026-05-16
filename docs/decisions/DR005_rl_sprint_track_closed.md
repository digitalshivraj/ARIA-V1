# DR005 - Phase 5.8.5 Verdict: RL-Sprint Track Closed

**Date:** 2026-05-15
**Status:** Final. Binding.
**Author:** Lead Architect (acting CEO mandate)

## Decision

The RL-sprint research track (Phase 5.6 through 5.8.5) is formally CLOSED.

## Evidence Base

Three independent results, mutually consistent:

1. **5.8.3** - apparent signal regressed toward zero as sample size grew
   from 9 to 25 cells (median +0.94 -> +0.29, CI straddles zero).
2. **5.8.4** - LSTM (more sophisticated architecture) was worse on every
   metric; variance +85%. More architecture did not help.
3. **5.8.5** - 5x training budget made generalisation dramatically worse
   (mean Sharpe +0.01 -> -2.09). Classic overfitting. Undertraining ruled out.

## What Is Now Empirically Excluded

- Reward function (10 variants tested; best still fails out-of-sample)
- Network architecture (small/large MLP, frame-stacking, LSTM)
- Training budget (5x made it worse, not better)
- Small-sample luck (signal did not survive scaling)

No cheap RL variable remains. SAC is explicitly deprioritised: it changes
the policy optimiser, not the information content of the state. If the
state is empty or non-stationary, SAC optimises noise more efficiently.

## What This Does NOT Conclude

It does NOT conclude that gold is unpredictable, nor that the project is
over. It concludes that *this method on this representation of this data*
has no detectable edge. Whether predictive structure exists in the
features at all is a separate, untested question - addressed by DR006.

## Consequence

All further work proceeds on the predictive-research track (DR006).
PPO code is preserved (reusable for an execution layer later) but no
further PPO edge-discovery experiments will be run.
