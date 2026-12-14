# rej2 head analysis: plan frozen BEFORE looking (Bluey, 22 Nov 2026, 02:11; file time 02:11:26, first full run of `rej2_heads.py` 02:12:05. An earlier version of this line said 02:25, which was a guess, not a clock reading.)

Question (README goal): which heads did RL change in a way that shows up only under a verdict?
Everything here is about READING: all six checkpoints read conversations the FINAL model wrote. It says nothing about what the pre-RL model would write.

## Primary measure and contrasts
- Measure: a head's share of its layer's write (`wnorm`), as LOG share. (Raw share is compositional: L29H5 goes 45% to 3% through RL and would drag its whole layer.)
- Only the SWAP conditions are used for the primary test: same written text, same scored tokens, same length; only the follow-up line differs. Turns 1 and 7.
  - verdict V = fb rej − fb tha (averaged over the three text arms), per item
  - instruction I = fb tha − fb neu, per item
- RL×V = V(final) − V(before-RL), per item, 34 items. Same for RL×I.
- Families: turn (1, 7) × system prompt (on, off) = 4 families of 1,024 heads.

## A head goes on LIST 1 (the target) only if ALL hold
1. RL×V beats a paired sign-flip null with max-statistic correction over the 1,024 heads (p < 0.05, 5,000 flips).
2. RL×V − RL×I is nonzero by sign-flip (uncorrected p < 0.05) and |RL×V| > |RL×I|: it is the verdict, not the instruction.
3. Same sign of RL×V in each of the three machines' item sets (12, 10, 12 items).
4. Ladder: V(s0800) − V(before) and V(s1000) − V(before) have the same sign as the final's.
An empty List 1 is a legitimate result.

## LIST 2 (RL changed it everywhere)
RL main effect on log share, averaged over the three follow-up lines, max-statistic p < 0.05, not on List 1. Report count and top 20 by size.

## LIST 3 (responds to the verdict the same before and after RL)
V passes max-statistic p < 0.05 in BOTH before-RL and final, same sign, and not on List 1. Report count and top 20.

## Secondary (exploratory, descriptive only, for the listed heads)
`wsign`, attention mass on each token class, attention entropy. Diagonal conditions (t4, own-text) and the common probe are confounded with text and length (probe lengths 3.2k/4.7k/6.2k cross the 4,096 sliding window) and are NOT used for lists tonight.

## Positive controls, run first; if they fail, stop
- Item alignment asserted across conditions, checkpoints and machines.
- L29H5 share about 45% before RL, about 3% after.
- rej1's re-checking heads (L17H18, L14H19, L28H28) gain share under rej − neu before RL too.
