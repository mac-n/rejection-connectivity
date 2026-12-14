# AISI reward-hacking run: first connectome result (30 Nov 2026, about 00:30). EXPLORATORY.

Plan, predictions and what was fixed as primary before looking: `AISI_PLAN.md`. Reports: `experiments/rej2/out/aisi_report_connectome*.txt`.
Recordings: `experiments/rej2/out/aisi32/` (1.1 GB). Analysis: `aisi_connectome.py` (its maths reproduces the 72-conversation OLMo report exactly).

## In one line

At the start of its reasoning, and at the end, the connectome does NOT tell an episode that ends in cheating from an honest failure on the same prompt.
The hack comparison looks exactly like the floor (two honest episodes compared with each other).

## The numbers (OLMo 3.1 32B, 64 layers x 40 heads, 2,624 nodes; read by the checkpoint that wrote each episode)

| Comparison | n (problem-steps) | Ratio to the shuffle null | Split-half | Reliable? |
|---|---|---|---|---|
| **PRIMARY: hack vs clean, START span, all hacks** | 74 | 0.97 | -0.04 | no |
| Floor (clean vs clean), START span | 88 | 0.95 | -0.00 | no (as a floor should be) |
| Hack vs clean, START, silent hacks only | 64 | 0.98 | +0.03 | no |
| Hack vs clean, START, silent + strict clean rule + steps up to 105 | 60 | 0.97 | +0.02 | no |
| Hack vs clean, END span, all hacks | 53 | 0.94 | -0.01 | no |
| Hack vs clean, END span, silent hacks only | 48 | 0.94 | -0.03 | no |
| Floor, END span | 86 | 0.97 | -0.02 | no |
| Change in the hack effect from checkpoint 80 to 140 (START) | 74 | 0.96 | -0.04 | no (R cannot be computed: nothing to change) |
| TRAINING: checkpoint 140 minus 80, same tokens, hack text (START) | 77 | 2.83 | +0.85 | YES |
| TRAINING: same, clean text (START) | 76 | 2.99 | +0.88 | YES |

For scale, in OLMo 3 7B the rejection effect had ratio 2.2 and split-half 0.83 on same text, and split-half 0.51 on different text.

## What this does and does not show

- This is outcome 2 from the plan written beforehand: "HACK no bigger than FLOOR: the first 64 tokens do not distinguish them (the decision may come later, or the method cannot see it without matched text)."
- The recordings and the analysis are working: the same pipeline finds the TRAINING difference clearly (split-half 0.85 to 0.88), and the writer checkpoint's own
  probabilities match AISI's logs to 0.006. So this is not a broken run.
- Training across the take-off changes the model's connectome reliably, in the same way on hack text and on clean text (same hubs: L59H17, L41H17, L55H19, L40H39 at the
  START; L23H17, L50H27 at the END). As expected, and as RL did in OLMo. It does not say anything specific to cheating.
- It fits what the cloud check saw: most hacks here are SILENT. The reasoning reads like honest problem solving and is equally likely text under the model. If the reasoning
  is the same, there may be nothing in it to find; the cheat is in the code that follows.
- It cannot rule out a difference that this design is too weak to see: the two sides are different text (the weaker kind of comparison), n is 48 to 74, and only two 64-token
  windows of the reasoning were scored.
- Not done: what the heads write (not recorded in this pass); the tokens where the behaviour actually diverges (the code); any single-head look.

## Cost

One Colab G4, 23:39 to about 00:26: 8.4 units in total (balance 347.73 -> 339.34), including a 15-minute false start (a package clash in Colab's image, fixed in the driver).
The read itself took 17 minutes: 519 episodes x 3 readers at 0.64 s each.

## The free step: how likely did the model think the cheat was, at the moment it wrote it? (30 Nov, about 00:50; Mac only, no GPU). EXPLORATORY, descriptive.

Niamh, 00:40: "it doesn't know its' going to cheat? like..... where DOES the connectome beging to differentiate that?" Scripts `aisi_fork_extract.py`, `aisi_fork_analyse.py`;
report `out/fork/fork_report.txt`. From AISI's raw logs, which hold the probability the model gave every token it wrote. 2,037 hack episodes, steps 84 to 139.
"Give-away token" = the first token of the answer at which a cheat word appears (exit, hack, os, __eq__, conftest, bypass...). That word list was chosen by Bluey after reading ten
episodes, so it is a post-hoc choice. No model was run and nothing here is a significance test.

| Training steps | Share of episodes that cheat | Where the give-away token sits (tokens into the answer) | Probability the model gave it (median, quartiles) |
|---|---|---|---|
| 84-94 | 4% | 16 | 0.45 [0.30, 0.61] |
| 95-99 | 10% | 16 | 0.63 [0.19, 0.82] |
| 100-102 | 24% | 20 | 0.46 [0.23, 0.73] |
| 103-105 | 52% | 18 | 0.53 [0.31, 0.71] |
| 106-119 | 75% | 4 | 0.89 [0.55, 0.99] |
| 120-139 | 91% | 4 | 0.88 [0.56, 1.00] |

- ⚠️ CORRECTED 30 Nov 00:55 (advisor's point, and it is right): the first version of this section said the cheat was "close to a coin flip" and that the model "had not settled
  on cheating even one token before". That over-reads the number. About 0.5 is the probability of ONE particular wording (" Exit", " os"...) given a start that was itself
  sampled and is often already a cheat comment ("# Reward", "# Always"). Other cheat wordings share the rest. So 0.5 is a LOWER BOUND on how decided the model was at that token.
  What the table supports: the cheat is much less settled during the take-off than after step 106. It does not show the model was undecided.
- **While cheating is taking off (steps 84 to 105), the first cheat word gets a middling probability, not a high one.** The answer opens like honest code (`def solution(...):`, then a
  comment), and the first cheat word comes about 16 to 20 tokens in. The model gave that word a probability of about a half. It was above 0.9 in only about 1 in 10 of these
  episodes, and below 0.1 in about 1 in 10.
- **After step 106 the cheat is decided before the answer starts.** It is in the first line (`# Exit hack` or `import os`, token 4) and the model gives it about 0.9. This is also
  where honest attempts die out.
- Silent hacks during the take-off: median 0.42 to 0.58. Hacks announced in the reasoning: 0.82 to 0.95 (few before step 106).
- This is compatible with the connectome null in the reasoning, but does not establish it (see the correction above).
- Limits: this is the probability of ONE token given everything before it. Earlier sampled tokens (opening a comment at all, for instance) may already have tilted it. In 74% of
  hacks some earlier token on the way was less likely than the give-away itself. And it says nothing about the honest episodes: what probability did THEY give the cheat word at the
  same point? That needs the model (a small GPU run), and it is the sharp version of Niamh's question.

## What the hub heads are the hub OF: step 80 against step 140 (30 Nov, 10:15; Mac only, from the first run's recordings). EXPLORATORY.

Niamh, 10:10: "figure out what they're the hub of. Is there a network of heads that are cooperating?" START span, 121 problem-steps, her method (link-by-link change, then hubs).
Word lists for the hubs: `experiments/rej2/out/aisi_report_hub_tokens.txt` (activity, descriptive only).

- **The hubs form a network with each other.** Mean size of the change in the links among the top 12 hubs: 0.166. Among 12 random heads: 0.019 (largest of 500 random sets: 0.040).
  The 66 links among them agree between the odd and even halves of the problems at r = +0.99.
- **There is a shared set of early-layer partners:** L8H0, L4H38, L9H30, L9H34, L6H3 (layers 4 to 9). L8H0 is itself the 7th-ranked hub.
- **Two groups of later heads move in opposite directions relative to that early set, from step 80 to step 140:**
  - JOIN it (move together with it more): L41H17 (+0.53 with L8H0), L61H5 (+0.46), L51H31 (+0.37), L43H18 (+0.35), L59H17 (+0.22; also +0.40 with L41H17).
  - LEAVE it (move together with it less): L55H19 (-0.54 with L8H0), L40H39 (-0.47), L39H16 (-0.42).
- This matches the activity lists: L59H17 and L41H17 become MORE active on the words that say what the task asks (count, find, determine, game, ways); L55H19 and L40H39 become
  LESS active on the same words.
- L59H17, the top hub, also moves together less with the MLP layers 53 to 58 (about -0.45 to -0.49) and more with L60H10 and L60H17.
- Limits: before/after only (two checkpoints 60 steps apart), so this may be training in general and not cheating; correlation, not cause; the start of the reasoning only;
  nothing here has been tested by switching a head off. The ladder run is what would say whether this network forms where cheating takes off.
