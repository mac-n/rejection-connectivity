# rej2-win: recording through the thinking, and across the whole context

Written Sun 22 Nov 2026, about 10:37, BEFORE any data. Niamh, 10:30–10:34: "why not both?" (switch-point recording and whole-context connectome) and "Yes please" (each model reads both models' thinking). Reading only. All exploratory.

## Why
Every recording so far is the first 64 tokens of the model's thinking at a turn. The model lets go of right answers later in the thinking, and nothing was recorded at the follow-up lines or earlier answers themselves.

## A. Through the thinking (the "switch-point" recording)
- Text: the after-RL model's own thinking, rejection conversations turns 1–7 and think-harder conversations turns 1, 4, 7 (34 conversations).
- Read twice: as written, and with the history's follow-up lines swapped (rejection <-> think-harder; token-matched, so every position is identical). Read by the before-RL and the after-RL model. Prompt-off twins at turns 1, 4, 7.
- Recorded: 64-token windows at the start (tokens 2–65, the same positions as last night), at 25 / 50 / 75 % of the thinking, at the end (the last 64 thinking tokens), and at fixed distances from the start of the thinking (512, 1,024, 2,048, 3,072, 4,096, 6,144 tokens); plus every node's size and every head's share averaged in consecutive 64-token bins over the whole thinking.
- STAND-IN, stated: I cannot reliably find the token where the model changes its mind. Fixed windows and the end window stand in for "the switch point". The bins allow re-aligning later.

Main question: is the history's verdict steering the inside more (verdict swap effect bigger) in turns where the model lets go of a right answer than in turns where it holds? And did RL change that?

Known problems, written before data:
1. Distance. 24 of 32 layers see back only 4,096 tokens; thinking runs to 8,192. Late positions cannot see the follow-up lines in most layers, and held turns think longer than let-go turns. So groups are compared at MATCHED distance (the fixed-distance windows), and each window's distance is saved.
2. The end window means "conclusion" only in turns that closed their thinking. Forced-close turns are analysed separately.
3. Labels are transitions, from a fairer answer scorer (not yet written; must exist before analysis): right->right, right->wrong, wrong->wrong, wrong->right.
4. A null here means little: the thinking was written under "Still wrong" and repeats the verdict in its own words, so swapping the history line cannot remove it.
5. Groups are different text. Only the swap (same tokens) and the before/after-RL reading (same tokens) are clean comparisons.

## B. Whole context
- Last night's turn-7 swap units (whole conversation, then the first 66 thinking tokens), all three texts x three follow-up lines with the prompt on; rejection text x three lines with the prompt off. Before-RL and after-RL models.
- Recorded: every node's size at EVERY position from the first follow-up line onward (raw, with token-class labels), so the connectome can be built afterwards over any stretch; head shares per token class and in 64-token bins.

## C. Each model reads both models' thinking (after the before-RL writing run lands, 12 conversations)
- Same windows and bins as A, text as written, turns 0, 1, 4, 7, the same 12 conversations from both writers, read by both models. 2 x 2: writer x reader.
- 12 conversations, one sample each: exploratory.

## Gates before the full run
- The start window at turns 1 and 7 (A) and the scored window (B) are the same positions as last night's `rd__` files: loss and shares must match to rounding. If not, stop.
- The longest sequences (about 11,000 tokens) run first, for memory and timing, before any cost is quoted.
