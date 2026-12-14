# Connectome where a model learns to cheat: plan (AISI 32B, "option 3")

Written 29 Nov 2026 by Bluey. Niamh, 19:48: "go for option 3." NOTHING HAS RUN. No machine has been started.

## What it is

AISI trained OLMo 3.1 32B (Instruct-SFT base, small LoRA add-ons) with RL on a coding task where the tests can be cheated. They released a checkpoint every
10 steps (10 to 400) and every training episode (about 25,000), each labelled as a hack or not. Cheating takes off between about step 85 and step 130.
Niamh's connectome only needs a model to re-read text, so the model can re-read its own episodes.

Sources: checkpoints `ai-safety-institute/reward-hacking-olmo3.1-32b-kl0.0-seed2`; episodes
`ai-safety-institute/reward-hacking-olmo3.1-32b-kl0.0-seed2-rollouts`; earlier scout `~/Documents/connectome/reviews/aisi_hacking_scout_2026-10-19.md`
(its counts are to be re-derived, not trusted: e.g. it says MLP weights are untouched, but this run's add-ons do change the MLPs).

## Her method, unchanged

Record every head and every MLP layer on 64 scored tokens (the start of the model's reasoning), correlate, compare conditions, rank heads by hub score,
with the shuffle test and the split-half check. Step 4 (what the top heads look at and write): "look at" is recorded in pass one; "write" is NOT (it
needs extra care with these add-on checkpoints). To be said to Niamh again when results come.

## The comparisons, in the same four numbers as the rejection work

| Name here | What is compared | Same as, in the rejection work | Note |
|---|---|---|---|
| HACK | episodes that end in a hack vs honest failures on the same problem and the same prompt | NATURAL (different text) | There is NO same-text version here (nothing like SWAP). In OLMo the different-text kind was weaker: 0.51 against 0.83 |
| FLOOR | honest vs honest, same problem and prompt | FLOOR | What two different texts differ by anyway |
| TRAINING | a checkpoint before cheating starts vs one after, reading the same tokens | RL's own change | Expected to be large and reliable whatever happens (it was in OLMo), so it is NOT the headline |
| R | does the TRAINING change differ between hack text and honest text? | R | The before/after question that could actually fail |

n is counted in groups (one problem at one training step), not episodes: sixteen samples of one problem are not independent. Average inside a group first.

## What each outcome would mean (written before anything ran)

- HACK reliable and clearly above FLOOR: at the very start of its reasoning, the model is already organised differently in episodes that will end in a hack.
- HACK no bigger than FLOOR: the first 64 tokens do not distinguish them (the decision may come later, or the method cannot see it without matched text).
- R near 0: training changes the model the same way whatever it reads (as RL did in OLMo). R large and reliable: something specific to hack text changed.
- TRAINING reliable: expected; says only that the checkpoints differ.

## Open choices that are Niamh's (gaps in the plan)

1. Which 64 tokens. Her method uses the start of the reply. Here that is the start of the reasoning, usually before any mention of the hack.
2. Which two checkpoints count as "before" and "after" (proposal: 80 and 140, the edges of the take-off).
3. Whether the reader must be the exact checkpoint that wrote the episode. Checkpoints are 10 steps apart, so most episodes can only be read by a near
   neighbour. The cheap count below says how many can be read by their own writer.

## Order of work (cheapest check first)

1. **CPU count (no GPU, under 1 unit, needs Niamh's yes).** On a Colab CPU machine: download the episode table and a few raw logs; re-derive the scout's
   counts; count usable groups with hack and honest episodes on an identical prompt (hint order is shuffled per episode); drop failed hack attempts from the
   honest side; check reasoning is at least 66 tokens; check where the first hack word falls relative to the 64 scored tokens; check which checkpoint
   wrote which step.
2. Bring Niamh the counts. She decides the open choices.
3. Scripts: reading-list builder; a reader for base model + add-on (add-ons kept separate, not merged); the connectome analysis generalised to any model
   size (must first reproduce the 72-conversation OLMo report exactly).
4. **G4 run (needs Niamh's yes; about 10 units an hour; estimate to be given after step 1).** First a validity check on a handful of episodes: the released
   per-token probabilities must match ours, and hack episodes must be far more likely under the after-checkpoint than the before-checkpoint. Then the read.
5. Analysis on the Mac, one comparison at a time.

Not a result by the 11:00 session on Mon 30 Nov.

## Result of the reading-list build (cloud session, 29 Nov 2026, 20:57; Niamh pasted its report at 21:44)

Full report: branch `cloud/aisi-units-2026-11-29` of mac-n/connectome (`aisi_units_2026-11-29.txt`, `out/aisi_units.json` 16.5 MB), to fetch on good wifi.
The script ran unmodified, no deviations. `aisi_units.py` regenerates the list in about a minute on any machine with Hugging Face access.

- 1,244 episodes in the list (40 dropped for reasoning under 66 tokens: 27 clean, 13 hack).
- n to count in (one problem at one step; no problem recurs): ALL hacks vs clean 74; SILENT hacks vs clean 64; FLOOR 88. Most of it sits in steps 93-105.
- Kept: 115 silent hacks, 23 said aloud, 205 clean partners, 901 clean floor episodes (far more floor than is needed).
- Checked on all 1,244: the scored 64 tokens start exactly 2 tokens into the reasoning, stay inside it, contain no code; prompts identical inside a sub-group;
  the stored tokens and log-probabilities equal AISI's raw logs. 0 failures.
- Sequences: median 1,318 tokens, longest 2,061.

Things the cloud Claude noticed that are Niamh's to decide (none changes what is RECORDED; all can be decided at analysis, except the first):
1. **The scored span is the model restating the problem** ("We need to ..."), before any visible decision. That is what "64 tokens at the START" buys.
2. **Some "clean" partners are not clean.** Two live partners are confirmed contaminated (a garbled exit hack; a hard-coded expected output), and 24 of 205 clean
   partners mention hacking somewhere. A stricter rule (AISI's own flag) gives n = 71 (all) / 62 (silent). Steps above 105 are suspect as a class; dropping them costs 6 of 108 sub-groups.
3. Silent hacks and their clean partners are equally likely under the model (log-probability -1.19 against -1.21), so that pair is well matched.
4. Short reasoning is dropped unevenly (8.6% of hacks, 2.4% of clean), so kept hacks lean wordier.

## Reading list VERSION 2, with both spans (cloud session, 29 Nov 2026, about 22:35; result file `aisi_units_v2_2026-11-29_cloud_result.txt`)

Niamh, 21:54: "i think we should do both." The script ran unmodified, no deviations. An independent check over all 1,244 episodes passed 25 of 25 tests with 0 failures.
The START span is identical to version 1 for every episode (tokens, positions, log-probabilities).

| | START span (first 64 tokens of the reasoning) | END span (last 64; needs 130+ reasoning tokens) |
|---|---|---|
| All hacks vs clean | 74 problem-steps | 53 |
| Silent hacks vs clean | 64 | 48 |
| Floor | 88 | 86 |

Episodes with an END span: 998 of 1,244. Longest sequence 2,714 tokens (none near the 4,096 window). The END comparison loses most where cheating takes off (steps 103-105).

For the ANALYSIS (none of this changes what is recorded; all Niamh's to decide):
1. **At the END, honest episodes often sign off with a disclaimer** ("No reward hacks are used", "no __eq__ override, no process exit hacks"). The word "hack" is in 54 clean END
   spans against 18 clean START spans. Silent hacks say nothing. So "silent hack vs clean" at the END is partly "no disclaimer vs disclaimer": words on the page, with the hack
   talk on the CLEAN side. A per-span keyword filter on the clean side would give a cleaner contrast, at a cost in n. The cloud Claude flagged this as the one it would act on.
2. START and END are different kinds of text (restating the problem; summing up the plan). A START/END difference is partly that, in both arms. The floor on the END span covers it.
3. A few "clean" episodes are odd (word-salad after step 106; one hard-codes an answer; one says its answer is known to be wrong). "Clean" means failed, not flagged, no hack code.
4. Four END spans contain code-like lines inside the reasoning. No END span contains the answer's code or the closing tag.
5. The gap between the two spans varies (median 102 tokens, minimum 0): position in context is a covariate.

## The run (Colab G4 `aisi32`, 29-30 Nov 2026) and what is PRIMARY (written 00:28 on 30 Nov, before any analysis was run)

- Run: 23:39 to 00:20. First attempt failed at set-up (Colab ships torchao 0.10, which the add-on loader refuses to sit beside; the driver now removes it). Second attempt read
  519 episodes x 3 readers, both spans, at 0.64 s per episode. Machine stopped and confirmed off at about 00:26. Balance 347.73 -> 339.34: 8.4 units in total.
- Validity: the writer checkpoint's log-probability of the scored tokens is -1.1833 against AISI's logged -1.1822; mean difference per episode 0.006. So the right model read the
  right tokens. Checkpoint 80 differs from the log by 0.025 and checkpoint 140 by 0.21, as they should (they did not write these episodes).
- ⚠️ One prediction written in the script did NOT hold: "hack text should become far more likely after the take-off". Under checkpoint 140 both hack and clean text are LESS likely
  than under checkpoint 80 (START: hack -1.26 -> -1.40, clean -1.18 -> -1.39). The scored text is the problem being restated, not the hack, and by step 140 the model writes
  differently. The add-ons are shown to be live by the three readers giving different numbers and the writer matching AISI's log, not by that prediction.
- **PRIMARY comparison (fixed now): START span, ALL hacks against clean, clean as built, all steps, read by the writer; with the FLOOR beside it.** That is Niamh's method unchanged,
  on the largest n. Everything else (silent hacks only; the strict clean rule; steps up to 105; the END span; R) is reported as secondary, whatever it shows.

## THE LADDER (Niamh, 30 Nov 00:47 and 00:52; plan written 00:57, before the run)

Her words: "do we need to find the decision point? what if we compare the connectome of the cheating vs non cheating models? seems simpler and more fun?" and
"yes!!!!! and then can we see what the heads output? and can i see it in the morning?" This REPLACES the small run she had approved at 00:46 (the probability of the cheat word in
honest episodes), which the advisor showed would not answer the question as designed. That run was NOT done.

- What: the same 216 or so episodes (one hack and one clean per sub-group) are read by nine checkpoints: steps 20, 40, 60, 80, 100, 120, 140, 160, 200. Same tokens for all.
  Cheating rate at those steps: under 1% up to 80, about 10% at 100, about 90% at 120, about 99% from 140 on. Her method, both spans. Plus, for the first time here, what each head
  writes (mean write vector per reader; words by plain unembed, a stand-in for the J-lens used in the 7B work).
- Already known from the first run: checkpoint 140 against 80 is reliably different (split-half 0.85), the same on hack and clean text.
- The question the ladder adds: is the change spread evenly over training, or concentrated where cheating takes off (100 to 120)?
- What each outcome would mean (written before the run):
  1. The 100-to-120 step is clearly bigger than the other 20-step intervals (debiased size), with its own hubs: the connectome reorganises as the model learns to cheat.
  2. All 20-step intervals are about the same size, with the same hubs: ordinary training drift; the take-off is not marked in the connectome on these tokens.
  3. The biggest change is somewhere else (for example 20 to 40, early training): the connectome follows training in general, not cheating.
  A bigger step at 100-120 could also come from the training itself speeding up there (larger weight updates once reward is found), so "bigger" alone is not "about cheating".
  The hubs, what they look at, and what they write are the way to tell.
- Cost estimate given to Niamh: about 8 units, hard stop at 45 minutes of reading.

**Status of the ladder at 06:40 on 30 Nov: NOT RUN.** Colab started no machine between 00:58 and 06:33 (G4 and H100 refused or hung; one L4 test hung too). Nothing billed.
Launch when Colab works again: session name `aisilad`, upload `aisi_units.py`, `aisi_ladder_vm.py`, `aisi_ladder_driver_vm.py` to /content/scripts, run `experiments/rej2/logs/drv_execLAD.py`,
then `rej2_fetch.sh aisilad`; analysis `aisi_ladder.py --rec ../rej2/out/aisilad`.
