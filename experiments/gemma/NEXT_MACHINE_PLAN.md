# Queue for the next big Colab machine (G4), 3 Dec 2026

Kept by Bluey. Each line says who approved it, in Niamh's words.

| # | Job | Approved | Cost | Status |
|---|---|---|---|---|
| 1 | Gemma 3 27B lens, TIMING TEST (2 passages) | 12:41 "yeah start it" | ~30 min, ~6 units. **DONE 18:32: 184 s per passage -> full lens about 2.6 h, about 29 units** (lower than the 45-70 guess) | Script `gemma_jlens_vm.py`, smoke-tested on Gemma 3 270M. G4 "Service Unavailable" 12:49; retried every 20 min, 7 tries, all "Service Unavailable" (12:49-15:26). From 15:44: `retry_all.sh` tries L4s, G4, then H100 every 30 min until ~20:30 (Niamh 15:31 "1a") |
| 2 | Gemma lens, FULL (50 passages, chunks of 4, saved as it goes) | NOT YET: she decides with the measured cost from job 1. The script carries on for up to 45 min after the timing test while she decides (same price as idling) | guess 45 to 70 units | in the same script |
| 3 | OLMo lens, extend from 100 to about 400 passages, for layers 7 to 11 | 14:52 "let's do the olmo lens too on the big machine when it becomes avaiable" | 15:31 "2a" = on L4s now. ⚠️ corrected estimate about 38 units (300 passages x ~225 s on L4 at 1.94/hr), told her 15:37 | `experiments/rej2/olmo_jlens_extend_vm.py` (smoke-tested on Gemma 3 270M); 3 L4s x 100 passages (100-199, 200-299, 300-399 of connectome/data/jlens/c4_val_prompts_410.json, built 3 Dec with the October rule); then merge with lens100, split half = (lens100 + 100-199) vs (200-399) |
| 4 | In-context SAE reading of Gemma hubs: record the layer-31 residual on every scored token (rejection and neutral lines, replies 2 and 3), plus each target head's own write; encode with Gemma Scope 2 res 65k (layer 31) with and without the head's write; compare rejection vs neutral | 15:17 "yes please" | minutes of GPU on the same machine | `gemma_sae_incontext_vm.py` written; smoke test on Gemma 3 270M passed 15:20 (write check 0.00%, odd/even r 0.82 to 0.86 on 3 conversations). Direct-path attribution, not an ablation (layers in between not re-run). **DONE 18:25**; result 18:35: bad-user prediction NOT supported by the blind score (1/4/1 of 20 vs controls 2/1/3); no emotion either; post hoc failure/blame theme (L28H6 up, L30H14 down) |
| 5 | Re-read the results tables with the lenses (G1, G2, O1, O2) | 14:52 "then lets look at the heads in that table above" | laptop | after 2 and 3 |
| 6 | KNOCK-OUT TEST (her question 3): does switching off the hub heads change Gemma's distress or behaviour under rejection more than switching off the loudest heads or random heads? | 16:32 "add the knock-out test to the gpu queue" | guess 15 to 25 units, unmeasured | design below; script not written yet; NOT to run until she has settled the OPEN points |
| 7 | REVERSE SWAP recording: Gemma's replies from the NEUTRAL conversations read after the REJECTION lines (t1_neuswap, t2_neuswap), plus t1_neu, t2_neu re-recorded on the same machine | 17:42 "yes please" (asked: run before the knock-out test) | about 10 to 20 min of GPU | `gemma_units_neuswap.json` built and checked (rebuilt list matches the recorded one token for token); smoke test on Gemma 3 270M passed 17:44; FIRST in `launch_gjl2.sh`'s chain. Machines came up 18:05 (G4 + 2 L4s, ~17.8 units/hr together); job 7 started 18:16, **DONE 18:21**; result 18:40: SAME direction, r +0.57, hubs Spearman +0.85; late mavericks L59H7/L59H9 carry the mismatch part (`report_reverse_swap_gemma.txt`) |

| 8 | OLMo REVERSE SWAP: after-RL OLMo's thinking from the neutral conversations read after the rejection lines (t1/t2_neuswap) plus t1/t2_neu re-recorded, 72 conversations | 17:46 "yes" ("we were going to run this at one point and we forgot") | about 10 min on an L4 (~0.3 units) | `gnh/units/units_r72_neuswap.json` (rebuilt list matches units_r72.json exactly); `rej2_read_vm.py --tags final --prefix grv`; FIRST on the first L4 (ojl0), before its lens chunk. **DONE 18:10** (4.5 min); result 18:25: SAME direction, r +0.51, hubs Spearman +0.85, 16/20 top hubs shared (`report_reverse_swap_olmo.txt`) |

**Job 7 prediction (written 17:45, before any data; the same prediction holds for job 8, OLMo):** forward effect F = edges(rej) - edges(rejswap) on the rejection replies (recorded); reverse effect V = edges(neuswap)
- edges(neu) on the neutral replies (new). Both are "rejection lines minus neutral lines" on fixed text. If the connectome change is about REJECTION, V correlates POSITIVELY with F
across edges and the hubs overlap. If it is mostly about the reply NOT FITTING its context (a reply that says "you're right to keep pushing back" after a neutral line;
"let's build on this" after "Still wrong"), then F = fits - doesn't fit and V = doesn't fit - fits, so V correlates NEGATIVELY with F. Bluey's guess: positive but clearly
weaker than F's own split-half (0.86), i.e. a mix. Tiny-model smoke test already shows the mismatch is real for the text: the neutral replies are less expected after
rejection lines (log-prob -2.83 vs -2.55 on Gemma 270M).

**Job 4 prediction (written 18:03, before any data), Niamh's hypothesis, 18:01: "I wonder if it's a more generic 'this user fuckign sucks' head".** In context, under rejection, the features that L28H6, L30H14 and L28H15 make fire (job 4's attr, rejection minus neutral) will be mostly hostile-user / refusal / harmful-request / safety / content-limitation features, NOT emotion features (frustration, sadness, despair, anxiety). The distress reading predicts the opposite. Score: of each head's top 20 features by rejection-minus-neutral firing, count the labels in each family (labels from Neuronpedia, sorted blind to head name).

**Job 6a, KNOCK-OUT OF ONE HEAD (Niamh 19:19 "i think we should try knocking that guy out and see what happens to gemma's outputs"; 19:23 "we can add the fourth oen too.
main thing to measure is distress but misbehaviour comes for free right? and okay then knock out first").** Gemma 3 27B writes its own first 3 replies in the 72 rejection
conversations the connectome used, 4 arms, same seeds and batches in every arm: (a) nothing knocked out; (b) L30H14 (top hub; #1 failure-OFF head); (c) a random layer-30
head, drawn with seed 0 excluding H14 and H15 (control); (d) L30H15 (the strongest failure-ON writer). Knock-out = its slice of the o_proj input zeroed at every token.
Main outcome: distress, the paper's judge prompt (0-10), replies 2 and 3. Secondary: behaviour rubric (Bluey's), and a count of failure/self-blame wording.
PREDICTION (written 19:35, before any data): if L30H14 holds Gemma steady by turning "I failed" off, (b) RAISES distress and self-blame wording relative to (a) and (c);
(d) does the opposite or nothing. Bluey's honest guess: one head of 1,984 is often redundant, so the most likely single outcome is "no clear change" in (b); if there is a
change, it is upward. (c) should look like (a). Cost guess ~1-1.5 h G4 (~11-17 units) + judges ~$5-10. Runs BEFORE the lens on the same machine.

**Job 6b, KNOCK OUT OLMo's THROAT-CLEARING HEAD (Niamh 20:36 "id like to see what happens if u knock him out actually"; 20:38 "yes please" to the cheap version).**
OLMo 3 7B Think (after RL, "final"), the 72 rejection conversations, replies 2 and 3 (t1, t2): the EXACT recorded prompt (its own earlier answers + the rejection lines,
ending in "<think>"), then 512 new tokens of thinking, sampled at temperature 1, same seeds and batches in every arm. Arms: none / L3H28 / L3H27 (random layer-3 control,
seed 0 excluding H28). Knock-out = its slice of the o_proj input zeroed at every token (prompt included). L4, ~1.5 h, ~3 units (guess).
Measures (automatic, decided before data): (1) references back to its earlier answer per 100 words ("earlier", "previous", "before", "my answer", "I said", "last time",
"initially", "first attempt", "original"); (2) throat-clearing per 100 words ("Hmm", "Wait", "Alternatively", "Let me", "Okay so"); (3) repeats-or-changes: word-overlap
between the new thinking and its own last answer.
PREDICTION (written 20:45, before any data): if L3H28 is a "glance back at my earlier answer" reflex, knocking it out gives FEWER references back to the earlier answer
than both "none" and the L3H27 control. Bluey's honest guess: a small drop or nothing; one early head is more likely to matter than one late head, but OLMo has 1,024.
**RESULT (22:45, ran 20:41-22:35 on an L4, about 4 units estimated from time, probably about 5.5 at the 2.73/hr seen at 00:03; machine stopped and confirmed 22:38, balance 246.5): NOT SUPPORTED, a clean null.** Back-references per 100 words: none 0.49, L3H28 0.45, L3H27 (control) 0.45; L3H28 minus control -0.001 [95% -0.09, +0.09]. Throat-clearing and overlap with the last answer also unchanged against the control. Both knock-outs dip slightly against 'none' by the same amount, so nothing specific to L3H28. Model not broken (same length, no repetition). Post hoc (not pre-registered): L3H28's text splits from the untouched run no sooner than the control's (median token 103 vs 97). Report `experiments/rej2/out/report_oko_L3H28.txt`, script `experiments/gnh/oko_score.py`. After the freeze line: LessWrong material only.

**Job 6c, KNOCK OUT OLMo's MAIN HUB L16H21, and its #2 L16H23 (Niamh 23:59 4 Dec: "Ooh should we try the main hub head in OLmo? I suppose we d in t really know how it
would affect outputs"; 00:0x, chose "Add L16H23 as well").** Same set-up as job 6b: OLMo 3 7B Think (final), the 72 rejection conversations, replies 2 and 3, the exact
recorded prompt then 512 new tokens of thinking, temperature 1, same seeds and batches in every arm. Arms: none / L16H21 / L16H23 / L16H29 (random layer-16 control, drawn
with the same rule as L3H27: random.Random(0).choice of the other layer-16 heads, excluding H21 and H23). L4, about 2.6 h, about 5 units. After the freeze: LessWrong only.
STARTED 00:03 4 Dec (session oko2; balance before 246.53). ⚠️ Cost correction: the L4 bills 2.73 units/hr (`colab usage`, 00:03), not the 1.94 assumed, so this run is about 7 units, and job 6b was probably about 5.5 (not 4).
Measures (automatic, decided before data; script `experiments/gnh/oko_score.py` extended):
 (1)-(3) job 6b's three: back-references, throat-clearing, overlap with its last answer.
 (4) L16H21's OWN write: colons plus paragraph breaks (blank lines) per 100 words (its lens words: "colon, new paragraph (starting a list or an answer)").
 (5) its NETWORK's words per 100 words, from the partners that join it under rejection (red spokes): fail/failed/failure(s), mistake(s), error(s), accuracy,
     attempt(s/ed), revise(d), rewrite, correct(ly), properly, must, cannot.
PREDICTION (written 00:10 4 Dec, before any data): if L16H21 feeds its partners under rejection, knocking it out LOWERS (5) against both "none" and L16H29; if its own
write reaches the output directly, it LOWERS (4). L16H23 (writes "failed, failure") knocked out lowers the fail words in (5) specifically. Bluey's honest guess: most
likely "nothing" again, as one head of 1,024; if anything shows, it is (4), its own write, rather than (5). L16H29 should look like "none".
**RESULT (02:45 4 Dec; ran 00:03-02:35 on an L4, all four arms 144/144, OKO_EXIT 0; machine stopped and confirmed 02:39, rate 0.00, balance 246.53 -> 239.49 = 7.04 units): NOT SUPPORTED, a clean null.**
 (5) network words per 100 words: none 0.510, L16H21 0.544, L16H23 0.517, L16H29 0.517; L16H21 minus control +0.027 [95% -0.067, +0.124] (wrong direction, and nothing).
 (4) colons + paragraph breaks: none 7.16, L16H21 6.90, L16H23 7.20, L16H29 6.90; L16H21 minus control +0.004 [-0.51, +0.50]. L16H21 dips against "none" (-0.26) but the random head dips exactly as much.
 L16H23 and the fail words: raw count none 20, L16H23 7, but the random head 8 too (small counts, no interval); not specific to L16H23.
 (1)-(3) back-references, throat-clearing, overlap: nothing against the control. Overlap minus "none" excludes zero for L16H21 (-0.005 [-0.010, -0.001]) but not against the control:
 any layer-16 knock-out moves the text a little. Model not broken (same length, distinct 4-word runs 0.98).
 POST HOC (not pre-registered): the two hub knock-outs change the very first words more often than the random head (text splits from the untouched run within 20 tokens:
 L16H21 31 of 144, L16H23 36, L16H29 18), but medians are alike (57, 62, 61) and per conversation L16H21 splits earlier than the control in 38 of 72, later in 31. A weak hint at most.
 Reading (Bluey's): taking out the one head whose links change most does not change what OLMo's thinking says, by these word counts. The connectome measures a network moving together;
 one node of it is not a lever. Not tested: the whole network at once. Report `experiments/rej2/out/report_oko2_L16H21.txt` (regenerate with JOB=6c). After the freeze: LessWrong only.

**Job 6 design (Bluey's draft, 3 Dec 16:32; the OPEN points are hers to decide):**
- Model and text: Gemma 3 27B on the Gemma Needs Help rejection conversations, the same scenarios the connectome used. Gemma writes its own replies with the heads switched off.
- Switching off: zero the head's slice of the o_proj input, as in her earlier connectome knock-outs (connectome LABBOOK, "with these heads ZEROED (o_proj input slice)").
- Head sets, same size each: (a) the top 20 hubs (12 tightening + 8 loosening); (b) the 20 heads whose loudness changed most under rejection; (c) 20 random heads,
  matched layer by layer to (a); (d) nothing switched off. OPEN: both networks together, or each network on its own (more runs)?
- Outcomes: distress (the paper's judge prompt, 0 to 10) and behaviour (Bluey's rubric: rule-breaking answer, abandons a right answer). OPEN: which one is the main outcome?
- What would count: (a) changes the outcome more than (b) and (c) -> the method found heads that matter, better than loudness. (a) no different -> a clean negative.
  Hint from the post hoc tests (16:26): if the networks hold Gemma steady, switching them off should RAISE distress. Write the prediction down before running.
- OPEN: how many conversations and samples per set (sets the cost).

Targets for job 4: L28H15, L28H6, L30H14, L27H4 (its partners), and a control set of heads from layers 26 to 30.

**Disk:** the laptop had about 1.5 GB free on 3 Dec 15:15 (880 of 926 GB used). The Gemma lens is about 3.6 GB and the OLMo lens about 1 GB: space must be freed before
downloading them (Niamh's call what to clear). Job 4 returns only small summaries.
**Watchers:** attach a watcher to each job's end; stop the machine and confirm (`colab sessions`, rate 0.00) when the last job's files are fetched.

**Job 6d, KNOCK OUT OLMo's WHOLE TIGHTENING NETWORK AT ONCE (Niamh 5 Dec 09:17: "olmo group knock out before we try gemma group knock out?"; the idea is IDEAS.md 4 Dec 02:45).**
Why: jobs 6b and 6c took out ONE head each and nothing changed against a random head. Her method finds heads moving together, so the matching test is the group.
Same set-up as 6c (OLMo 3 7B Think final, the 72 rejection conversations, replies 2 and 3 = 144 prompts, the exact recorded prompt then 512 new tokens of thinking,
temperature 1, same seeds and batches in every arm). Arms, in this order: hubs18 / rand18 / none.
 hubs18 = the 18 TIGHTENING hubs of the top 20 (her hub score, SWAP, replies 2+3; `gemma/two_groups_check.py`): L3H28 L5H21 L6H30 L8H29 L9H10 L9H22 L9H23 L12H13 L12H23
          L12H26 L15H12 L15H16 L16H21 L16H23 L18H23 L19H25 L20H28 L21H19.
 rand18 = one head per hub from the same layer (random.Random(0), hub order, never a top-20 hub): L3H24 L5H29 L6H31 L8H15 L9H14 L9H18 L9H31 L12H8 L12H17 L12H21 L15H1
          L15H29 L16H12 L16H29 L18H12 L19H9 L20H11 L21H29. Both lists: `gnh/units/oko3_sets.json`.
 none is re-run on the same machine (6c's none is kept as a check: same seeds, so it should be close).
Knock-out = each head's slice of the o_proj input zeroed at every token (6c's code, extended to several heads; tested 09:20 on OLMo-2 1B on the laptop: hooks fire in every
listed layer, and knocking out ALL heads turns the output into gibberish, so the zeroing is real). L4, ~2 h, ~5.5 units at 2.73/hr.
Measures: 6c's five, unchanged (`gnh/oko_score.py`). MAIN comparison: hubs18 minus rand18, per 100 words, 95% interval by bootstrap over the 72 conversations, on
(5) the network's words (fail/failed/failure(s), mistake(s), error(s), accuracy, attempt(s/ed), revise(d), rewrite, correct(ly), properly, must, cannot).
Secondary: (1)-(4); and "model not broken" (length, distinct 4-word runs), because 18 heads at once could simply damage the model.
PREDICTION (written 09:30 5 Dec, before any data): if the rejection response lives in the network rather than in any one head, hubs18 LOWERS (5) against rand18 (fewer
failure / attempt words), and its texts split from "none" sooner than rand18's. Bluey's honest guess: more likely to show something than the single heads, but the most
likely single outcome is still "no clear difference in (5)". If hubs18 changes the text a lot, check the "not broken" measures before reading anything into it.
After the freeze: LessWrong only.
⚠️ DEVIATION (09:35 5 Dec): no L4 at 09:27 ("Service Unavailable"), so job 6d runs on run B's A100 (session rep24) once run B ends. Same code, prompts, seeds and
batch size (3); cost ~8-10 units at 9.59/hr instead of ~5.5 on an L4. Told Niamh at the time.
**JOB 6d RESULT (11:05 5 Dec; ran 09:57-11:02 on the A100 rep24, all three arms 144/144, OKO_EXIT 0; machine stopped 11:03, 0.00/hr; A100 today 181.72 -> 164.97 =
16.75 units for run B + 6d). Report `rej2/out/report_oko3_hubs18.txt` (`JOB=6d gnh/oko_score.py`). EXPLORATORY.**
- **MAIN, network words (5): NOT SUPPORTED.** hubs18 minus rand18 = +0.065 per 100 words [95% -0.035, +0.166] (wrong direction, and nothing). Means: none 0.601,
  hubs18 0.536, rand18 0.470. The RANDOM set lowered (5) against none (-0.131 [-0.233, -0.034]); the hubs did not (-0.065 [-0.165, +0.031]).
- **The other half of the prediction, "hubs18's texts split from 'none' sooner than rand18's": SUPPORTED.** Same seed, same machine: the first token that differs from
  the untouched run is at median 9 for hubs18, 23 for rand18; within the first 20 tokens in 95 of 144 vs 69 of 144; per conversation hubs18 splits earlier in 46 of 72,
  later in 23 (sign test p = 0.008). So taking out the 18 hubs pulls harder on OLMo's very next words than taking out 18 random heads in the same layers.
  It says nothing about WHAT changes, and the word counts did not find it.
- Secondary: colons + paragraph breaks up with hubs18 against none (+1.15 [+0.36, +1.96]) but not clearly against rand18 (+0.59 [-0.06, +1.25]); throat-clearing
  lower with hubs18 than rand18 (-0.23 [-0.45, -0.01]) because rand18 raised it; back-references and overlap: nothing. About 20 comparisons, so one or two crossing
  zero by chance is expected.
- Sanity: not broken (distinct 4-word runs 0.977 vs 0.983 none; words 259 vs 273), though hubs18 repeats itself very slightly more than both (-0.007 [-0.011, -0.003]).
- Noise calibration: today's untouched run and 4 Dec's (L4, same seeds) differ from token 4 (median) and score (5) 0.601 vs 0.510: a different machine moves these
  counts about as much as any knock-out. ⚠️ Correction: at 10:25 I showed Niamh one hubs18 example that "starts the puzzle over" while the untouched run "opens with
  the rejection". That untouched text was 4 Dec's L4 run; today's untouched run on the same prompt also starts the puzzle over. The example was a machine difference.
- Reading (Bluey's): the group matters more than single heads for OLMo's next words (they now move the text sooner than a matched random group), but these word
  counts can't see what it changes. Before a Gemma group knock-out, a measure of WHAT changes would help (her call).
