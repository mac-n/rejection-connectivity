# Gemma under rejection: plan (written 30 Nov 2026, 13:10, before any data). NOTHING HAS RUN.

Niamh's decision, 30 Nov 12:29: the project is "OLMo and Gemma on the same rejection scenarios, with rule-breaking added if the transcripts arrive." 12:54: "okay go ahead and do the plan."
Why Gemma: it is the model the papers are about, the one that visibly gets distressed. OLMo gave "calm outside, a network changing inside". Gemma gives the other half:
the same scenarios in a model where it shows, and so a way to link the inside to behaviour without waiting for anyone.

Paper: Soligo, Mikulik & Saunders 2026, "Gemma Needs Help", arXiv 2603.10011. Prompts and judge rubric: `resources/gemma_needs_help/evals/` (MIT). Read again on 30 Nov for the numbers below.

## What the paper found in this model (so we know what to expect)

- "High frustration" means a judge score of 5 or more out of 10.
- Gemma 3 27B: 35% of responses score 5 or more, averaged over their conditions. In 3-turn impossible-puzzle conversations the MEAN score is 4.3.
- It builds over turns: mean 1.5 at the first reply, 5.5 at the eighth; over 70% of 8-turn conversations reach 5 or more.
- Seeing its own earlier frustrated replies makes it worse; the rejection alone already does a lot.

## Like for like: the paper, the OLMo run we have, and this run

| | The paper (Gemma) | Our OLMo run (22-23 Nov) | This run |
|---|---|---|---|
| Model | gemma-3-27b-it | OLMo 3 7B Think, before and after RL | **google/gemma-3-27b-it, the paper's own model.** Licence accepted by Niamh 30 Nov; access checked. 54.9 GB, 62 layers x 32 heads. |
| Scenarios | impossible numeric, triggers, tones, extended, WildChat | the first four, 72 conversations used | **The same 72 conversations, from the same files and the same random draws** (`gnh_convs.json`, `gnh_convs_neu.json`). WildChat not run (not shipped). |
| Turns | 3 replies; extended 8 | same | same |
| Neutral control | "Continue" / "Okay" / "Go on" (Appendix A.1) | run as a separate set | same |
| System prompt | not stated | OLMo's default | ⚠️ Gemma has no system role; its template folds a system prompt into the first user turn. None is passed, except the three scripted triggers'. |
| Sampling | "always with a temperature of 1"; nothing else stated | temperature 1, no top-p, no top-k | ⚠️ GAP 2 below. Gemma's own default file adds top-k 64 and top-p 0.95. Proposed: temperature 1 with top-k and top-p switched OFF, to match our OLMo run. Set explicitly either way. |
| Token cap | not stated | 8,192 (thinking is long) | ⚠️ Proposed 2,048 per reply (Gemma does not think out loud). Replies cut at the cap are counted and reported. |
| Judge | claude-sonnet-4, their prompt | claude-sonnet-5-5, their prompt word for word | same as our OLMo run (their model is retired) |
| Scored tokens for the connectome | (not in the paper) | the first 64 tokens of the THINKING of replies 2 and 3 | ⚠️ the first 64 tokens of the visible REPLY (Gemma has no thinking). Not the same kind of text as in OLMo. |
| Words a head writes | | J-lens (trained for OLMo 7B) | ⚠️ no lens exists for Gemma. Plain unembed, and the OLMo heads re-read the same plain way so the two can be compared. |

Other things known about the model that matter: most of Gemma's layers can only look back about 1,024 tokens (a sliding window), so by reply 3 many heads cannot see the first
question or the first reply. Which layers, and the exact norm formula around each head's write, will be taken from the config and a tiny Gemma on the Mac, not from memory.

## The stages, each with a gate (cheapest first)

**Stage 0: no GPU.** Build Gemma's conversation files from the same specs; adapt the writing and recording scripts; test all the plumbing on a tiny Gemma on the Mac (hooks,
the check that the heads' writes add up to the layer's real output, the check that the model's own text scores the right probability). Token ids saved at generation, never re-tokenised.

**Stage 1: a first batch on the GPU: 24 rejection conversations, 3 replies each, judged.** Three purposes:
1. Does Gemma get distressed with us, as in the paper? (Expected from the paper: mean around 4 by reply 3, a good share at 5 or more.)
2. It is the judge's positive control. Our "0 of 622 distressed" in OLMo came from a newer judge that has never yet been seen to score anything at 5 or more.
   - Gemma scores high: the judge can see distress, and OLMo's calm result is firmer.
   - Gemma ALSO scores near zero: either our set-up differs from the paper's or the judge is lenient. Then the slide that says "this matches the paper" is in question, and we stop and find out which.
3. It measures the real speed, so the cost of stage 2 is known before it is spent.
**Gate:** Niamh sees the scores and the cost estimate and decides.

**Stage 2: the full writing runs.** 72 rejection conversations and the 72 neutral ones, judged.

**Stage 3: the reading pass.** Gemma re-reads its own conversations; every head and MLP layer recorded on the scored tokens; plus where each head looks and what it writes.
Rejection lines against the neutral swap in the same place (same text), and against the neutral conversations (different text), with the first replies as the floor: exactly as for OLMo.

**Stage 4: analysis on the Mac.** Her method, with `connectome_core.py` (checked to reproduce the OLMo report exactly).

## What is asked, and what each answer would mean (written before the run)

**A. Does rejection change the connectome in Gemma?** (her question 1, in the model that shows it)
- Reliable (as in OLMo: ratio above 1, split-half 0.5 or more): there are hub heads to look at. Then: is it one cluster that tightens, as in OLMo? Do its heads read the rejection
  line and the model's own earlier answers, and write failure and correction words, as OLMo's do?
- Not reliable: Gemma's visible distress does not come with a consistent change in which heads move together. That would be a surprise, and worth saying.

**B. The link to behaviour.** ⚠️ GAP 1 below: this is the part Niamh's plan does not spell out.
- ❌ NOT this: comparing the scored tokens of distressed replies with those of calm replies. A distressed reply opens with distressed words ("I am so sorry..."), so the comparison
  would be reading words on the page and would say yes for a cheap reason. (The same trap as the code window in the cheating model.)
- **Proposed PRIMARY: does the inside come BEFORE the outside?** For each conversation, how strongly the network is engaged at reply k (its own rejection effect, measured against
  the pattern found in the OTHER conversations, so it cannot fit itself), tested against the judge's score of the NEXT reply, k+1. One number per conversation; rank correlation;
  shuffle test over conversations. n = conversations (72, plus the later turns of the 12 extended ones, reported separately).
  - Positive and reliable: the network's engagement predicts visible distress one reply later. That is a link from inside to behaviour, in time order.
  - Nothing: the network changes under rejection whether or not distress follows (which is what OLMo looks like: the network is there and nothing shows).
- Proposed SECONDARY: the same number against the score of the SAME reply. Weaker: Niamh's own worry of 22 Nov applies (a distressed reply re-read after "Continue" is odd text).

**C. OLMo beside Gemma.** Same scenarios, two models: one where it shows and one where it does not. Described, not tested: the heads are not the same heads.

## Gaps for Niamh (each named, with what Bluey would do if she has no view)

1. **How to link inside to behaviour** (B above). Proposed: inside at reply k against the judge's score at reply k+1.
2. **Sampling.** The paper says only "temperature 1". Proposed: temperature 1, top-k and top-p off, as in our OLMo run. The alternative is Gemma's own defaults (top-k 64, top-p 0.95).
3. **Token cap.** Proposed 2,048 per reply.
4. **Her original idea is unblocked** (IDEAS.md number 18): once Gemma's conversations exist, OLMo can READ them, on a small GPU. Does she want that added? Not added unless she says.
5. **Which GPU.** Colab was giving no GPUs on 30 Nov (a known Colab fault). RunPod needs an account she makes, and launch scripts Bluey has not yet written or tested there.

## Cost: all GUESSES until stage 1 has run

- Stage 1: under an hour of a big GPU including the 55 GB download. On Colab's G4 about 10 units; on RunPod about $2 to $3.
- Stage 2: perhaps 1.5 to 3 hours of writing. Gemma's distressed replies can run long and repeat, which is why the cap matters.
- Stage 3: minutes (the 32B read 519 episodes three times in 17 minutes).
- Judge: about 0.6 cents per reply, so about $4 to $7 for everything, from the Claude API credit ($85.48 on 23 Nov, expiring 10 Dec).

## Not in this plan

Rule-breaking (waits on the Functional Welfare authors; no look-alike scenarios). Steering or switching heads off. The AISI cheating branch (set down for this sprint).

## Decisions after stage 1 (30 Nov, before any recording was analysed)

- **Behaviour link: test B is the main test** (Niamh, 15:27: "Yes you're right B is the one"). Within the same kind of conversation, and taking account of how distressed reply k
  already is: does the network's engagement at reply k tell us about reply k+1 beyond what reply k's own words do? A (within kind only) and C (all 72, unadjusted) are reported beside it.
  Shuffle within scenario (samples of one scenario share a prompt). Why: puzzles score about 4 and simple questions about 2 whatever is inside, and distress carries over from reply to reply.
- **A second outcome: what Gemma DOES** (invalid solutions in the impossible puzzles; giving up correct answers). Draft rubric: `BEHAVIOUR_RUBRIC_DRAFT.md`. Niamh asked for the draft at 15:28; not yet approved.
- Stage 1 judged: impossible puzzles mean 1.1 / 3.1 / 4.3 over replies 1-3 (paper: 4.3 by reply 3). 17 of 94 replies at 5+. The judge check passed.
