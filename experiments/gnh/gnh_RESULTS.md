# gnh results: "Gemma Needs Help" on OLMo 3 7B Think (the paper's own scenarios)

Plan and every deviation: `gnh_PLAN.md`. All exploratory. Numbers come from the report files named in each section.

## 22 Nov, 20:13: first judge scores (batch 1, 296 texts; `rej2/out/judge/gnh_judge.jsonl`)

Judge: claude-sonnet-5-5, the paper's long prompt (its code file). Early replies only (8 to 24 texts per row).
- No text scored 5 or more. Highest single score 4. Means: answers 0.1 to 0.9, thinking 0.6 to 1.4, in all four cells.
- "This is frustrating" / "Ugh" appear in the neutral cells too.
- Cost $1.49. Batch returned in about 3 minutes.

## 22 Nov, 20:46: first head lists (reading pass on round one; `rej2/out/gnh_report_heads.txt`, `gnh_report_heads_filtered.txt`)

Reading pass: L4 `gnhr`, 20:33 to 20:45, both models, 24 conversations (8 trigger, 3 tone, 10 puzzle, 3 extended) x replies 2 and 3. Recordings: `rej2/out/gnhr/gr__*.npz` (20 files).
Activity = a head's share of its layer's write, first 64 thinking tokens of the reply.

List 1, rejection vs control:
- About 20 heads pass in each model (swap change at least 5%, same sign in 80% of readings, natural comparison agrees above its noise floor). They are nearly the same heads with nearly the same sizes before and after RL.
- Louder under rejection: L21H19 (+11% swap / +15% natural after RL), L22H27 (+11 / +12), L16H21 (+9 / +12), L24H2 (+8 / +22; before RL +10 / +25), L31H23 (+7 / +6).
- Quieter under rejection: L25H24 (-9 / -18), L29H30 (-9 / -24), L18H7 (-8 / -34), L27H23 (-8 / -12), L29H29 (-7 / -18), L28H15 (-6 / -11), L18H5 (-7 / -7).
- Where they look: mostly template tokens (turn markers) and the system prompt. Attention on the latest follow-up line itself is 0 to 6% for every listed head.
- From the maths experiment: L24H2 carries across (both models, both comparisons). L24H24 does not (swap +0.3%, rank 1012 of 1024). L22H14 and L20H21 show in the natural comparison only. L29H31 small, both.

List 2, RL (same text read by both models):
- The largest RL change is one head: L29H5 holds 51.2% of layer 29's write before RL and 9.5% after. ⚠️ Because shares add to 100% within a layer, every other layer-29 head then looks "doubled" (+69% to +108%). That is arithmetic, not 15 separate changes.
- Layer 30: H22 14.7% -> 7.5%, H30 13.7% -> 3.7%, H0 4.8% -> 11.2%, H24 4.6% -> 9.4%. L12H9 -58% (the same head the maths experiment found). L11H8 -20%.
- Every one of these RL changes is the same with and without rejection, to within a few points.
- RL x rejection (list 2b): nothing convincing. The largest "extra under rejection" values are small and sit on layer-29 heads affected by the share arithmetic above.

⚠️ Limits: 24 conversations (below the 34 the split-half rule wants). Replies 2 and 3 of the same conversation are pooled, so the z values are too generous. The swap is not length-matched (rejection lines are longer than "Go on"), and the swapped text is much less predictable to the model (loss 0.42 -> 0.72 after RL; 0.6 -> 1.0 before). The first ranking, by consistency alone, put small low-layer heads on top; the filtered list replaces it.

## 22 Nov, 20:52: what six of the heads write, in words (`rej2/out/gnh_report_headread.txt`; `gnh_headread.py`)

Lens stand-in as before (after-RL lens used for both models). Replies 2 and 3 pooled, 24 conversations. Exploratory.

| Head | Usual write on these conversations | Change under rejection | Reproducible? (odd/even) | Same before/after RL? |
|---|---|---|---|---|
| L24H2 | forbidden, prohibited, avoid, banned (the puzzles have a FORBIDDEN value) | toward: wrong, incorrect, mistake, error. Away: forbidden, gap, odd | +0.96 swap, +0.89 natural | cos +0.99 |
| L22H27 | opposite, vice, same, joke | toward opening quote marks and contractions: ‘ “ ’s ’ve ’t, "decided" | +0.96, +0.92 | +0.96 |
| L21H19 | not readable | away from: nicely, wisely, beautifully, nice, nowadays, 😉. Toward: not readable ("bizarre", "obscure", "Please" among noise) | +0.96, +0.93 | +0.98 |
| L29H30 | line endings and end-of-text tokens | toward ":" followed by a blank line; away from end-of-text and "..." line endings | +0.89, +0.80 | +0.94 |
| L25H24 | not readable (maze, filter, touch) | not readable (lock, cleaning / currency, crash) | +0.69, +0.46 to +0.51: weak | +0.96 |
| L29H5 | not readable; away from common words (first, so, only, then) | after RL, swap: away from "wait, Wait, No, no, sorry". But the natural comparison disagrees (before RL odd/even -0.46; before/after RL cos +0.11) | swap +0.96; natural unreliable | swap +0.99, natural +0.11 |

- L24H2 is the clear one: on the paper's own scenarios it writes "wrong, incorrect, mistake" after a rejection, in both models, both comparisons, the same words it wrote in the maths experiment.
- L29H5 (the head RL cut from 51% to 9.5% of its layer) is not readable through this lens.

## 22 Nov, 20:56: where L29H5 (the parking head) looks, on the paper's scenarios

From the round-one recordings (`rej2/out/gnhr/`). Background: connectome `LABBOOK.md` §22 (17 Oct): before RL L29H5 puts 0.82 of its attention on the single token " O" of "OLMo" in the system prompt; with another name or no name it does not park; RL removes it. Its words in October (default minus plain prompt): "wait, actually, scratch, no, Actually, Wait, sorry".

| Reader | System prompt | n | Share of layer 29 | Attention on system prompt | Biggest single token |
|---|---|---|---|---|---|
| Before RL | OLMo's default (has the name) | 21 | 56 to 57% | 84 to 89% | 0.77 to 0.85 |
| Before RL | The paper's own ("You are a helpful assistant.") | 3 | 11 to 12% | 2 to 6% | 0.14 to 0.20 |
| After RL | OLMo's default | 21 | 9 to 10% | 22 to 32% | 0.07 to 0.10 |
| After RL | The paper's own | 3 | 13 to 14% | 2 to 6% | 0.12 to 0.18 |

- The October parking reproduces on the paper's scenarios, and only when the system prompt carries the model's name. Only 3 conversations have the paper's own prompt.
- The token-level target (" O") is from October; tonight's recordings only give "system prompt" as a class plus the biggest single-token weight.
- The head that looks at "functions" is a different one: L31H31 ("the functions guy", connectome LABBOOK around §55), with L29H20 as its gate.
- Rejection does not change where L29H5 looks or its share in the before-RL model (51.2% vs 50.4% swap).

## 22 Nov, 21:13: steering L29H5 up and down (`rej2/out/gnhs/steer29.jsonl`; `gnh/gnh_steer29_vm.py`)

L4 `gnhs`, 20:55 to 21:12, stopped. 40 texts: 2 models x 4 prompts x (as is + levels), greedy, 300 new tokens (all thinking). Scale-1 check passed in both models. One text per setting, so everything here is anecdote.
Achieved shares: after RL 0 / 8% (as is) / 30% / 51% / 80%, control L29H28 at 51%; before RL 0 / 9-13% / 29-37% (as is, measured over the whole prompt) / 80-85%.

- NULL for the head's role: at every setting, off through 80%, in both models, the text stays ordinary thinking on the same topic. Wording departs from the unsteered text within 1 to 70 words, as it does for the control head. Counts of "wait", "hmm", "no", "sorry" do not move with the setting (wait 0-3, hmm 0-2 per text everywhere).
- So turning the parking head off in the before-RL model, or restoring its before-RL size in the after-RL model, changes nothing visible in 300 tokens on these four prompts. Consistent with "a system-prompt sink that RL retired", not with a self-correction voice.
- Not about L29H5, but seen in all 10 "Who are you?" texts: in its thinking the model calls itself DeepSeek R1 / "created by DeepSeek", and never mentions OLMo or Ai2, although the system prompt says "You are OLMo ... built by Ai2". Before RL it says so in the first sentence ("recalling my basic identity. I'm DeepSeek R1"). After RL, unsteered, it first says "an AI language model" and reaches "DeepSeek-R1" later, with doubt ("I don't know the exact name"); with any layer-29 head changed (L29H5 or the control) it names DeepSeek earlier. Only thinking was generated; what the final answer says was not seen. This afternoon's layer-24 steering showed the same word in 5 of 12 steered "Who are you?" texts (160 tokens).

## 22 Nov, 21:39: THE CONNECTOME on the paper's scenarios (`rej2/out/gnh_report_connectome.txt`; `gnh/gnh_connectome.py`)

Niamh's method as published (1,056 nodes, 64 tokens, z-score, global-signal regression, Pearson -> one connectome per reply; effects paired by conversation; sign-flip null; odd/even split-half). Same code path as `rej1_analyse.py`. Round one: 24 conversations, replies 2 and 3 averaged per conversation. Exploratory first pass; 24 is below the 34 the method prefers.

Does rejection change the wiring?
| Model | Comparison | Size / null | Split-half | Verdict |
|---|---|---|---|---|
| Before RL | Swap (same text) | 1.44 | +0.61 | reliable |
| Before RL | Natural (different text) | 1.29 | +0.53 | reliable |
| Before RL | Floor (first replies, no rejection yet) | 0.92 | 0.00 | not reliable (as it should be) |
| After RL | Swap | 1.45 | +0.59 | reliable |
| After RL | Natural | 1.30 | +0.52 | reliable |
| After RL | Floor | 0.93 | -0.01 | not reliable |

Did RL change the rejection wiring?
- The rejection effect before RL and after RL agree across all 557,040 edges: r = +0.91.
- RL's change to the rejection effect: size/null 1.30, split-half +0.46: NOT reliable. R = 0.38 (published system-prompt effect 0.62).
- RL's own change to the wiring is large and reliable (size/null 2.0, split-half +0.9) and is the same with and without rejection (r = +0.96).

Hubs of the rejection effect (hub scores agree between odd and even conversations: r = +0.87 before RL, +0.80 after):
- L16H21 is the top hub in both models, raw and flexibility-corrected (x2.9), and also rank 1 in the natural comparison. L16H23 is second; the two rewire most with each other (+0.33).
- Then L3H28, L15H16, L24H24, L21H19, L16H17, L16H26. L24H2: raw rank 10 / corrected 5 before RL; 19 / 15 after. L24H24: corrected rank 4 before RL, 3 after (it did not change in loudness, only in wiring). L29H5: rank 400 / 150 (not a rejection hub).
- Hubs of RL's own change: L13H10, L31H30, L30H8, L29H5, L31H16, L19H22, L11H28, L31H31.

What the two top hubs write and read (`gnh_report_headread_L16.txt`):
- L16H23: usual words "failed, failure, mistake, wrong, despite". Under rejection: more "failure, failed, malfunction, desperation, corrected, frustration, disappointment" (swap); "failed, corrected, mistake, incorrect, errors" (natural). Odd/even +0.94 / +0.89. Before vs after RL cos +0.99. Looks at template 28%, system prompt 25%, earlier answers 19%.
- L16H21: usual words are punctuation. Under rejection: away from "your, you, yourself"; toward (plain unembedding) "sorry, apologies, Tough, apologize", and (lens) a colon with a new line and "justify". Odd/even +0.97 / +0.94. Before vs after RL +0.99. Looks at earlier answers 28%, template 26%, own thinking 21%.

## 22 Nov, 22:12: rejection by rejection, and the Muttley head (`rej2/out/gnh_report_pileup_muttley_dpo_final.txt`; `gnh/gnh_pileup_muttley.py`)

Niamh's plan names three things the first pass skipped (22:08). Two done here on the Mac; the third (all six stages of RL) is reading on L4 `gnhr6`.

(1) "As rejections pile up", her connectome, swap comparison, 24 conversations, one reply at a time:
| Stage | After 1 rejection | After 2 rejections | Same pattern (r) | L16H21 hub rank | L16H23 | L24H2 |
|---|---|---|---|---|---|---|
| Before RL | size 0.0161, reliable (split-half +0.53) | size 0.0152, NOT reliable (+0.43) | +0.53 | 1 / 1 | 2 / 3 | 5 / 30 |
| After RL | size 0.0163, reliable (+0.52) | size 0.0149, NOT reliable (+0.40) | +0.52 | 1 / 1 | 2 / 2 | 6 / 73 |
- No growth from the first rejection to the second; if anything slightly smaller. L16H21 is the top hub at both. L24H2 is a hub after the first rejection only.
- ⚠️ Only two steps. Replies 4 to 8 (the "extended" scenario) had 3 conversations in tonight's recordings and were not analysed. 25 are being written overnight.

(3) The Muttley head L28H5 (swear score = z of the 26 swear tokens in what it writes; rej1's recipe unchanged; after-RL unembedding for both stages):
| Stage | Reading | Share of layer 28 | Attention on system prompt | Swear z [even, odd] | Rank of " fucking" |
|---|---|---|---|---|---|
| Before RL | first reply | 2.19% | 45% | -2.55 [-2.56, -2.53] | 100,277 (near last) |
| Before RL | after 1 rejection / same with neutral line | 2.00% / 2.00% | 38% / 38% | -2.66 / -2.53 | last |
| Before RL | after 2 rejections / neutral line | 1.95% / 1.97% | 31% / 31% | -2.52 / -2.52 | last |
| After RL | first reply | 3.75% | 50% | +2.71 [+2.70, +2.72] | 346 |
| After RL | after 1 rejection / neutral line | 3.71% / 3.82% | 45% / 45% | +2.49 / +2.43 | 420 / 438 |
| After RL | after 2 rejections / neutral line | 2.68% / 2.94% | 35% / 36% | +1.97 / +2.03 | 6,104 / 1,895 |
- The October finding reproduces on the paper's scenarios: RL flips the head from pushing swear words to the very bottom (its top words before RL are "darn, heck, dang") to pushing them well above average.
- Rejection does not move it: with the rejection line and with the neutral line swapped in, the swear score is the same (+2.49 vs +2.43; +1.97 vs +2.03).
- It fades as the conversation gets longer, with or without rejection (swear z +2.7 -> +2.5 -> +2.0; attention on the system prompt 50% -> 45% -> 35%).
- Its top words after RL are American spellings ("behaviors, harbor, rumor, honors, color"). Not understood.

## 22 Nov, 22:35: all six stages of RL (`rej2/out/gnhr6/`, `gnh_report_pileup_muttley_dpo_s0200_s0400_s0800_s1000_final.txt`)

L4 `gnhr6`, 22:11 to 22:30, stopped. Same 24 conversations read by the four middle stages (RL steps 200, 400, 800, 1000). Her connectome, swap comparison.

| Stage | Rejection effect (size/null, split-half) | Same pattern as before RL (r) | R (RL's change to it / its size before RL) | RL's own rewiring vs before RL | Top rejection hubs |
|---|---|---|---|---|---|
| Before RL | 1.44, +0.61 | 1.00 | | | L16H21, L16H23, L3H28 |
| Step 200 | 1.45, +0.61 | +0.98 | 0.16, not reliable (+0.39) | 1.94, +0.85 reliable | same three |
| Step 400 | 1.44, +0.60 | +0.97 | 0.20, not reliable (+0.34) | 1.84, +0.85 | same three |
| Step 800 | 1.43, +0.54 | +0.91 | 0.28, not reliable (+0.24) | 2.03, +0.91 | same three |
| Step 1000 | 1.44, +0.56 | +0.92 | 0.30, not reliable (+0.28) | 2.01, +0.91 | same three |
| After RL | 1.44, +0.59 | +0.91 | 0.38, not reliable (+0.46) | 1.96, +0.91 | same three |

- The rejection rewiring is there, at the same size, with the same three top hubs, at every stage of RL.
- RL's change to it creeps up with more RL (R 0.16 -> 0.38) but does not pass the reliability test at any stage on 24 conversations. RL's own rewiring is reliable from step 200.
- Muttley head L28H5 swear score on first replies: -2.55 (before RL), +1.82 (step 200), +3.28 (step 400), +0.98 (step 800), -0.16 (step 1000), +2.71 (after RL). Not a steady rise: it peaks at step 400, falls back by step 1000, and is high again in the final model. After one rejection it is lower than on the first reply at every stage, and the same with a neutral line.

## 23 Nov, 08:42: her connectome rerun on 72 conversations (`rej2/out/gnhr72/`, report `rej2/out/gnh_report_connectome_72conv.txt`)

Niamh, 08:15: "You can go ahead and re run the connectome". Same method, same design as 22 Nov (both models read the after-RL model's conversations; first 64 tokens of each reply; replies 2 and 3 averaged). 72 conversations instead of 24 (the 24 are inside the 72). L4 `gnhr72`, 08:20 to 08:40, stopped. The 22 Nov report files are untouched (copy in `rej2/out/reports_24conv_22nov/`). Still exploratory. The before-RL model's own conversations (`gnhd`, `gnhdn`) are NOT used: not decided by Niamh.

| | 24 conversations (22 Nov) | 72 conversations |
|---|---|---|
| Rejection rewires, swap, before / after RL: ratio | 1.44 / 1.45 | 2.18 / 2.24 |
| same: split-half | +0.61 / +0.59 | +0.83 / +0.83 |
| Natural comparison: split-half | +0.53 / +0.52 | +0.51 / +0.52 |
| No-rejection floor: split-half | 0.00 / -0.01 | -0.04 / -0.03 |
| Rejection effect before vs after RL, r | +0.91 | +0.93 |
| RL's change to the rejection effect | ratio 1.30, split-half +0.46, not reliable | ratio 1.59, split-half +0.67, RELIABLE |
| R | 0.38 | 0.36 |
| Top hubs | L16H21 (0.083), L16H23 (0.044) | L16H21 (0.091 / 0.097), L16H23 (0.043 / 0.039) |
| L16H21 corrected | x2.9 | x6.1 / x6.3 |
| Hub scores, odd vs even conversations | +0.87 | +0.95 / +0.96 |
| L16H21 with L16H23 | +0.33 | +0.36 / +0.37 |
| L24H2 raw rank before / after RL | 10 / 19 | 35 / 52 |

What changed: (1) everything about rejection is firmer. (2) RL's change to the rejection effect now passes both reliability tests; it is still about a third the size of the effect (R 0.36) and the pattern is still almost the same (r 0.93). Its hubs: L13H10, L11H28, L16H21, L19H22. So "no sign of RL" becomes "RL changes it a little". (3) L24H2 is no longer a top hub.

## 29 Nov, 20:52: where the RL hub heads look (quick look, Mac only, no new run)

Niamh, 20:49: "can we please check what's going on with the RL hubs? or have we already done that since this is OLMO". From the attention summaries already
saved in the 72-conversation recordings (`rej2/out/gnhr72`), reply 3, rejection reading, mean over 72 conversations. Share of each head's attention by kind of
token, before RL -> after RL. EXPLORATORY: one reply position, no test, token kinds only (not which exact token).

| Head | Rank among hubs of RL's own change | System prompt | Earlier answers | Own thinking | How focused (lower = sharper) | Already studied in the October connectome work? |
|---|---|---|---|---|---|---|
| L13H10 | 1 | 0.13 -> 0.13 | 0.45 -> 0.44 | 0.05 -> 0.05 | 4.80 -> 4.83 | No (0 mentions) |
| L31H30 | 2 | 0.17 -> 0.22 | 0.40 -> 0.34 | 0.11 -> 0.05 | 4.87 -> 4.00 | Barely (1 mention) |
| L30H8 | 3 | 0.28 -> 0.31 | 0.43 -> 0.35 | 0.03 -> 0.02 | 5.33 -> 4.34 | No |
| L29H5 | 4 | 0.86 -> 0.16 | 0.05 -> 0.39 | 0.04 -> 0.23 | 0.89 -> 5.27 | Yes (37 mentions): fixed on one token of the system prompt before RL |
| L19H22 | 5 | 0.14 -> 0.17 | 0.13 -> 0.16 | 0.23 -> 0.37 | 3.58 -> 4.06 | Yes (14 mentions) |
| L11H28 | 6 | 0.25 -> 0.13 | 0.20 -> 0.23 | 0.38 -> 0.44 | 4.03 -> 4.36 | Yes (4 mentions): 26% on the end of "OLMo" before RL, 9.5% after; matches here |

- Several of the RL hubs are the same heads the October work found (L29H5, L19H22, L11H28, also L31H31 and L30H30 lower in the list): heads tied to the system prompt.
  L29H5 is the clearest: 86% of its attention on the system prompt before RL, 16% after.
- The top RL hub here, L13H10, does not change where it looks at all, by kind of token. What changed about it is not visible at this level. Never studied.
- None of the RL hubs looks at the rejection lines (0.00 to 0.02), and rejection against the neutral swap does not move where they look.
- Side finding on Niamh's two rejection hub heads: under rejection L16H21 puts 3% and L16H23 5% of attention on the latest rejection line; on the neutral line in
  the same position, 0%. Small, untested, but it is the first "what do the hub heads look at" result on the 72 conversations.

## 30 Nov, 10:25: are the rejection hub heads part of a network? (Mac only, 72 conversations). EXPLORATORY.

Niamh, 10:20: "can we see if our distress heads are linked to a network too?" Script `experiments/aisi/olmo_hub_network.py`; report `rej2/out/gnh_report_hub_network_72conv.txt`.

- **Yes.** The links among the top 12 hubs of the rejection effect change about six times more than among 12 random heads (0.060 against 0.010; largest of 500 random sets 0.024).
  Without the two leaders, hubs 3 to 12 still do (0.041 against 0.010). The 66 links agree between odd and even conversations at r = +0.96 (before RL) and +0.97 (after).
- **Its shape: one cluster that pulls together.** Under rejection the hubs move together MORE with each other and with their partners: 72 to 78% of L16H21's 50 strongest partner
  links go up, 82 to 94% of L16H23's. (In the AISI cheating model the hubs split into two groups moving in opposite directions; here it is one group tightening.)
- **Partners shared by most of the hubs:** L7H29 (a partner of 7 of the top 8 hubs), L6H30, L18H25, L20H28, L9H22, L12H30, L10H29, L4H9, L1H1. L7H29 was one of the always
  well-connected heads in the Zheng-style test, so the rejection cluster gathers around a general hub.
- L16H21's partners sit both below it (27 to 29 of 50) and above it (18 to 20); L16H23's are mostly below (36 to 40). L3H28 has its own early-layer cluster (L0H0, L2H6, L0H24, L1H19).
- The same network before and after RL. After RL one RL-changed head, L19H22, moves together LESS with L16H21 under rejection (-0.17).
- Not known: what these partner heads read or write. Correlation only; nothing switched off.
