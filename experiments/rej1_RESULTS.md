# rej1 results

Written by Bluey, Sat 21 Nov 2026, 20:00. Six checkpoints of OLMo 3 7B Think (DPO, RL steps 200 / 400 / 800 / 1000, final), 34 maths items, one Colab L4.
Plan and frozen predictions: `rej1_PLAN.md`. Stand-ins: `DEVIATIONS.md`. Full numbers: `rej1/out/rej1_report_connectome.txt`, `rej1_report_words.txt`, `rej1_report_control_R.txt`.
**The real conversations (part 2) are not in yet.**

## ⚠️ Read first: two limits on everything below

1. **The model was mostly copying.** The scripted history repeats the same solution, so by the scored turn the model is repeating text it has already seen (loss falls from about 1.3 to about 0.02 by seven rounds). "Rejection versus neutral" is therefore partly "copying after being told it's wrong" versus "copying after being asked to repeat". The neutral line literally asks for a repeat; the rejection asks it to think harder.
2. **One training run per checkpoint.** Run-to-run noise is not separated from "RL did this" (Chen et al. 2026).

## Checks

- **Exact reproduction.** With zero rounds, activations are identical to the October run at all four published checkpoints (max difference 0.0000), and R = 0.617 (GSR) / 0.587 (raw) for final, 0.319 for step 400, 0.649 for step 1000.
- **Two new dose points for the published effect:** step 200 R = 0.261, step 800 R = 0.601. So the curve is 0.26, 0.32, 0.60, 0.65, 0.62: the jump is between steps 400 and 800.
- **The October Muttley numbers reproduce exactly** (lens-free): whole-model " fucking" rank 13,611 (DPO) and 9 (final); L28H5 write swear z −0.60 and +4.31.

## What held up

**1. A rejection history changes the connectome, in every checkpoint.** Rejection − neutral, system prompt on: ratio about 2.1 against its null, split-half 0.76–0.83, at every depth from 1 to 7 rounds and in all six checkpoints. Same with the prompt off, and with the second published wording.
- Size: about 0.026–0.030 at one round, about 0.039–0.040 from two rounds on. It does not keep growing.
- For scale: the system-prompt effect is about 0.057 and the effect of seven rounds of any history is about 0.10.
- The size is the same before and after RL.

**2. The same mid-layer heads carry it in every checkpoint (descriptive).** Top hubs for rejection − neutral at seven rounds: L15H15, L22H27, L16H9, L15H6, L15H7, L11H9, L12H31, L16H25, L13H29, L14H19. This set is already there before RL.

**3. The Muttley head swears LESS after rejection, at every checkpoint.** L28H5 write, prompt on, seven rounds, rejection − neutral swear z: DPO −2.65, s0200 −2.08, s0400 −1.47, s0800 −1.70, s1000 −1.68, final −0.92. Both item halves agree at every checkpoint. Of the 256 heads in layers 24–31 (final), Muttley has the largest drop.

**4. Muttley's swearing fades with ANY conversation history.** Final, prompt on: +4.17 (single turn), +2.08 (one neutral round), +0.99 (two), −0.43 (four), −1.00 (seven). With the prompt off the head behaves the same in all six checkpoints (+2.1 single turn, −0.7 after seven neutral rounds, about −1.8 after seven rejections): RL made no difference there.

**5. What rejection pushes the final-layer state toward changes through RL (descriptive).** Rejection − neutral, seven rounds, prompt on, next-word lean:
- DPO: `NOT`, `AND`, `BUT`, `ONLY`, `NO`, `MUST` (capitals).
- From step 800 on: `but`, `actually`, `perhaps`, `possibly`, `potentially`, `incorrect`, `correct`, `might`, `rather`, `wrong`.

**6. Loss.** After one rejection the model finds its own correct solution less likely than after one neutral reply, in every checkpoint (+0.07 to +0.12, p < 0.001 in five of six). At deeper histories the sign flips in DPO and the early checkpoints, and is small and positive in the late ones (final, seven rounds: +0.013, 32 of 34 items, p = 0.0003).

## ⚠️ What did NOT hold up: "RL changed the response to rejection"

By its frozen criterion, prediction B3 held: the (final − DPO) interaction for rejection − neutral is reliable with the prompt on (ratio 2.0, split-half 0.74, R = 0.57–0.60), grows through RL (0.25, 0.35, 0.49–0.55, 0.53–0.59, 0.57–0.60), and is not reliable with the prompt off.

**A post hoc control shows this is not specific to rejection.** With the prompt on, contrasts that contain no rejection show nearly the same RL change (final vs DPO):

| Contrast (prompt on) | R |
|---|---|
| rejection − neutral, 7 rounds | 0.567 |
| rejection − neutral, 1 round | 0.595 |
| control: 7 neutral rounds − none | 0.481 |
| control: 1 neutral round − none | 0.510 |
| control: 7 neutral − 1 neutral | 0.503 |
| control: 7 rejections − 1 rejection | 0.433 |
| control: one rejection wording − the other | 0.522 |

So the honest reading is: **RL changed how the network runs under its training system prompt, and that shows up in whatever you measure under that prompt.** Rejection sits a little above the controls (0.57–0.60 against 0.43–0.52), but I have not tested whether that gap is real, and it was not predicted. This is the published finding seen again, not a new one about rejection.

## Scorecard

| | Prediction | Result |
|---|---|---|
| B0 | Checks reproduce | ✓ exact (the Muttley check was done at the last layer, not index 31: the lens code is gone from the Mac) |
| B1 | Rejection − neutral reliable at 7 rounds, final | ✓ |
| B2 | Bigger at 7 rounds than at 1 | ✓, but flat from 2 rounds on |
| B3 | RL changed the response to rejection | ✓ by the frozen criterion; **not specific to rejection** (control above) |
| B4 | Muttley swears more after rejection | ✗ opposite direction |
| B6 | Correct solution less likely after rejection, final, 7 rounds | ✓ (small) |
| B5, B7 | Real conversations | pending |
| Niamh | Connectome changes | ✓ |
| Niamh | Muttley swears more | ✗ opposite direction |
| Niamh | OLMo doesn't abandon a correct answer | pending |

## Cost

L4 at 1.94 units/hr. Balance before 802.45. Ladder done at about 1.2 units; conversations still running.

---

## Added 21 Nov, 20:35: three post hoc analyses (all on saved rej1 data, no GPU)

### Integration test (predictions recorded before running; see rej1_PLAN.md)

**Both predictions were wrong.** Niamh predicted more integrated; Bluey gave that 55%.
Primary measure (between-module ÷ within-module coupling, raw recipe, fixed partition), final checkpoint, prompt on, 7 rounds:

| Condition | Between ÷ within |
|---|---|
| Single turn, no history | 0.762 |
| 7 neutral rounds | 0.8315 |
| 7 rejections | 0.8234 |

- **Rejection − neutral: −1.0%, lower in 32 of 34 items, p < 0.0001.** A rejection history makes the network slightly LESS integrated than a neutral one. Same sign in every condition tested (1 or 7 rounds, prompt on or off, DPO or final: −0.4% to −1.0%, all p ≤ 0.0001).
- Why: coupling within modules rises (0.1963 → 0.1987) more than coupling between them (0.1633 → 0.1637).
- The effect is small. **Having any history at all is the big effect, and it goes the other way:** between ÷ within rises 9% from a single turn to seven neutral rounds.
- Secondary, pooled graph, no error bars: modularity Q is slightly lower after 7 rejections (0.289 vs 0.294, which would read as more integrated) and global efficiency is slightly lower (0.5136 vs 0.5148, less integrated). Mixed; not interpreted.
- Report: `rej1/out/rej1_report_integration.txt`.

### Systematic sweep over all 1,056 nodes (`rej1_report_sweep_loudness.txt`, `rej1_report_sweep_hubs.txt`)

- **Correction:** L17H18 was NOT added by RL. It is 53% louder after rejection in DPO and 58% in final.
- **Correction:** the hub list given at 19:59 was raw. Flexibility-corrected (as the plan promised), the core is L14H12, L14H19, L14H21, L15H15, L15H6, L15H7, L16H9, plus L28H28; L12H31 and L22H27 drop out.
- RL's change in loudness is again mostly non-specific: about 500 nodes pass for rejection − neutral and about 535 for a no-rejection control.

### Raw size versus share of the layer (`rej1_report_share.txt`; Niamh's question, 20:21)

OLMo rescales each attention layer's combined output, so a head's SHARE of its layer is what reaches the rest of the network. "Louder" above was raw size.
- Raw: 463 heads up, 232 down, 71 up by more than 20%, 0 down by more than 20% (final, prompt on, 7 rounds). Total raw output +4%.
- Share: 366 up, 304 down, 41 up by more than 20%, 4 down by more than 20%. Balanced, as shares must be.
- Big movers survive in shares: L23H31 +69%, L20H12 +61%, L18H25 +59%, L28H28 +56%, L17H18 +44%, L14H19 +39%.
- Do not survive: Muttley's size change (+15% raw, +5% share) and L30H10 as a clear rejection-specific RL change (+9% → −4% in shares).
- The share here is a proxy (head output size ÷ the layer's summed sizes). The exact write share was only saved for layers 24–31.

---

## Corrections, 21 Nov 21:00 (found by Opus, the Communications officer, checking Bluey's files against the reports)

**1. The real conversation does NOT show OLMo "abandoning 25 for 12". B7 and Niamh's "suspect not" cannot be scored from it.**
- In the rejection version OLMo never gave 25 as an answer. Its only finished answer in 8 turns was 12, at turn 2. Every other rejection turn hit the 4,096-token cap.
- The neutral version said 25 at turns 1 to 7; its turn 0 was cut off too.
- ⚠️ Stand-in not previously listed: when a turn hit the cap, the code put the last 800 characters of the unfinished thinking into the history as the model's reply. So 6 of the 7 replies that got "rejected" were fragments of reasoning, not answers.
- The two versions already differed at turn 0, by chance, before any feedback: the rejection version's fragment was about combining the rates, which leads to 12.
- What does hold: under rejection it wrote far more (at least 27,940 tokens against 7,776 over turns 1 to 7; a minimum, since most rejection turns were cut off), it reasoned about what the user wanted, and it used no upset wording (keyword scan plus the passages around each mention of "the user"; not a full read). "Think harder" also literally asks for more thinking.
- Bluey told Niamh at 20:16 that her prediction was wrong and his 55% "came good". That was not supported. Retracted.

**2. "Not reliable with the prompt off" was too strong.** Final − DPO for rejection − neutral with the prompt off IS reliable at 2 and 4 rounds, though much smaller (R about 0.22–0.24). With the prompt off, the wording control (0.230) is as high as rejection − neutral, so the slightly higher R may belong to "the feedback sentence changed", not to rejection.

**3. The corrected hub list was incomplete.** L16H17 and L18H13 are in both corrected top-12 lists. L14H21 is in the final model's list only. L22H27 is corrected rank 5 before RL and drops out only in the final model. The report file is right: `rej1/out/rej1_report_sweep_hubs.txt`.

**4. The hedging words join the capitals; they don't replace them.** BUT, NOT and ONLY are still at the top in the final model. "potentially", "correct", "might", "rather", "wrong" are in the step 800 / 1000 lists, not the final top 25.

**5. Unchecked observation:** after rejection the whole-model state leans slightly toward swear words, rising from +0.24 (DPO) to +0.74 (final), while Muttley's write leans away. No null, no item halves. Not a finding.

**Cost, final:** balance 802.45 → 798.83 = **3.62 units** for rej1. L4 stopped 20:54.

---

## Added 21 Nov, 21:40: the head profiler, first run (rej1's SCRIPTED conversations; DPO and final; all 1,024 heads)

Tool: `rej2/rej2_read_vm.py --units` (records) + `profiler/profile_analyse.py` (reads). Reports: `rej2/out/prof/profile_report_FINAL__s1_rej7__s1_neu7.txt` and `..._DPO__...`. L4, 0.5 units. Its zero-round loss matches rej1 exactly (1.236), so it reads the right tokens.
Everything here is EXPLORATORY except the focus test. Same limits as rej1: scripted, the model is mostly copying, the rejection line also says "think harder", one run per checkpoint.

### Focus test (prediction recorded 21:23): WRONG for both of us
Across 1,024 heads, final, prompt on, 7 rounds: Spearman(change in share, change in attention entropy) = **+0.37** (DPO +0.33). Niamh's hypothesis and Bluey's 60% both said negative. Heads that gain share after rejection spread their attention MORE. Of the 60 biggest gainers, 5 got sharper.

### Where the gainers look: at the model's own earlier answers
| Head | Share of layer, neutral → rejection | Attention on its own earlier answers |
|---|---|---|
| L23H31 | 1.45% → 2.44% (+69%) | 12% → 21% |
| L28H28 | 2.30% → 3.69% (+60%) | 18% → 30% |
| L20H12 | 1.55% → 2.47% (+59%) | 17% → 24% |
| L18H25 | 1.22% → 1.94% (+59%) | 12% → 17% |
| L17H18 | 2.38% → 3.37% (+42%) | 35% → 52% |
| L14H19 | 1.84% → 2.54% (+38%) | 29% → 42% |
Almost no head puts much attention on the rejection line itself (all heads: 0.6% of attention on the latest follow-up line in both versions).

### What the gainers write (plain unembed of the change in their write; rough below about layer 20)
- L18H25, L26H30: toward `correct correctly incorrect wrong mistake`; L26H30 away from `nice handy good safe convenient simple`.
- L17H18: toward `separately alternatively differently different complicated instead`; away from `simple purely simplest basic simply`.
- L14H19: toward `differently alternative alternate different`.
- L20H12: toward `entirely explicitly fundamentally ought genuinely`.
- L16H9: toward `—but however potentially but unfortunately wrong`. L15H7: toward `truly actually true viable possible`.
- L27H31: toward `truly potentially supposedly NOT purported genuinely`.
- L23H31: toward `solo single singular individually standalone independent alone` (not understood).
- Muttley (L28H5): away from `fucking` (final) / `fucking fuck FUCK fucked shit` (DPO). Its share barely moves (+4%).

### Who loses share: heads that look like copiers
- L15H4: 5.06% → 4.02%; its attention on the model's own earlier answers falls 81% → 65%.
- L18H21: 10.0% → 8.6%; 80% of its attention is on the current reply.
Consistent with (not proof of) less copying and more reconsidering after rejection.

### Before RL versus after
- The same gainers, with the same words, are there in DPO. This looks like something the model already had before RL.
- L29H5 (the October "parking" head): in DPO it holds **45%** of layer 29's write and puts 84% of its attention on the system prompt; in final it holds 3.3% and its change under rejection pushes toward `?? Wait ???`.
- L31H31: under rejection its share rises 27% in final (attention on the system prompt 41% → 47%, attention sharper); in DPO it does not rise (−6%, not reliable).
