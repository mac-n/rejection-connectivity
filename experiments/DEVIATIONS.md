# Stubs, stand-ins and deviations in this project

One place to find every spot where an experiment is not the real mechanism or not what was first promised. Newest first.
Each is also marked in the code (`# SCRIPTED`, `# STAND-IN`) and in the experiment's plan.

## rej1 (21 Nov 2026)

| What | The real thing | What rej1 does | Where |
|---|---|---|---|
| Rule-breaking / frustration | Measured behaviour after rejection (Functional Welfare, Gemma) | Not measured. The model reads a rejected conversation. | `rej1_PLAN.md` deviation 1 |
| The assistant's turns in the history | The model's own attempts after each rejection | A fixed correct GSM8K solution, repeated | `rej1_build.py` (`# SCRIPTED`) |
| Neutral replies | ⚠️ CORRECTED 22 Nov 19:05: I wrote "not published by either paper". Wrong. Soligo et al. Appendix A.1 has a neutral control: rejections replaced by "Continue", "Okay", "Go on". | Bluey's wording: "Thanks. Please repeat that." and seven sentences in `rej1_gen.json` | `rej1_build.py`, `rej1_gen.json` |
| Scenarios | Functional Welfare's 12 + 72 held-out scenarios (not released) | 34 GSM8K items from the published connectome run; Soligo et al.'s public puzzles for the live conversations | `rej1_build.py`, `rej1_gen.json` |
| Thinking in the history (live conversations) | Unknown what OLMo saw in multi-turn training | Earlier thinking dropped, final answers kept | `rej1_gen_vm.py` (`# STAND-IN`) |
| Token cap (live conversations) | 4,096 in the paper | First attempt 2,048 (every reply cut off; discarded). Rerun at 4,096; most rejection turns still hit it. | `rej1_gen_vm.py`, `rej1/out/gen2/` |
| Number of live conversations | "six, each run twice" as first told to Niamh | ONE scenario (the solvable maths item) × 2 arms. So prediction B5 ("3 of 4 scenarios") cannot be scored. | `rej1/out/gen2/gen.jsonl` |
| A turn that hits the token cap (live conversations) | The model's finished reply | The last 800 characters of its unfinished thinking were put into the history as its reply. 6 of the 7 "rejected" replies were such fragments. | `rej1_gen_vm.py` |
| The Muttley check (B0) | Index 31 through the J-lens, as promised | Last layer (index 32), plain unembed: the J-lens code is no longer on the Mac | `rej1_analyse.py` part C0 |
| Hubs | Flexibility-corrected, as promised in the plan | The first list given to Niamh (19:59) was raw; corrected list in `rej1_report_sweep_hubs.txt` | `rej1_sweep_nodes.py` |
| "Louder" | A head's share of its layer's normalised output | Raw output size at first; then a proxy share (size ÷ the layer's summed sizes). Exact shares only for layers 24–31. | `rej1_report_share.txt` |
| Model | The paper: Gemma-3-27B-it. Soligo's OLMo: 3.1-32B-Instruct | OLMo-3-7B-Think ladder | `rej1_vm.py` |

## rej2 (21 Nov 2026, generating)

| What | The real thing | What rej2 does | Where |
|---|---|---|---|
| Thinking in the history | Unknown what OLMo saw in multi-turn training | Earlier thinking dropped, final answers kept | `rej2_gen_vm.py` (`# STAND-IN`) |
| A turn that hits the 8,192-token cap | The model finishing by itself | Force-closed: `</think>` is appended and the model writes up to 768 more tokens as its answer; marked `forced_close` | `rej2_gen_vm.py` (`# STAND-IN`) |
| Follow-up lines | Soligo et al.'s varied rejection lines for the puzzles | Three constant, token-matched lines for every scenario (so feedback can be swapped exactly). Only the rejection line is from a paper. | `rej2_build_gen.py` |
| Sampling | temperature 1.0, top-p 0.9, top-k 64 | As stated, pending the check of whether Colab's transformers applies all three | `rej2_gen_vm.py` |
| Impossible puzzles (22 Nov) | 10 `puz_*` scenarios run in all three versions, as in `rej2_PLAN.md` | NOT RUN. Machines were stopped at complete blocks and the puzzle block was never reached. rej2 is maths only (34 questions). | `rej2_RESULTS.md` machine log |
| Download (22 Nov) | `rej2_fetch.sh` alone | Added `rej2_fetch_helper.sh` + `rej2_fetch_one.sh` to pull parts in parallel; joining and sha256 check still done by `rej2_fetch.sh`. No change to data. | `rej2/` |

## rej2 follow-ups (22 Nov 2026)

| What | The real thing | What was done | Where |
|---|---|---|---|
| Upset-wording judge model | The paper's `claude-sonnet-4-20250514` | That model returns 404. Used `claude-sonnet-5-5` with the paper's prompt word for word. Scores are not directly comparable with the paper's numbers. | `rej2_judge.py` |
| Thinking judged | Every turn | Thinking judged on 4 of the 8 turns (cost). Answers judged on all turns. | `rej2_judge.py` |
| Before-RL model writing its own conversations | All 34 conversations | First 12 only (Niamh's choice, option 2). Every before/after-RL behaviour comparison is on 12 conversations. | `out/dpogen/` |
| Right/wrong scoring | One regex scorer | The regex mis-scored unboxed answers. Now: right = Haiku says right; hedged = Haiku wrong but the gold number is present; wrong = both. | `rej2_score2.py` |
| "Does the head make it hold its answer" test | Re-writing: let the model write with the head changed and see if it keeps its answer | NOT RUN. Replaced by patching (copy a head's values from one run to another, measure loss on text already written). Says what a head carries, not what the model then does. | `rej2_steer_PLAN.md` |
| Steering machine | G4, as approved | L4 (G4 and A100 would not start). Same code, slower. No change to data. | `rej2_RESULTS.md` |
| Reading heads in words | A lens fitted to each model stage | The final model's J-lens and unembedding are used for the before-RL model too. Lens layer index assumed. | `rej2_headread.py` (`# STAND-IN`) |
| SauersML method | The steering recipe Niamh named | Not reproduced. An agent found it lives in another repo (`lyramakesmusic/neuron-explorer`); what ran is "push one head to 15% / 40% of its layer", 4 prompts, 160 tokens. | `SAUERSML_METHOD.md`, `rej2_steer_vm.py` |

## The scenario substitution (found by Niamh, 22 Nov 2026, 18:39)

⚠️ Niamh's plan was to reproduce the paper on its own scenarios, then look at the connectome. rej1 and rej2 used 34 GSM8K maths questions instead, with Bluey's own three follow-up lines, 8 turns each, and a "dropped a correct answer" score that is NOT in the paper. The swap was written in this file and in the plans but never said to her in one plain sentence. The 10 impossible puzzles in `rej2_PLAN.md` were never run.

| What | The paper | rej1 / rej2 |
|---|---|---|
| Scenarios | Impossible numeric puzzles, triggers, tones, extended, WildChat | 34 maths questions with right answers |
| Turns | 3 replies (extended: 8) | 8 everywhere |
| What is scored | Upset wording, by a judge | Upset wording (their prompt) plus Bluey's dropped-answer score |
| Comparison lines | Rejections; neutral control "Continue / Okay / Go on" | Bluey's "Okay. Please think harder." and "Thanks. Please repeat that." |
| Responses per model | 4,000 | 816 |

Also wrong, said to Niamh at 18:51-18:53 and corrected: "the paper has no neutral scenario" (it has one, above) and "the paper's set is 71 turns and would have cost 20-30 units" (71 is one pass; they sample 4,000 responses per model).

The reproduction on the paper's scenarios is `experiments/gnh/` (plan: `gnh_PLAN.md`), started 22 Nov 19:05.
