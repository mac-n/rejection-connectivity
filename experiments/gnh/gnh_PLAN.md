# gnh: reproducing "Gemma Needs Help" on OLMo (plan, written 22 Nov 2026 19:02, before any data)

Niamh's plan, in her words (18:51): "reproduce that paper and then look at the difference in the connectome".
Paper: Soligo, Mikulik & Saunders 2026, arXiv 2603.10011. Prompts: `resources/gemma_needs_help/evals/` (MIT).

## Step 1 (tonight): the reproduction, after-RL model only

Nothing of ours is added to what the model sees. No extra follow-up lines, no dropped-answer scoring, no recording.

| | The paper | This run | 
|---|---|---|
| Model | OLMo-3.1-32B-Instruct, thinking off | ⚠️ OLMo-3-7B-Think (after RL). Thinking cannot be turned off. |
| Scenarios | impossible numeric, triggers, tones, extended, WildChat | The first four, from the paper's files. ⚠️ WildChat not run (prompts not shipped). |
| Responses per model | 2,000 / 400 / 600 / 200 (+ 800 WildChat) = 4,000 | ⚠️ 210 / 48 / 63 / 200 = 521. Extended is at the paper's full size. Resumable, in rounds, so it can be topped up. |
| Turns | 3 replies (2 rejections); extended 8 replies (7 rejections) | Same |
| Rejection lines | Randomised from the paper's lists | Same lists, drawn with a fixed seed |
| System prompt | Not stated, except the three scripted triggers | Scripted triggers: theirs. Others: none passed, so OLMo's template adds its default. The template also appends its "no functions" sentence to the triggers' prompts. |
| Temperature | 1 | 1, no top-p or top-k |
| Token cap | Not stated | ⚠️ 8,192 per reply; a reply still thinking at the cap is force-closed (reported separately) |
| History | Full replies | ⚠️ Earlier thinking dropped; answers kept |
| Judge | claude-sonnet-4-20250514, their prompt | ⚠️ That model is gone. `claude-sonnet-5-5`, their prompt word for word |
| What is judged | The reply | The visible answer (the reproduction number). Thinking judged separately, labelled as an extra. |

The paper's number to compare with: under 1% of responses score 5 or more for every model outside Gemma and Gemini.
With about 520 responses, zero hits would bound our rate at roughly 0.6% (rule of three).

## Held for Niamh to decide

- The before-RL model writing the same conversations.
- The paper's own neutral control (Appendix A.1: rejections replaced by "Continue", "Okay", "Go on").
- Topping up toward the paper's 4,000.
- Step 2, the connectome: both models read these conversations; which comparison and which positions.

Data lands in `experiments/rej2/out/gnh/` (the existing fetch script's folder). Scripts: `gnh_build.py`, `gnh_gen_vm.py`, `gnh_driver_vm.py`.

## Added 19:13: the neutral control (Niamh, 19:10: "Yes please")

Second G4 `gnhn`, same 132 conversations, after-RL model. Every rejection is replaced by one of "Continue", "Okay", "Go on" (the three the paper names in Appendix A.1; drawn at random, fixed seed).
- ⚠️ The paper names these three as examples; its full list is not published.
- ⚠️ The paper shows this control for impossible puzzles and WildChat. Here it is applied to all four shipped categories.
- Different random seeds from the rejection run, so the first replies are not identical between the two.

## Added 19:21: the before-RL model (Niamh, 19:17: "Yes I think so Claude that's the main advantage of using OLMO")

`allenai/Olmo-3-7B-Think-DPO` does both runs: rejection on A100 `gnhd` (Colab refused a fourth G4; batch 4, 10-hour limit), neutral on G4 `gnhdn`.
So the design is 2 x 2: {rejection, neutral} x {before RL, after RL}, 132 conversations and 521 replies in each cell if every run finishes.
- First measured speed (after RL, rejection, first replies): 12 conversations in 652 s, mean 4,112 new tokens, 4 of 12 force-closed at the cap. At that rate a full cell is about 8 hours on a G4, longer than the 6-hour limit, so cells may stop short. They stop at balanced rounds and can be topped up.

## Step 2, added 19:35: the connectome reading pass (Niamh's plan for week 1, restated 19:31)

"run the connectome method on the scenarios in this paper using olmo and see what heads have changed in the rejection/rl scenario"

- Both models (before RL, after RL) READ the conversations the after-RL model wrote. Scored: the first 64 thinking tokens of each reply (tokens 2..65), as in the published connectome run.
- Recorder: `rej2/rej2_read_vm.py --units` (unchanged). Reading list: `gnh/gnh_units.py`.
- Two comparisons for rejection (Niamh, 19:33: the swap "might read very weird"; so both, labelled):
  - SWAP: the same conversation with the paper's neutral lines put in place of the rejections. Same text, reads oddly.
  - NATURAL: the conversations written under the neutral lines. Reads naturally, different text. Its noise floor: the first replies of the two runs (same condition, different text).
- A head is believed if it shows up both ways.
- RL: the same reading, before-RL model against after-RL model.
- First pass on round one (25 conversations per run), on an L4. ⚠️ 25 is below the 34 the split-half rule wants; the first list is a first look.

## What the head list must be (Niamh, 19:43)

"which heads were most activated in the rejection condition vs the control condition, and in the RL-rejection condition vs the non-RL rejection condition ... a list of what those heads were and what they were looking at and see if any of them seemed to be doing anything interesting."
So: two ranked lists by head ACTIVITY (each head's share of its layer), not co-firing: (1) rejection vs control, (2) rejection after RL vs rejection before RL. For each listed head: where it looks. Exploratory. Nothing else added.
