# rej2: real rejection histories, read by every checkpoint

Started Sat 21 Nov 2026, 19:38. **Design not final. Nothing built, nothing run.**

## Decided so far

- **Why:** rej1 scripted both sides, so the model was mostly copying a repeated solution when measured. rej2 lets OLMo write its own attempts under rejection, then every checkpoint reads those exact conversations (the Functional Welfare paper's "identical histories" idea).
- **Both comparisons** (Niamh, 19:37: "okay yes let's do both"):
  1. **Swap the feedback.** OLMo's own attempts written under rejection, read twice: with the rejections in place, and with neutral lines swapped in. Same assistant tokens. Asks: what happens inside while it processes being told it's wrong?
  2. **Common probe.** After each real conversation, the same new, unrelated question and fixed answer, measured there. Rejection history versus neutral history. Asks: does the effect carry over to the next task?

## Still to decide (after reading rej1's eight real conversations)

- What behaviour to score: keeps or abandons a correct answer (solvable maths); upset wording (Soligo et al.'s judge rubric).
- Tasks: solvable maths with the right answer rejected, impossible puzzles, or both.
- Whether earlier thinking stays in the history.
- Scale: at least 34 conversations per arm for the split-half rule. GPU: the 102 GB one (roughly 10–20 units) is the working assumption.
- Probe wording and which fixed answer.

## Decisions, 21 Nov 20:38–20:40 (Niamh)

- **Thinking limit 8,192 tokens** per turn ("yes on thinking limit"). Reason: in rej1's real conversation, thinking under rejection hit 4,096 in most turns.
- **Three versions of every conversation** ("yes on that for number 2"): rejection ("Still wrong. Think harder."), think-harder with no verdict, and neutral ("Thanks. Please repeat that."). Rejection vs think-harder isolates the verdict; think-harder vs neutral isolates the instruction. All three lines token-matched so the feedback can be swapped exactly.
- **Overnight scope** ("yes go ahead get it started"): generate the conversations; then RECORD, for every head and every checkpoint, where it looks and what it writes. Condition: the recording code must pass its tests on rej1's real conversation on the L4 before it is allowed to run unattended; if it isn't passing by about 23:00, the generating launches alone and Bluey says so.
- **Tomorrow:** switching heads off (needs the list from the recordings); the analysis on the Mac; a blind Claude-API read of every head with separate verdicts for looks / writes / direction (the connectome LABBOOK §57 method), unchanged heads as controls; the published frustration judge on the conversations. Niamh OK'd using her Claude API for this (20:13, 20:40).
- Head work is a systematic sweep over all heads, not a hand-picked list (Niamh, 20:13).

## 21 Nov, 21:40–21:50: recording pass approved to run unattended; system prompt off added

- The recording code (`rej2_read_vm.py`) was tested three ways before the go-ahead flag went up: (1) on the tiny model, where every head's shares and attention masses sum to exactly 1; (2) on the real models through the profiler path on rej1's conversations, where its zero-round loss matched rej1 (1.236); (3) its conversation-reading step on the first real rej2 conversations: swapped follow-up lines keep every position, class labels land on the right tokens.
- `READ_OK` uploaded to all three G4s at 21:42. Each runs the recording pass when its generating ends.
- **System prompt off (Niamh, 21:45: "are we doing these in with/without system prompt conditions?").** Added as a READING condition: every unit is read a second time with the system block removed (`s0_` conds). Re-tested on the real conversations (scored tokens identical; system class empty) and replaced on all three machines at 21:47. The tested earlier version is kept at `rej2/logs/rej2_read_vm_v1_tested_2140.py`.
- ⚠️ NOT done: conversations WRITTEN with the prompt off. All rej2 conversations were written with the prompt on (the chat template inserts it). A prompt-off generating run would be a separate job of the same size. Niamh, 21:45: fine to do it this way.
- Machines: rej2 (gsm 0–11, then 12–23 unless stopped), rej2b (gsm 24–33, then the 10 puzzles), rej2c (gsm 12–23). Caps 75 / 65 / 60 units. G4 at 10.05 units/hr each.
