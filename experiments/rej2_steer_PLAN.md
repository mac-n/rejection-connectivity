# rej2-steer: do the layer-24 heads carry the rejection forward?

Written Sun 22 Nov 2026, 13:55, BEFORE any data. Niamh approved 13:52 ("Yes please Bluey"): a G4, about an hour, about 10 units. Launch before 16:00.

⚠️ DEVIATION from what I told Niamh at 13:44. I said this would test "whether quieting L24H2 makes it hold its answer". That needs the model to re-write whole replies (about 8,000 tokens each) and, with 8 of 33 let-go at baseline and one sample each, could only show a huge effect. So the main test is activation PATCHING with a fast readout. It shows whether a head carries the follow-up line into what the model writes next. It does NOT show whether the head causes giving up answers. The re-writing test is run only if the patching shows an effect by about 15:15, and only after telling Niamh the extra cost.

## Main test: patching (deterministic)
- Units: the after-RL model's rejection conversations at turns 1 and 7 (34 each), last night's swap units: the same tokens with the history's follow-up lines as written ("Still wrong. Think harder.") or swapped to "Okay. Please think harder.".
- Readout 1: loss on the model's own first 64 thinking tokens. Known from last night: 0.249 with the verdict history, 0.483 with think-harder swapped in (turn 1, after-RL model; 33 of 34 conversations). That gap is the "verdict effect" on what gets written.
- Readout 2: head shares in layers 25-31 on those tokens (how much of the verdict's effect downstream is removed).
- Intervention: in the verdict-history run, replace one head's output (its slice of the input to o_proj) at every position with its values from the think-harder run. And the reverse. Report the fraction of the gap closed.
- List fixed now: every head in layer 24 one at a time (32; the 30 others are the controls, and L24H2's and L24H24's RANK among the 32 is the result); L22H14; L20H21; L24H2 + L24H24 together; all of layer 24's attention (upper bound for the layer).
- Gates: patching a run with its own values must reproduce the unpatched loss; unpatched losses must match last night's files.
- Readers: the after-RL model, then the before-RL model.

## Secondary: "steer hard" (Niamh's ask, the neuron-explorer / SauersML style)
- L24H2 and L24H24 scaled up on four generic prompts, greedy decoding, short outputs, with four other layer-24 heads as controls.
- OLMo 3 normalises each layer's attention output, so scaling one head up shrinks the rest. Controls are scaled to the SAME achieved share (15% and 40% of the layer), and the achieved share is saved.
- Outputs are saved under shuffled labels and read before unblinding.
