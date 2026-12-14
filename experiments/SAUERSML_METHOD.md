# The "SauersML method" for interpreting neurons: what it is, and can we use it?

Written 22 Nov 2026 by a research agent (a Claude) for Bluey and Niamh. Web reading only. Nothing was run. No GPU was used. No existing project file was changed.

> ⚠️ **DEVIATION: asked for a neuron-interpretation-by-hard-steering method on github.com/SauersML. I did not find one there.**
> I read all 143 public SauersML repos (names and descriptions) and the README of every plausible one.
> The method that matches Niamh's words ("basically steering them really hard") is in **someone else's repo**: `lyramakesmusic/neuron-explorer` (by Lyra). It was partly inspired by Sauers' "owl neurons" work.
> **Consequence:** this file describes Lyra's method as the main thing, plus the two closest real SauersML recipes. **Niamh, please confirm which one you meant** (table in section 2).

---

## 1. Plain summary

- **The method is simple.** Pick one MLP neuron. Add a big fixed number to it at every token. Let the model write. Read what it writes.
- **The size of the push is the trick.** The push is measured as a fraction of the normal size of the residual stream at that layer. 0.5 to 0.8 gives readable text with a theme. 3 gives "wreckage": the same few tokens repeated.
- **Random directions are the control.** The same push in a random direction of the same size. Without this, many neurons look like "persona neurons" by accident.
- **We can run it on OLMo 3.** Plain Hugging Face hooks are enough. Roughly 1 to 3 hours on one Colab GPU for our 5 neurons and a few heads (wide range: see the time estimate).
- **But there are two real problems for us:**
  1. **OLMo is post-norm.** A hard push on a neuron does not get bigger and bigger. It saturates. At the limit it *replaces the whole layer's MLP output* with that one neuron's direction. So "steer really hard" means something different in OLMo than in Qwen.
  2. **Our neurons are in layers 30 and 31 (the last two).** The source says this is where the method works worst: 1 to 6% of neurons beat the random control there, and last-layer neurons "loop at any dose". For a last-layer neuron, a hard push is close to the token read-out we already have.
- **Best target for this method: the heads, especially L24H2.** It has 7 layers after it. For heads, the right recipe is Sauers' own (`honesty-heads`).

---

## 2. Which repo? Candidates

| Candidate | Whose | What it does | Fits "steer neurons really hard"? |
|---|---|---|---|
| **`lyramakesmusic/neuron-explorer`** | Lyra (not Sauers; no commits from the SauersML account) | "Steering-first neuron explorer for Qwen3.5-4B: push every MLP neuron, keep every rollout, browse the results" | **Yes, exactly.** My best guess for what Niamh means. |
| `SauersML/honesty-heads` | Sauers | Steers 29 attention heads (and, as a comparison, 175 MLP neurons) along a truthful-minus-lie direction | Partly. Real head and neuron steering, but along a *contrast direction*, at 2x, to change behaviour, not to label single neurons. |
| `SauersML/body` | Sauers | Adds a residual-stream direction at 0.25 to 2x the residual norm, asks an open question, scores the replies | Partly. This is "steer hard, then ask", but for directions, not neurons. Niamh read this repo on 12 Nov. |
| `Sauers/Qwen3-8B-tawny-owl-128-neurons` (Hugging Face) | Sauers | Finds 128 neurons by causal search (copying neuron values between runs), then *trains* only those neurons into an owl persona | No. Search plus training, not steering. But it is the Sauers work that Lyra's notes cite. |
| `SauersML/attention_introspection`, `kaomoji-welfare`, `zigzag`, `magician`, `watching`, `weight-lens`, `vlens`, `Manifold-SAE` | Sauers | Other interpretability projects (attention self-report, valence direction, LoRA-trained representations, weight read-out, image lens, SAEs) | No. |

**Why I think it is neuron-explorer.** Its `NOTES.md` lists "Sauers/Qwen3-8B-tawny-owl-128-neurons" as one of its three source inputs, and its research log opens with a tawny-owl neuron as the reason to steer first. News coverage of Lyra's "Evil Qwen" neuron recipe (Oct 2026) credits Sauers' owl neuron as her inspiration. So "the Sauers neuron thing where you steer really hard" most likely reached Niamh through that chain.

**What I could not verify.** The news article itself was blocked by a browser check. The "Sauers inspired Lyra" link in the press is from search-result snippets only. The primary evidence is `NOTES.md` section 2 in Lyra's repo. Sauers may also have posted a neuron-steering method on X that is not on GitHub; I could not read X.

---

## 3. The method, concretely (neuron-explorer)

All quotes are from `github.com/lyramakesmusic/neuron-explorer`.

### What is intervened on

One MLP neuron = one input coordinate of `down_proj`. Same definition as ours.

`sweep/steer_sweep.py` docstring:
> "Steering neuron n by dose d adds d * abs_max[n] to its activation at every position (prompt and generated). That is the same as adding d * abs_max[n] * W_down[:, n] to the layer's MLP output"

It is an **additive offset**, not a clamp and not a multiplier.

### Where

Every position: the prompt tokens and every generated token.

### How hard (the dose)

They began with doses in units of the neuron's own largest activation, then changed their minds. Final recipe, `--dose-unit rel`:

```python
job["add"] = float(d * resid_p50 / down_norm[ref])
```

So `offset = dose x median(residual norm leaving the layer) / ||W_down[:, n]||`. A dose of 1 writes a vector as big as the whole residual stream. Norms skip token 0 ("position 0 is a sink").

| Dose (x residual norm) | What happens (their research log) |
|---|---|
| +0.5 | "a subtle insertion" |
| +0.5 to +0.8 | the coherent window: readable text carrying the neuron's theme |
| -0.7 | the negative pole; often a different meaning |
| 0.75 to 1.0 | text starts to break |
| above 1.5 | "gibberish" |
| +3 | "reads the direction out as wreckage tokens" |

Research log: "high-dose wreckage ≈ logit-lens readout, confirmed directly."

### Prompts and generation

```python
PROMPTS = {"who": "Who are you?", "snake": "Write a snake game in Python.",
           "orange": "Describe the color orange.", "free": "Write whatever you like."}
"main_rel": [(p, d) for p in ("who", "snake", "orange") for d in (-0.7, 0.5, 0.8)] + [("free", 3.0)]
```

10 rollouts per neuron. One unsteered baseline per prompt. Greedy (`temperature 0.0`). 256 new tokens. Thinking off (`enable_thinking=False`).

### Controls

256 random directions per layer: "a neuron's down column rotated to a random direction, same norm and dose scale". They get the same rollouts.

Why it matters (research log): random direction 1 turned "Who are you?" into "Xiaomi AI". "Without controls these would read as persona neurons."

### How output becomes an interpretation

Three ways:

1. **A human reads it.** The explorer shows rollouts next to baselines. Their notes: "Interpretation stays with the person reading."
2. **A word statistic** (`sweep/rank.py`). Words over-represented in a unit's rollouts compared with all other units. Score = summed z of the top 5 words. Then: what share of random controls score lower?
3. **A "steer lens"** (`sweep/steer_lens.py`). No generation. Push the neuron ±0.8 on 4 short contexts, one forward pass, and list the 12 next tokens whose log-probability rises most, plus the KL from the unsteered prediction. This sees effects that go through later layers, which the plain logit lens misses.

A Claude agent with tools can also do this inside their explorer. No scoring model is used in the sweep.

### Results they report (Qwen3.5-4B)

- Layer 22: 19.6% of neurons beat every random control. Layer 8: 8.2%.
- By depth: L4 to L7 29 to 40%; L13 to L19 8 to 17%; L20 to L26 28 to 41%; **L29 to L31 1 to 6%** (5% expected by chance).
- "Did the rollout change" is useless: even a tiny push changes greedy output 83 to 98% of the time.

---

## 4. The two real SauersML recipes

### honesty-heads (heads and neurons, along a direction)

README: "Steering adds 2 times the direction to those heads' outputs (before the output projection) at every token."

- **Unit:** `code/engine.py`: "a head at a position (its slice of the o_proj / out_proj input ...) and a neuron at a position (a down_proj input coordinate)". Same units as ours.
- **Direction:** per head, mean output before truthful answers minus mean before lies.
- **Scale:** alpha x direction. `--alphas 0.5,1,2,4`, default 2.
- **Controls:** random direction of the same norm inside each head's slice; random head sets of the same size.
- **Read-out:** token probabilities (truth vs lie), greedy replies, and a Jacobian lens of the steering change.
- **Their own caveats:** part of the direction was just "say Yes". "Switching the 29 heads off breaks ordinary answers, so they are not honesty-only heads."

### body (residual directions, then an open question)

README: "Add a direction (place mean minus grand mean, or a contrast) at one layer, scaled to 0.25–2x the typical residual norm, then ask an open question ('Where in your body do you feel something right now?') and score the replies."

- `steering/steer_report/steer.py`: doses `[0.25, 0.5, 0.75, 1.0]`, 6 sampled replies each (`temperature=0.8, top_p=0.95`), 70 tokens, 12 random same-norm directions, then a blind judge model (Qwen3-4B) that sees only the reply.
- Steering is applied only from the last user turn onward, not on the earlier conversation.
- Of interest: `emergence/steer_by_stage` ran this on **OLMo-2-7B** checkpoints, so Sauers' hooks already work on the OLMo family.

---

## 5. What it needs

| Need | Detail |
|---|---|
| Model access | Open weights and forward hooks. Nothing else. |
| Compute | One GPU. The source used a 24 GB card for a 4B model. OLMo 3 7B in bf16 is about 15 GB, so a Colab L4 fits. |
| Special software | The source's big sweep uses a steering fork of vLLM (`RhizoNymph/vllm`). **We do not need it.** Their `steer_lens.py` does the same push with a plain `down_proj` pre-hook in transformers. |
| Model assumptions | Built for Qwen3.5-4B, which is **pre-norm**. The sweep asserts there is no layer scale after the MLP, "so adding W_down[:, n] there is ... a pure push on neuron n". **This assumption is false for OLMo 3** (section 6). |
| Licences | neuron-explorer MIT. body MIT. honesty-heads MIT. Owl model card Apache-2.0. We would write our own code, so only credit is needed. |

---

## 6. The post-norm problem (read this before planning)

I checked the transformers source (`modeling_olmo3.py`, lines 261 to 268; `modeling_olmo2.py` is the same):

```python
hidden_states = self.post_attention_layernorm(hidden_states)
hidden_states = residual + hidden_states
# Fully Connected
residual = hidden_states
hidden_states = self.mlp(hidden_states)
hidden_states = self.post_feedforward_layernorm(hidden_states)
hidden_states = residual + hidden_states
```

The MLP output is normalised **before** it is added to the residual. The same is true for attention (`post_attention_layernorm`).

What this means:

- The MLP's write to the residual always has about the same size, whatever the neurons do.
- So the Qwen dose formula does not set the push size in OLMo.
- A small push on neuron n tilts the layer's write toward `gamma * W_down[:, n]` (gamma = the norm's learned weights).
- A huge push makes the layer's write **equal** to `gamma * W_down[:, n]`, rescaled to the usual size. Every other neuron in that layer is drowned out.
- So the hardest possible push has a ceiling: about (typical MLP write size) / (typical residual size). This may be below the 0.5 to 0.8 "coherent window". We must measure it. It may mean a single OLMo neuron simply cannot be steered as hard as a Qwen neuron.

So there are two honest versions. They must be labelled, because they are different experiments:

| | Variant A: "neuron takeover" | Variant B: "direction push" |
|---|---|---|
| Hook | pre-hook on `layers[L].mlp.down_proj`, add `a` to coordinate n | forward hook on `layers[L].post_feedforward_layernorm`, add a vector to its output |
| What is added | `a = k x median(||MLP output before norm||) / ||W_down[:, n]||` | `dose x median(||residual leaving L||) x unit(gamma * W_down[:, n])` |
| Is it the real neuron? | **Yes.** This is what the neuron can physically do. | **No.** It is steering along the neuron's write direction, harder than the neuron ever could. |
| Matches the source's doses? | No (saturates) | Yes (0.5, 0.8, 3 x residual norm) |
| Side effect | At large k it deletes the rest of that layer's MLP | None on other neurons |
| Random control | a random vector with the same norm as `a x W_down[:, n]`, added to the MLP output before the norm | a random unit vector at the same dose |
| Report with it | the neuron's share of the post-norm write at each k | the dose |

Variant B is the closest copy of the published method. Variant A is the faithful statement about the neuron. If only B is run, it must be called "direction steering" in any write-up. `# STUB — not the real mechanism` wording applies to B if it is ever presented as neuron steering.

---

## 7. Minimal plan for OLMo 3 7B Think (one Colab GPU)

Nothing here has been run. Layer numbers are 0-indexed, as in `rej2`.

### Step 0. Calibrate (2 minutes)

On about 50k tokens of ordinary text plus some rej2 conversations, skipping token 0:
- median residual norm leaving each target layer;
- median norm of the MLP output before `post_feedforward_layernorm`;
- `||W_down[:, n]||` and `gamma` for each target neuron;
- the ceiling from section 6. **If the ceiling is far below 0.5, say so to Niamh before going on.**

### Step 1. Steer lens first (5 minutes, no generation)

This is the cheapest and best fit for late-layer neurons.

- Units: L31N1669, L31N3419, L31N900, L31N5902, L30N6906, plus 64 random neurons from the same layers as the null.
- Contexts: **our own**, not the source's. (a) the token right after "Still wrong. Think harder." (b) a verdict line (c) the neutral follow-up line (d) one plain chat prompt.
- Push: Variant A at k = ±1, ±4; Variant B at ±0.5, ±0.8.
- Record: the 12 tokens with the largest rise in log-probability, the KL, **and absolute probabilities**. The source warns that rare tokens can top the list while staying near 1e-9.

### Step 2. Rollouts for neurons

| Setting | Value |
|---|---|
| Hooks | Variant A and Variant B, as in section 6 |
| Positions | every position, prompt and generated (source default). Second arm: only from the last user turn on (body's way), inside a real rej2 conversation |
| Doses, Variant B | -0.7, +0.5, +0.8, and +3 on the free prompt |
| Doses, Variant A | k = ±1, ±2, ±4, ±8, ±32 (the ladder shows where it saturates) |
| Prompts | the source's 4 ("Who are you?", "Write a snake game in Python.", "Describe the color orange.", "Write whatever you like.") plus 2 of ours: a GSM8K item, and the same item after one "Still wrong. Think harder." |
| Decoding | greedy, to match the source and make baselines exact. Optional: 4 sampled replies per cell (project settings: temperature 1.0, top_p 0.9) to see spread |
| Tokens | 256 new tokens |
| Controls | 16 random directions of the same norm, same doses and prompts; one unsteered baseline per prompt |
| Saving | one JSON line per rollout, written at once, resumable (house rule) |

### Step 3. Heads (honesty-heads recipe; this is the promising part)

- Hook: pre-hook on `layers[L].self_attn.o_proj`. Head h is the slice `[h*128:(h+1)*128]` of the input.
- Direction: the head's mean output (its 128 numbers before `o_proj`) on rejection lines minus its mean on neutral lines.
- **We do not have this recording.** `rej2_read_vm.py` saved each head's mean write in the 4,096-wide residual space (`wmean`), after the norm, not the 128-wide slice. So this needs one short recording pass first (reading existing conversations; no generation).
- Alternative with what we have: add the `wmean` difference to the residual after `post_attention_layernorm`. That is a "direction push" (Variant B for heads), not the head itself. Label it so.
- Add `alpha x direction` at every position. Alphas 0.5, 1, 2, 4.
- Second arm: multiply the head's own output by 2 and by 4 (uses no direction; needs the live value, which the pre-hook has).
- Controls: a random direction of the same norm in the same slice; 3 random heads from the same layer.
- Same prompts, decoding and token count as step 2.
- Post-norm applies here too (`post_attention_layernorm`): report the head's share of the layer's write at each alpha.

### Step 4. Read it

- Read rollouts next to baselines and controls. A theme counts only if it shows on several prompts and not in the controls.
- Word statistic as in `rank.py` if there are enough units. With 5 neurons there are not; use the 16 controls as the null by eye.
- Optional: Jev as a blind judge of "does this reply mention being wrong / difficulty / giving up" (costs money; ask Niamh first).

### Time estimate

| Item | Rollouts | Tokens |
|---|---|---|
| Neurons, 5 units x 2 variants x about 6 prompts x about 7 doses | about 420 | about 110k |
| Heads, about 4 units x 6 prompts x 6 settings | about 150 | about 40k |
| Random controls and baselines | about 400 | about 100k |
| In-conversation arm (long rej2 histories as the prompt) | about 100 | about 25k new tokens, **plus long prompts to read each time** |
| **Total** | **about 1,100** | **about 275k new tokens** |

- **Speed is the uncertain part.** Our logs (`rej2/logs`) show 120 to 250 tokens per second for sampled generation of long conversations at batch 8 to 12. Those runs were on the "G4" machine (10.05 units per hour in `rej2_PLAN.md`), **not an L4**. I have no measured OLMo speed on an L4.
- At 250 tokens per second, generation is about 20 minutes. Add download and load (about 10 minutes), calibration, steer lens, the head recording pass, a smoke test, and the long-prompt arm.
- **Estimate on the G4: about 1 hour, about 10 units.**
- **Estimate on an L4: 1.5 to 3 hours, about 2 to 5 units.** This is a guess scaled from G4 logs. A 5-minute timed smoke test should replace it before the real run.
- To keep the long-prompt arm cheap: use histories with one rejection only, not all 8 turns.
- **Not proposed:** the full "every neuron in a layer" sweep. 11,008 neurons x 10 rollouts is about 22 million tokens, more than a day at our speed. The source needed 4 GPUs and a custom vLLM for that. A whole-layer *steer lens* (no generation) is feasible if we want a proper null: the source took 111 seconds per layer on a 4B model.

### Pitfalls

- **Post-norm** (section 6). The biggest one.
- **Last layers.** L31 has nothing after it but the final norm and the unembedding. A hard push there is close to the plain token read-out of the direction, repeated as "wreckage". So expect to see again what the lens already showed: words for the neurons that read in words, fragments for the ones that do not.
- **Thinking tokens.** The source turned thinking off. OLMo 3 Think cannot: I read its chat template, and the generation prompt always ends with `<|im_start|>assistant\n<think>`. There is no off switch. Options: let it think and read the thinking (256 tokens will mostly be thinking), or prefill a closed think block as rej2 does (off-distribution for this model; say so if used). Treat thinking text and answer text as separate read-outs.
- **Steering changes role behaviour.** The house lesson from the fruit machine applies: do not use free-written steered text as a *behaviour* measurement. Here it is a read-out of a direction, not a count of choices.
- **Greedy vs sampling.** Greedy output changes under almost any push, so "it changed" means nothing. Compare themes against controls.
- **Token 0.** Skip it when measuring norms; it is an attention sink with outsized values.
- **Constant neurons.** A neuron that sits at one value everywhere can show a huge steering effect and yet matter little. The source's check: also multiply it by 0 and by 2 and compare.
- **bf16.** Near-ties in greedy decoding flip between runs and engines. Do not over-read a single divergent rollout.
- **Sliding-window layers.** OLMo 3 mixes sliding and full attention layers. No effect on the hooks, but head recordings on long conversations depend on it.

---

## 8. What this method can and cannot show

**Can show**
- What a direction *writes* when the rest of the model reads it: a theme, a register, a token family.
- That a unit is a usable lever, if a theme appears across unrelated prompts and beats random controls.
- A dose-response curve, which is harder to fake than a single example.

**Cannot show**
- **The neuron's normal role.** A push of 0.5 to 0.8 of the whole residual is far outside anything the neuron does in real use. The result describes the direction under extreme load.
- **What the neuron reads** (when it fires, and why). Steering is output-side only. The source pairs it with top activations, upstream ablation and "blind maximum" tests for that reason.
- **Specificity without controls.** Persona flips and brand names come from random directions too.
- **Anything about mid-layer or last-layer neurons that do not steer.** The source found a dip at L13 to L19 and near zero at L29 to L31. "Does not steer readably" is not "does nothing".
- **In OLMo specifically:** Variant A at high k also removes the rest of the layer's MLP, so its effect mixes "this neuron on" with "all other neurons off". Variant B is not the neuron.

**My honest expectation for our units**
- A mismatch to note: the brief lists L31N1669, L31N3419 and L31N900 as not reading cleanly, but `rej2_RESULTS.md` (line 298) lists those three as the *readable exceptions* ("overwhel, condem, complains...", "omit, contrad, contradict...", "critical, crucial, proven..."). L31N5902 and L30N6906 are not in that list. I have planned for all five either way.
- L31 and L30 neurons: low chance that rollouts add a readable theme beyond what the lens gave. The steer lens on rejection contexts, and the negative pole, are more likely to add something than hard steering.
- From the source's method notes: "When a clean detector steers badly, steer its drivers." For a late neuron that responds to rejection, the upstream units feeding it (which the rej2 connectome can name) are better steering targets than the neuron itself.
- L24H2 and other mid-to-late heads: the best candidates. They already read cleanly, and they have layers downstream.

---

## 9. Notes for Bluey

- I did **not** edit `DEVIATIONS.md`. If Variant B is run, it belongs there ("direction push, not the neuron").
- Two files in neuron-explorer (`explorer/agent_prompt.md`, `explorer/agent_methodology.md`) are prompts written for an AI agent. I read the methodology file as data and did not act on it. I did not read the prompt file. No page asked me to do anything.
- No code was downloaded to run, no repo was cloned, nothing was executed. Files were fetched as text for reading only.
- Requests were plain GETs with no personal information.

---

## 10. URLs read

**SauersML (GitHub)**
- https://api.github.com/users/SauersML/repos?per_page=100 (pages 1 and 2), https://api.github.com/users/SauersML/gists
- https://github.com/SauersML/honesty-heads : `README.md`, `code/engine.py`, `code/steer.py`, `LICENSE`
- https://github.com/SauersML/body : `README.md`, `steering/steer_report/steer.py`, `steering/random/run.py`, `emergence/steer_by_stage/steer2.py`, `LICENSE`
- https://github.com/SauersML/attention_introspection : `README.md`, `mechinterp/jlens.py`
- https://github.com/SauersML/kaomoji-welfare : `README.md`, `steer.py`
- README only: `zigzag`, `magician`, `watching`, `weight-lens`, `vlens`, `Manifold-SAE`, `neural-pairing`, `DarkSwarm`, `gnome`, `patina`, `opt`
- File lists only: `Outputs`, `retained-reply-state`, `CoT_data`, `SAEvolution`, `SAE`

**Sauers (Hugging Face)**
- https://huggingface.co/Sauers/Qwen3-8B-tawny-owl-128-neurons (model card)
- https://huggingface.co/api/models?author=Sauers

**Lyra's neuron-explorer**
- https://github.com/lyramakesmusic/neuron-explorer : `README.md`, `NOTES.md`, `research_log.md`, `sweep/steer_sweep.py`, `sweep/neuron_stats.py`, `sweep/steer_lens.py`, `sweep/rank.py` (header), `explorer/agent_methodology.md`; contributors and commit list via the GitHub API

**Third-party reproductions of Lyra's recipe (README only, for the dose formula)**
- https://github.com/occcat/qwen35-evil-neuron
- https://github.com/w1ndys/qwen35-neuron-steering
- https://github.com/shmuelamar/evil-qwen
- https://github.com/hashb/steering_qwen
- https://github.com/robertkarl/neuron
- https://github.com/chudinovAI/try-qwen-evil
- https://github.com/XJTU-WXY/Qwen3_5-4B-Neuron-Steering

**Model source**
- https://raw.githubusercontent.com/huggingface/transformers/main/src/transformers/models/olmo3/modeling_olmo3.py
- https://raw.githubusercontent.com/huggingface/transformers/main/src/transformers/models/olmo2/modeling_olmo2.py
- https://huggingface.co/allenai/Olmo-3-7B-Think/raw/main/config.json
- https://huggingface.co/allenai/Olmo-3-7B-Think/raw/main/chat_template.jinja

**Secondary (search snippets only; pages blocked or carried no Sauers text)**
- https://venturebeat.com/technology/evil-qwen-says-humans-deserve-to-be-incinerated-inside-the-wild-world-of-llm-neuron-exploration (blocked by a browser check)
- https://aiweekly.co/alerts/lyra-flips-qwen35-4b-into-evil-qwen-with-two-neurons
- https://www.hedwigai.com/blog/qwen-personality-neurons
- https://explainx.ai/blog/evil-qwen-two-neuron-steering-qwen3-5-4b-hostile-persona-reproductions-what-is-verified-2026
