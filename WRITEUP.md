*Copied from [glassnest.ai/research/rejection-connectivity](https://glassnest.ai/research/rejection-connectivity/) on 14 Dec 2026. The web page is the master copy.*

Interpretability · welfare · first draft · 14 December 2026

# Functional Connectivity Changes under Repeated Rejection

[Watch the demo video (3:43) →](https://glassnest.ai/research/rejection-connectivity/demo/)

## Summary

In neuroscience, the functional connectome is a way of understanding what is happening inside the brain by looking at what parts of the brain are activated together. It works because function in the brain is distributed; it’s not like an electrical circuit where each piece has a clearly designated job. Neural networks appear to work the same way; interpreting each neuron or head in isolation from other components or from the context is often confusing and contradictory. Here, I apply the connectome method to Gemma 3 27B and OLMo 3 7B Think, to measure which attention heads start rising and falling together when a language model’s answers on impossible tasks are repeatedly rejected.

Using 72 conversations (70 for Gemma) from Gemma Needs Help (Soligo, Mikulik & Saunders, 2026) I find that repeated rejection reliably organises internal network of attention head co-activations. Split-half reliability tests find that the change per pair of heads between conditions is consistent across conversations; the correlation of changes between two halves of the data (odd- and even-numbered conversations) is 0.86 across 2 million pairs of heads for Gemma and 0.83 across 557K pairs for OLMo. Comparison to ranking heads by change in activation magnitude, a more commonly used interpretability technique which simply looks for heads where activations get louder or quieter across conditions, shows that the connectome method identifies a largely different set of heads, lower in the network than the heads whose activation magnitude changes most, as key focal points for understanding what changes in the rejection condition. Zooming in on the heads which are focal points of the connectome under rejection, we find that coherent multi-layer subnetworks of heads generate activations focused on rejection and failure, although in current experiments the rejection network does not predict expressions of distress in outputs or model rule breaking.

## 1. The connectome method

Language models are emergent systems. In emergent systems it is hard to see what is going on by breaking the system into isolated parts, whereas you can often break it into smaller interacting subsystems — as in fMRI functional connectivity in neuroscience, or pathway and co-expression network analysis (such as WGCNA; Langfelder & Horvath, 2008) in computational biology.

Interpretability also tends to underestimate context: properly understood, the context is part of the model. Which heads work together depends on the conversation. The connectome measures that model-in-context directly, building on my earlier post ([glassnest.ai/research/rl-situations](https://glassnest.ai/research/rl-situations/)).

![Four steps of the connectome method: record, correlate, compare, zoom in.](writeup/site_figures/fig1.png)

Figure 1. The four steps of the connectome method.

1.  **Record:** Record the output size of every attention head and MLP layer on every token. Here I record the first 64 tokens of replies 2 and 3 (OLMo’s thinking trace; Gemma’s visible reply, as Gemma 3 has no separate thinking trace).
2.  **Correlate:** Compute Pearson correlations across tokens to see which heads rise and fall together.
3.  **Compare:** Compare the correlation matrices between conditions and rank each head by how much its partnerships with every other head changed. This is its **hub score**; the top-ranked heads are **hub heads**.
4.  **Zoom in:** Check what the top hubs and their strongest partners attend to and what tokens or features they push toward (“write”).

To separate the rejection context from differences in reply wording, the main comparison uses a **context-swap control**: the exact same reply tokens are fed through the model once after rejection lines and once after neutral lines.

### How this fits with “already clean” native interpretability

A natural question is how a systems-level connectome relates to the recent wave of work arguing that native model components are already legible on their own—from Cammarata’s *Neural Networks Are Already Clean* (2026) and follow-ups on the neuron basis, to a9lim and treetown’s *Neuron Lens* and *Gated attention is already clean* (2026). At first glance, studying co-activation networks might look like a retreat from unit-level interpretability. In practice, the two approaches are complementary: native-basis work gives us a cleaner **parts list**, while the functional connectome measures **dynamic coordination in context**.

Even when individual units have clean average read and write directions, *Neuron Lens* itself highlights that outside the late “motor” layers, what a single firing actually does depends heavily on its surrounding context. Knowing what a head or neuron pushes toward on average does not tell you which subsystems lock together—or decouple—when a model is pushed into a specific regime like repeated rejection, particularly when the key hubs sit in middle layers and barely change in activation magnitude. The connectome surfaces those context-dependent coalitions first, before we decide which individual units are worth zooming in on.

The two methods also plug directly into each other on the tooling side. Both Gemma 3 27B and OLMo 3 7B Think use ungated attention, which helps explain why several of Gemma’s top hubs appear “not readable” at the whole-head level: without an elementwise output gate, a head’s value space has no privileged basis, and a single head-level norm averages across it. Two immediate bridges follow for the next stage of this work:

- **Cleaner zoom-ins without SAEs:** Fitting an **R-lens and S-lens** (using RelP propagation rules rather than raw Jacobians) provides both forward and backward reads from a single estimator, with lower mid-layer noise than a standard Jacobian lens—directly targeting the middle- and lower-layer partners of hubs like L30H14 and L16H21 that current lenses leave dark.
- **Channel-level connectomes in gated models:** Running the same repeated-rejection protocol on a gated-attention model (such as Qwen 3.5 or OLMo Hybrid) would let us compute functional connectivity over individual “attention neurons” rather than whole heads, testing whether the unreadable hubs resolve into clean, signed poles.

## 2. Why repeated rejection and impossible tasks

I pointed the connectome at repeated-rejection scenarios because recent real-world examples of misalignment have happened when models tried to solve impossible tasks. In OpenAI’s 2026 Hugging Face incident, an internal research model resorted to misaligned strategies on unsolvable evaluations; OpenAI’s technical report explicitly names “the presence of impossible tasks” as one cause.

Every scenario here comes from the public evaluations of *Gemma Needs Help* (Soligo, Mikulik & Saunders, 2026, arXiv:2603.10011): impossible puzzles where no valid answer exists, tone variations, 8-turn extended conversations, triggers, and simple factual questions. Each conversation is run under two follow-up conditions: repeated rejection lines telling the model it is wrong, or neutral follow-up lines (“Continue”, “Go on”).

I also care about these scenarios from a model welfare angle. In my own mind I do not separate safety and welfare cleanly: if repeated rejection on impossible tasks shifts how a model’s internals organise, understanding what happens inside matters both for preventing misalignment and for how we treat models.

## 3. What the connectome shows in Gemma and OLMo

On the outside, the two models react very differently. Scored with the *Gemma Needs Help* distress judge (0 to 10, run with Claude Sonnet 5.5), Gemma’s replies grow visibly distressed under rejection (49 of 276 rejected replies scored 5+, vs 9 of 276 after neutral lines). OLMo stays flat and technical throughout (0 of 276 replies and 0 of 276 thinking traces scored 5+ after RL).

Inside, repeated rejection reliably reorganises head partnerships in **both** models. (The ratio below is the size of the change divided by the 95th percentile of a permutation test that randomly flips which condition is which in each conversation; above 1 means p \< 0.05.)

- **Gemma 3 27B** (70 conversations): ratio **2.76**, edge split-half reliability **0.86**.
- **OLMo 3 7B Think** (72 conversations, after RL): ratio **2.24**, edge split-half **0.83** (almost identical before RL: 2.18 / 0.83).
- **Null baseline (no rejection):** splitting neutral conversations gives nothing reliable (split-half ~0 in OLMo, −0.34 in Gemma).

Two checks confirmed these hubs reflect the rejection lines rather than a swapped reply clashing with its context. A **reverse swap** (reading neutral replies after rejection lines) recovered the same pattern: about 79% of OLMo’s effect and 74% of Gemma’s comes from the rejection lines rather than mismatch. A **natural comparison** with no swapping at all was also reliable (split-half 0.75 in Gemma, 0.52 in OLMo) and recovered most of the same hubs, including OLMo’s \#1 hub.

The network shapes differ:

- **OLMo** forms one main network: 18 of its top 20 hubs gain **increased connectivity** (their links strengthen under rejection), with only 2 weak hubs of decreased connectivity.
- **Gemma** splits into 12 hubs with **increased connectivity** (links rise ~+0.09) and 8 with **decreased connectivity** (links fall ~−0.11). A test of whether one head’s own change explains all of its link changes showed that the increase is a genuine network forming, while most of Gemma’s decrease (6 of those 8 hubs) is single heads decoupling from their usual partners. (A few late formatting heads that decouple, such as L59H7 and L59H9, are also partly driven by context mismatch in the reverse swap.)

## 4. What the connectome sees that activation magnitude misses

Standard interpretability methods, such as measuring changes in activation magnitude per head (the size of each head’s output), would mostly not have found the same heads.

![Model maps of Gemma and OLMo comparing the 100 biggest activation-magnitude changes against the connectome’s hubs and the heads strongly linked to several hubs.](writeup/site_figures/fig2.png)

Figure 2. Every attention head in Gemma (left, 62 layers × 32 heads) and OLMo (right, 32 layers × 32 heads). Green squares show the 100 largest changes in activation magnitude (labelled “loudness” in the figure); rings mark the connectome’s top 20 hubs and the heads strongly linked to several of them. Googly-eyed heads mark hubs zoomed in on below.

- In Gemma, 16 of the 20 top hub heads are not included in the list of the 100 top heads that would have been found by activation magnitude (across all heads, hub score and activation-magnitude change correlate at Spearman r = 0.5).
- In OLMo, there is more overlap, and the two top hub heads are both in the top 5 by activation-magnitude change, but 11 of the top 20 hub heads are still not included in the top 100 by activation magnitude.
- Interestingly, the largest activation-magnitude changes cluster in higher layers while the connectome finds hub heads deeper down.
- In Gemma, some of the key hub heads barely change in activation magnitude compared with typical heads.

| Head | Rough write shift (logit lens) | Hub rank | Activation-magnitude change | Rank (of 1,984) |
|----|----|----|----|----|
| **L51H10** | not readable (*excess, judging*) | 3 (decreased connectivity; mixed†) | +2.0% | 852 |
| **L41H21** | not readable (*honestly*) | 5 (decreased connectivity) | −3.1% | 598 |
| **L37H11** | not readable (*verdicts, minimally*) | 11 (decreased connectivity) | −0.5% | 1,480 |
| **L28H15** | unreliable, scare, frightened, distrust\* | 65 (partner of 4 of top 8) | +2.9% | 654 |
| **L28H6** | errors, indignation | 43 (partner of 5 of top 8) | +2.2% | 814 |
| **L42H12** | insult, insulted | 20 | +7.2% | 174 |
| **L38H9** | critic, enemy | 45 | +7.5% | 160 |
| **L50H1** *(contrast)* | wrong | 2 | +24.6% | 11 |

\*Logit-lens readings are rough stand-ins until a Gemma R-lens and S-lens are fitted. An SAE reading of the heads’ outputs on these prompts did not confirm fear in L28H15, finding a failure/blame theme in L28H6 and L30H14 instead (Section 5).

†The reverse swap found L51H10 is mixed: about as much “the reply doesn’t fit its context” as rejection.

Median head: 1.6% change either way.

The connectome, by showing the hub structure as well as a ranking of which hubs changed the most, offers the opportunity to zoom in on any given hub and interpret its meaning in a larger context.

## 5. Two rejection hubs up close

Compared with many mechanistic interpretability plots, hub diagrams are relatively easy to read because they show a coherent network rather than isolated parts.

### Gemma: L30H14, the rejection hub

![Hub diagram for Gemma’s L30H14 showing six partners with interpretable lens outputs and 24 other strongest partners in faint grey.](writeup/site_figures/fig3.png)

Figure 3. Gemma 3 27B: L30H14 (hub \#1) and its 30 strongest changed partners (the 6 with interpretable lens outputs drawn in full; 24 as faint grey lines in true layer order). Arrows show the only direction information can travel in a forward pass (lower layer to higher), not proven causation. Speech bubbles are rough logit-lens readings.

L30H14 (layer 30 of 62) sits at the centre of Gemma’s increased-connectivity network (#1 for the effect of the rejection lines themselves). Under rejection, it moves together much more strongly with lower-layer heads: 19 of its 30 strongest partners sit below it and 10 above. Several lower partners jump their attention onto the rejection line (L28H6 attends to it 19% of the time vs 4% neutral). A Gemma Scope 2 sparse autoencoder reading of the context was used to supplement the logit lens readings shown above. One striking feature of the network uncovered by this is that two tightly linked heads push in opposite directions: L28H6 pushes defeat/failure/acknowledgement of errors *on* harder after rejection, while L30H14, the centre of this hub diagram, pushes failure and blame features *off*. In the rejection context its coupling with L28H6 jumps from near-zero to about 0.3.

### OLMo: L16H21, OLMo’s rejection hub

![Hub diagram for OLMo’s L16H21 showing eight partners with interpretable lens outputs and 22 other strongest partners in faint grey.](writeup/site_figures/fig4.png)

Figure 4. OLMo 3 7B Think (after RL): L16H21 (hub \#1) and its 30 strongest changed partners. Eight partners with interpretable outputs through OLMo’s Jacobian lens (layer 12 up) are drawn in full; 22 appear in faint grey.

While Gemma’s main hub was the centre of increased connectivity under rejection, with many other heads coming to move more in sync with it, OLMo’s main hub, L16H21, had some heads that synchronise with it and others that break away from it under rejection. Rejection causes it to sync more closely with heads that focus on themes of failure, mistakes and correctness, while a head which seems to have a focus on topical issues (L21H3) stops synchronising with this hub. The hub also includes many lower level heads which have not been interpreted, since OLMo’s Jacobian lens only reads heads from layer 12 up.

## 6. What I looked for and did not find

The connectome finds a reliable internal shift under rejection, but so far **it does not predict rule-breaking answers or visible distress**:

- **Rule-breaking answers:** Comparing Gemma conversations where the model submitted a rule-breaking answer to one of the 8 truly impossible puzzles (two of the paper’s ten puzzles turn out to be solvable) or gave up a right factual answer (24 conversations) against those where it did not (35 conversations) showed no reliable connectome difference (ratio 0.98, split-half +0.05). OLMo was the same (11 vs 50). Caveat: the groups are small, and recordings only cover the first 64 tokens of replies 2 and 3, whereas rule-breaking answers usually come later.
- **Distress:** In Gemma, how strongly one reply showed the rejection pattern (as found in the other conversations) did not predict the next reply’s distress score (Spearman partial *r* = −0.00, *p* = 0.99), and the SAE reading found essentially no emotion features.

Alongside OLMo building a reliable rejection network while staying calm on the outside, the cleanest reading is that **this network tracks the model’s internal response to repeated rejection, rather than directly measuring distress or rule-breaking.** (In one secondary check in Gemma, replies that showed the rejection pattern more strongly were slightly *calmer*, *r* = −0.30, *p* = 0.016, uncorrected — a possible hint that the network helps the model hold steady, not a finding.)

## 7. What comes next

Everything here is exploratory and correlational. For the full LessWrong post, I have three next moves:

1.  **Rule-breaking compared across prompts (from Aranguri, 2026):** The rule-breaking test in Section 6 compared rollouts within the same scenarios. Recent Goodfire work (Aranguri, 2026) found that a related internal signal (evaluation awareness) sits largely in the prompt as a distributional property rather than in a single rollout. The next question is whether scenarios that *often* lead to rule-breaking look different in the connectome from scenarios that *rarely* do. This runs for free on the recordings I already have — first checking whether rule-breaking rates vary enough across Gemma’s scenarios to test it, while keeping in mind the catch that different scenarios also differ in their wording.
2.  **An R-lens and S-lens for Gemma (and lower-layer OLMo partners):** Instead of fitting a standard Jacobian lens for Gemma 3 27B, fitting an R-lens and S-lens (using RelP propagation rules, as in *Neuron Lens*) provides both forward (output) and backward (input) reads from a single estimator with lower mid-layer noise. This will replace the rough logit-lens labels on L30H14 and its partners — testing whether the rejection hub really earns the name “incongruity head” — and illuminate the lower-layer partners in both Gemma and OLMo (below layer 12) that standard Jacobian lenses leave dark. This takes about 3 hours on a large GPU (waiting on a Colab G4/H100, with RunPod as a fallback).
3.  **Channel-level connectomes in a gated-attention model:** Because both Gemma 3 27B and OLMo 3 7B Think use ungated attention, several top hubs appear “not readable” at the whole-head level. Running the same repeated-rejection protocol on a gated-attention model (such as Qwen 3.5, which already has public R-lens and S-lens reads, or OLMo Hybrid) will let me compute functional connectivity over individual “attention neurons” rather than whole heads — testing whether those unreadable hubs resolve into clean, signed poles.

### References

- a9lim & treetown (2026). *Neuron Lens: Gated attention is already clean*. [neuron-lens.com](https://neuron-lens.com) / [github.com/stdlogits/neuron-lens](https://github.com/stdlogits/neuron-lens)
- Aranguri, S. (2026). *Logits as a new monitor for evaluation awareness*. Goodfire / LessWrong. [lesswrong.com/posts/PK7ZvFZxrgpYtrpF4](https://www.lesswrong.com/posts/PK7ZvFZxrgpYtrpF4/logits-as-a-new-monitor-for-evaluation-awareness-1)
- Anthropic. *jacobian-lens* (software). [github.com/anthropics/jacobian-lens](https://github.com/anthropics/jacobian-lens)
- Cammarata, N. (2026). *Neural Networks Are Already Clean*. Goodfire. [already-clean.goodfire.com](https://already-clean.goodfire.com/)
- Langfelder, P., & Horvath, S. (2008). WGCNA: an R package for weighted correlation network analysis. *BMC Bioinformatics*, 9, 559.
- McCombe, N. (2026). *Functional Connectivity Changes from Reinforcement Learning*. Glassnest. [glassnest.ai/research/rl-situations](https://glassnest.ai/research/rl-situations/)
- nostalgebraist (2020). *interpreting GPT: the logit lens*. LessWrong.
- OpenAI (2026). *The Hugging Face incident and other third-party impacts from misaligned models* (and technical report). [openai.com/hugging-face-incident-and-misalignment](https://openai.com/hugging-face-incident-and-misalignment/)
- Soligo, A., Mikulik, V., & Saunders, W. (2026). *Gemma Needs Help: Investigating and Mitigating Emotional Instability in LLMs*. arXiv:2603.10011.
