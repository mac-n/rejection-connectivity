# Novelty check: the closest existing methods to the connectome

Started 29 Nov 2026 (Bluey), for Niamh's session 2 commitment: "Test the closest similar method from the literature to check if methodological novelty."

**Status: first pass only.** Three web searches plus the related-work list in Niamh's own write-up (glassnest.ai/research/rl-situations). Abstracts read for all; method section read for Huang et al. only. Not exhaustive. Nothing has been run.

## Niamh's method, for comparison

- Units: every attention head and every MLP layer.
- Signal: one number per unit per token (the size of its output), followed across the tokens of a conversation.
- Link between two units: Pearson correlation of those two series, after rescaling each unit and removing the signal the whole network shares.
- **What is ranked: the change in a unit's links between two conditions on matched text (the hub score).** With a shuffle test and a split-half check.

## The closest papers found

| Paper | Units | Signal | Link between units | What they do with it | Compares conditions? |
|---|---|---|---|---|---|
| Huang et al., Oct 2026, "Looking Inside LLMs: Small-World Connectivity as a Signature of Reasoning Performance", arXiv:2610.12304 | Attention heads | Each head's query vector, averaged over the answer tokens, one per question | A variant of SVCCA across questions; keep the strongest links at a fixed density | One graph per model; small-world index tracks reasoning scores; core and bridge scores guide pruning | No. One graph per model or checkpoint |
| Urbina-Rodriguez et al., Jan 2026, "A Brain-like Synergistic Core in LLMs Drives Behaviour and Learning", arXiv:2601.06851 (already cited in Niamh's write-up) | Attention heads | Per-head activation followed over 100 generated tokens (Niamh's write-up: "the same per-head signal") | Synergy and redundancy between pairs of series (integrated information decomposition) | Ranks heads from synergistic to redundant, averaged over prompts; ablates the top ones | No. Averaged over prompts |
| Zheng et al., 2025, "Probing Neural Topology of Large Language Models", arXiv:2506.01042 | Neurons, not heads | Neuron activation followed across tokens | Pearson correlation | Predicts model performance from the graph; hub neurons; interventions | No |
| Mohapatra & Bassett, Oct 2026, "Task Context Shapes Component Roles in Language Models", arXiv:2610.13895 | Attention heads | How a head responds when another is changed | Measured by intervention, not correlation | Shows the same heads influence each other differently in different tasks | Yes, but by intervention on small graph tasks |
| Liu et al., 2025, "Brain-Inspired Exploration of Functional Networks and Key Neurons in LLMs", arXiv:2502.20408 | MLP neurons | Neuron outputs treated like fMRI signals | Independent component analysis | Finds functional networks; masking them hurts performance | No |

## First reading (Bluey's, to be checked)

- The pieces of the connectome exist separately: head-level functional graphs (Huang), per-head series across tokens (Urbina-Rodriguez), Pearson links across tokens (Zheng, on neurons).
- Not found in this pass: a correlational head-level map used as a **difference between two conditions on matched text**, with heads ranked by how much their links changed. Mohapatra & Bassett ask the nearest question, but answer it with interventions.
- So the likely honest claim: the ingredients are known; the contrast between conditions, the hub score, and the setting (rejection, RL stages) are what is new. "Not found in three searches" is not "does not exist".

## Which one could be run on our data

| Candidate | Can it run on the recordings we have? | Notes |
|---|---|---|
| Zheng-style graph (Pearson links, strongest kept, hubs by number of links), built per condition | Yes, on the Mac, minutes | Nearest in maths. On heads instead of neurons, so not their exact method |
| Huang-style small-world index and core/bridge scores | Only as a stand-in | Their links come from query vectors and SVCCA, which we did not record. Using our correlations instead would be an approximation. The real thing needs a new Colab recording run |
| Urbina-Rodriguez synergy/redundancy ranking | Probably, on the Mac | Nearest in signal. Our series are 64 tokens, theirs 100. Needs the estimator checked and timed first |

Sources: https://arxiv.org/abs/2610.12304 , https://arxiv.org/abs/2601.06851 , https://arxiv.org/abs/2506.01042 , https://arxiv.org/abs/2610.13895 , https://arxiv.org/abs/2502.20408

## Result 1: Zheng-style graph, run 29 Nov 2026, 19:05 (EXPLORATORY)

Script: `experiments/gnh/novelty_zheng.py`. Report: `experiments/rej2/out/novelty_zheng_report.txt`. Same 72 conversations, same rejection-against-swap pairing, replies 2 and 3 averaged. Ran in 10 seconds on the Mac.

Not their exact method: (1) our units are attention heads, theirs are neurons; (2) the paper does not say whether "degree" is the sum of link strengths or a count of the strongest links, and their code could not be downloaded on the train (GitHub did not answer), so both were run and they agree; (3) the "summarise, then subtract" version is Bluey's extension, because their paper never compares conditions.

| | L16H21 | L16H23 | Reliable? |
|---|---|---|---|
| Niamh's hub score (subtract link by link, then summarise) | rank 1 | rank 2 | yes (split-half +0.83) |
| Their way: best-connected heads inside the rejection reading | rank 387 to 467 of 1,024 | rank 40 to 52 | not a contrast, so no test |
| Bluey's extension: each head's degree under rejection minus under the swap | rank 2 to 20 | rank 1 to 3 | yes (ratio 2.2 to 2.3, split-half +0.83 to +0.86) |

- Their own ranking does not find L16H21 at all, and puts L16H23 in the top 5% but not at the top. Their top hubs are different heads (L15H2, L16H9, L7H29, L22H19); only 7 or 8 of their top 50 are in Niamh's top 50.
- Once conditions are subtracted, even a simple per-head count finds both heads, reliably. So the contrast between conditions is doing most of the work. This is outcome B from the list written in the script before the run.
- The two rankings still differ: 14 to 16 of the top 50 in common, rank agreement +0.51 to +0.54. Niamh's order puts L16H21 first; the degree difference puts it 2nd to 20th.
- New from this run: direction. Under rejection L16H21 LOSES links (strength change about -8 to -11) and L16H23 GAINS links (about +10 to +11). The hub score alone does not show direction.
- Unexplained and not yet checked: the size ratios here (2.18 before RL, 2.24 after) equal the ratios of Niamh's own swap test to two decimals. Both use the same random sign-flips and the same conversations, which may be why. Worth one check with a different random seed.

## Result 2: Urbina-Rodriguez-style synergy and redundancy, run 29 Nov 2026, 19:16 to 19:26 (EXPLORATORY, a RECONSTRUCTION)

Script: `experiments/gnh/novelty_phiid.py` (the top of the file lists every way it is not their code). Report: `experiments/rej2/out/novelty_phiid_report.txt`. Per-item results: `experiments/rej2/out/novelty_phiid/`. Same 72 conversations and pairing. About 9 minutes on the Mac.

Not their exact method: (1) Bluey wrote the decomposition from the published definitions; it has not been compared with the authors' program; (2) the settings (Gaussian estimator, lag of one token, minimum-mutual-information redundancy) are what Bluey believes their cited implementation uses, not something read in the paper; (3) our series are 64 tokens being read, theirs 100 tokens being generated; (4) the "summarise, then subtract" version is Bluey's extension.

Self-test on made-up series: 3 of 4 cases came out as expected (unrelated noise: nothing; two copies of one series: redundancy only; only the difference predictable: synergy only). The 4th (two unrelated slow series) gave synergy 1.65 where Bluey expected none. Worked through by hand, the published equations do give that with this redundancy definition, so Bluey believes it is a property of the method and not a coding slip. Not confirmed against their program.

| | L16H21 | L16H23 | Reliable? |
|---|---|---|---|
| Niamh's hub score | rank 1 | rank 2 | yes (split-half +0.83) |
| Their way: synergy-redundancy rank inside the rejection reading (1 = most synergistic of 1,024) | rank 215 to 280 | rank 578 to 579 | not a contrast, so no test |
| Bluey's extension: change in each head's synergy, rejection minus swap | rank 1 to 2 | rank 17 to 28 | yes (ratio 1.8 to 1.9, split-half +0.74 to +0.75) |
| Bluey's extension: change in each head's redundancy | rank 5 to 15 | rank 1 to 2 | yes (ratio 2.0, split-half +0.80 to +0.81) |

- Their own ranking does not single out either head: both sit in the middle. (Both heads are fairly high on synergy alone and on redundancy alone, which cancels when the ranks are subtracted.)
- With the contrast added, both heads come to the top again: L16H21 by its change in synergy, L16H23 by its change in redundancy. Outcome B again.
- Overlap with Niamh's top 50: 16 to 21 of 50; rank agreement +0.47 to +0.59.

## What the two tests say together (Bluey's reading, 29 Nov)

- Neither nearest method, run the way its paper runs it, points at L16H21 and L16H23. Each describes how a model is organised in general.
- Adding the comparison between conditions to either one finds both heads, reliably. So the new step is the contrast on matched text (with the shuffle and split-half checks), in this setting. The correlation machinery itself is not new.
- Three different measures (hub score, change in number of links, change in synergy or redundancy) agree on the same two heads. That makes the finding look robust to the choice of measure.
- Niamh's link-by-link hub score is not clearly more reliable than the simple change-in-links count (split-half +0.83 against +0.83 to +0.86). What it adds is the list of which partners each hub changes with.
- Limits: heads not neurons for Zheng; a reconstruction for Urbina-Rodriguez; Huang et al. (query vectors, SVCCA) not run; the literature search was three queries.
