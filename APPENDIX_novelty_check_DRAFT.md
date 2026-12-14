# Appendix: How the connectome compares with the closest existing methods

*Draft written by Claude (Claude Code) on 29 Nov 2026, from analyses run that evening at Niamh McCombe's direction. Not yet reviewed by Niamh. Exploratory.*

## Why this check

The connectome correlates the activity of attention heads across tokens, then ranks heads by how much their correlations change between two conditions. Correlating units inside a language model is not new. This appendix asks which part of the method, if any, is.

## The closest methods found

A short literature search (three queries, plus the related work already cited in the original connectome write-up) found three close relatives.

| Paper | Units | How units are linked | Compares conditions? |
|---|---|---|---|
| Zheng et al. (2025), *Probing Neural Topology of Large Language Models*, arXiv:2506.01042 | Neurons | Pearson correlation of activation across tokens | No |
| Urbina-Rodriguez et al. (2026), *A Brain-like Synergistic Core in LLMs Drives Behaviour and Learning*, arXiv:2601.06851 | Attention heads | Synergy and redundancy between pairs of head-output series | No |
| Huang et al. (2026), *Looking Inside LLMs: Small-World Connectivity as a Signature of Reasoning Performance*, arXiv:2610.12304 | Attention heads | Similarity of query vectors across questions | No |

Each builds one map per model and uses it to describe how the model is organised in general. None compares two conditions on matched text. Mohapatra & Bassett (2026, arXiv:2610.13895) do compare tasks, but by intervening on small graph tasks, not by correlation.

## The test

The first two methods were run on the same recordings as the main result: 72 conversations from the Gemma Needs Help rejection scenarios, read by OLMo 3 7B Think before and after RL, with rejection lines compared against the same text with neutral lines swapped in.

Each method was run two ways:

1. **As published:** its own ranking of units, inside the rejection condition only.
2. **With a contrast added:** its per-head score under rejection minus its score under the neutral swap, paired by conversation. This step is not in either paper.

The question for each: where do the connectome's two hub heads, L16H21 and L16H23, rank out of 1,024?

## Results

| Method | L16H21 | L16H23 | Split-half reliability |
|---|---|---|---|
| Connectome hub score | 1 | 2 | 0.83 |
| Zheng-style, as published (best-connected heads) | 387 to 467 | 40 to 52 | not applicable |
| Zheng-style, with contrast (change in number of strong links) | 2 to 20 | 1 to 3 | 0.83 to 0.86 |
| Urbina-Rodriguez-style, as published (synergy-redundancy rank) | 215 to 280 | 578 to 579 | not applicable |
| Urbina-Rodriguez-style, with contrast (change in synergy) | 1 to 2 | 17 to 28 | 0.74 to 0.75 |
| Urbina-Rodriguez-style, with contrast (change in redundancy) | 5 to 15 | 1 to 2 | 0.80 to 0.81 |

Ranges cover the before-RL and after-RL models and, for Zheng, two ways of counting links.

## What this shows

- Run as published, neither method singles out the two heads. They find the heads that are well connected, or synergistic, in general.
- With the contrast between conditions added, both methods bring the same two heads to the top, reliably.
- So the new step is the contrast on matched text, with its reliability checks, applied to this setting. The correlation step itself is shared with earlier work.
- Three different measures agree on the same two heads, which suggests the finding does not depend on the choice of measure.
- The connectome's link-by-link score is not clearly more reliable than a simple change in link count. What it adds is which partners each hub head changes with.
- The link count also gives a direction: under rejection L16H21 loses strong links and L16H23 gains them.

## Limits

- Zheng et al. work on neurons. Here their approach was applied to attention heads, because no neuron recordings exist for these conversations. Their paper does not say exactly how a unit's "degree" is counted; two readings were run and agreed.
- The Urbina-Rodriguez analysis is a reconstruction from the published definitions (Gaussian estimator, lag of one token, minimum-mutual-information redundancy). It was not checked against the authors' program, and those settings are assumed, not confirmed from the paper. The series here are 64 tokens being read; theirs are 100 tokens being generated.
- Huang et al. was not run. It needs query vectors, which were not recorded.
- The literature search was brief. A closer method may exist.

## Code

`experiments/gnh/novelty_zheng.py` and `experiments/gnh/novelty_phiid.py`. Each lists, at the top, every way it differs from the paper it follows, and the predictions written down before it was run.
