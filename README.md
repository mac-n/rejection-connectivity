# Functional connectivity changes under repeated rejection

Code and results for Niamh McCombe's project in the BlueDot Technical AI Safety Project Sprint (Nov to Dec 2026).

**Write-up:** https://glassnest.ai/research/rejection-connectivity/ (a copy is in [`WRITEUP.md`](WRITEUP.md))

## What this is

The method is the connectome. It asks which attention heads rise and fall together, and how that changes between conditions. It does not rank heads by how active they are.

1. Record every head, every MLP layer, every token.
2. Correlate: which heads rise and fall together (Pearson correlation).
3. Compare: for each head, rank how its correlations with every other head changed between conditions (the hub score).
4. Zoom in: what the top-ranked heads (hub heads) look at and what they write.

It was run on Gemma 3 27B and OLMo 3 7B, using the repeated-rejection scenarios from *Gemma Needs Help* (Soligo, Mikulik & Saunders, 2026, arXiv:2603.10011).

## Where things are

| What | Where |
|---|---|
| The connectome on the paper's scenarios (OLMo) | `experiments/gnh/` (`gnh_connectome.py`, `gnh_RESULTS.md`) |
| Gemma runs | `experiments/gemma/` |
| Earlier rejection experiments (maths pilot) | `experiments/rej1_*`, `experiments/rej2_*` |
| Side branch: reward-hacking models | `experiments/aisi/` |
| Changes from the original plans | `experiments/DEVIATIONS.md` |
| Figures and the code that makes them | `writeup/` |
| Demo video source (script, voiceover, animation) | `writeup/demo_video/` |
| Check against the closest published methods | `NOVELTY_CHECK.md` |
| Scenarios from *Gemma Needs Help* (MIT licence, Anna Soligo) | `resources/gemma_needs_help/` |

The results in the write-up are frozen at 3 Dec 2026. Files dated later are side branches.

This is research code as it was used during the sprint. Some paths point to the author's machine or to Google Colab.

## Licence and citation

MIT licence (see `LICENSE`). The files in `resources/gemma_needs_help/` keep their own MIT licence (Anna Soligo).
If you use this work, please cite it: GitHub's "Cite this repository" button gives the reference (from `CITATION.cff`).
