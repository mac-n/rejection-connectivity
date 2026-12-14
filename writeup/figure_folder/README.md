# Figure folder (3 Dec 2026)

Niamh, 16:51: "let's do the thing my phd supervisor taught me to do and begin by organising the figures into a folder".
Every figure that exists for this project, in no particular order (the order is the story, which is hers to choose). Gathered by Bluey.

| File | What it shows | Claim it could support | Status |
|---|---|---|---|
| `method_four_steps.png` | Her four-step diagram from the slides: record, correlate, compare, zoom in | How the method works | Hers. Step 3's panels say "before RL / after RL" (from the RL-situations project); for this post they would say "neutral / rejection" |
| `distress_by_reply.png` | Distress score (paper's judge, 0 to 10) reply by reply, Gemma and OLMo, after rejection lines (solid) and neutral lines (dashed) | Gemma gets distressed under rejection, OLMo doesn't (reproduces Gemma Needs Help for Gemma) | Checked |
| `connectograms.png` | The strongest changed links under rejection as arcs around a circle, heads grouped into modules from the neutral connectome; red = move together more, blue = less | What the whole rejection change looks like | Checked. Pretty but hard to read: 250 to 300 arcs |
| `hubs_gemma.png` | Diagram: Gemma's two networks (12 tightening, 8 loosening hubs) and the partner heads between them, with what each writes | Gemma's change is two groups pulling apart, with partners switching sides | Structure checked. Words rough (plain vocabulary, no Gemma lens yet) |
| `hubs_olmo.png` | Diagram: OLMo's one network (18 tightening hubs, 2 weak loosening) and partners, with what each writes | OLMo's change is one network; its readable heads write "failed, cannot, correct" | Structure checked. Words from OLMo's lens, readable from layer 12 up |
| `hub_rank_vs_loudness.png` | Every head: rank by hub score against rank by loudness change | Ranking by loudness misses Gemma's whole loosening network and all its partners | Checked |

## Figures that don't exist yet (Bluey's suggestions, not made; hers to pick or ignore)

- **A correlation grid of the hubs and partners**, three panels: neutral, rejection, change. Gemma's two blocks pulling apart would be visible directly. Probably the most "connectome" picture of all. Laptop, minutes.
- **Reliability**: the change measured in odd conversations against even ones (split-half 0.86 Gemma, 0.83 OLMo). Laptop, minutes.
- **Where the heads look, reply by reply**: share of attention on earlier answers, Gemma vs OLMo (her despair-basin idea). Laptop, minutes.
- **The 8-turn conversations**: engagement of the rejection pattern and distress, turn by turn. Post hoc and confounded (turn number, Gemma's 1024-token window).
- **Knock-out results**, when the GPU runs.

## Added 3 Dec, 17:00 to 17:20: hubs drawn as hubs (Niamh's design), height = layer (her idea)

| File | What it shows | Status |
|---|---|---|
| `hub_spokes_gemma_L30H14.png` | Centre of Gemma's tightening network and six partners; five sit below it (it collects) | Links checked; words rough (plain vocabulary) |
| `hub_spokes_gemma_L51H10.png` | Centre of Gemma's loosening network and eight partners, mostly punctuation and formatting heads coming apart from it | Links checked; its own words from an SAE (layer 53, rough); partners' words rough. ⚠️ Reverse swap (18:40): L51H10 is MIXED, about as much "reply doesn't fit its context" as rejection (rank 15 in the rejection part, 10 in the mismatch part) |
| `hub_spokes_gemma_L50H1.png` | Second hub of Gemma's tightening network; all partners sit below it (it collects, like L30H14); L30H14 itself joins it under rejection (r -0.09 to +0.13) | Links checked; its own word 'wrong' read two ways that agree (plain vocabulary and SAE); partners' words rough |
| `hub_spokes_olmo_L16H21.png` | Centre of OLMo's network; almost all partners sit above it (it could broadcast); joins attempts/mistakes/correct heads, leaves template and topical ones | Links checked; words through OLMo's lens |

Arrows on spokes: the only direction influence can run (lower layer to higher), because a transformer reading fixed text never sends information down the layers.
That is a constraint, not evidence that influence happens. Script: `writeup/make_hub_spokes.py`.

## Added 3 Dec, 20:25: two new versions of the hub-vs-loudness figure (Niamh 20:18: "can we try versions of both 1 and 2?")
Same numbers as `hub_rank_vs_loudness.png` (script `writeup/make_fig2_alt.py`, data `writeup/fig2_cache.json`). Presentation only; no new results (freeze line 20:11).

| File | What it shows |
|---|---|
| `hub_vs_loudness_ladders.png` | Every head ranked twice, by her method (left) and by loudness change (right), same scale. The hubs and partners start together at the top and fan out down the loudness ladder. Her idea: "like the hypergamy chart". |
| `hub_vs_loudness_map.png` | The whole model as a grid (layer x head): the 100 loudest changes filled, hubs and partners ringed, plus a per-layer count strip. Shows WHERE each set sits: the loudest changes cluster in late layers (Gemma layer 48 alone has many), the hubs and partners lower down. |
| `hub_vs_loudness_map_v2.png` | The map again with Neon's six fixes (shared by Niamh 20:50: flat background, shared baseline, stacked colour strips, divider, fewer labels with leader lines, editorial header) and Niamh's pastel polka dots for the other heads (20:52). Middle layer of each set: Gemma loudness 48 vs connectome 37 (of 62); OLMo 20 vs 12 (of 32). Script `writeup/make_map_v2.py`. |
| `hub_vs_loudness_map_v3.png` | CALM version (spec from another Claude, shared by Niamh 21:09: "it currently is a WE HAVE IDEAS diagram"). One message: the connectome finds heads that loudness misses (Gemma 16 of 20 hubs not among the 100 loudest, OLMo 11 of 20). Equal-height panels, faded loudness squares, three ring types, one mirrored strip per panel (loudness left, connectome right), small grey labels, legend in one row, bonus caption on depth. Script `writeup/make_map_v3.py`. |
| (v3 final, 21:30) | Neon's last tweaks applied (via Niamh 21:26): grid squares a notch darker, L16H21 label pulled clear, no title full stop. Neon's "label L51H10" NOT applied (Niamh: Neon has the wrong head in context; L51H10 is mixed). **LOCKED: this replaces the scatter (`hub_rank_vs_loudness.png`) in the BlueDot draft, alongside the ladders.** |
| `hub_vs_loudness_map_v3_nostrip.png` | Same as v3 without the bar strips (Niamh 21:28: "maybe the specifics arent' worth the visual clutter? try it with just the model diagrams"). `NOSTRIP=1 python make_map_v3.py`. |
| `hub_vs_loudness_map_v3_nostrip_eyes.png` | The no-strip map with googly-eyed cameos on the four labelled heads (L50H1, L30H14, L16H21, L3H28), little relatives of the hub-diagram heads (Niamh 21:30: "if only we could put googly eyes on it somwhere lol"). `NOSTRIP=1 EYES=1 python make_map_v3.py`. |
| (eyes version, 21:36) | Googly-eyed face added to the legend as "hubs we zoom in on below" (Niamh 21:32: "yes i think we should keep them it adds continuity and sets up the second diagram"). **LOCKED for the BlueDot draft: `hub_vs_loudness_map_v3_nostrip_eyes.png`.** |

## 3 Dec, 21:58: hub diagrams tidied (review by another Claude, shared by Niamh 21:49: "hes not wrong lol but he's in pedant mode. still i think good to get it right")
- Grey "where it looks" tags moved off the lines: each partner's tag is a pill tucked under its name, on the outside; the eyes still look at it (her Muttley design kept).
  The hub's own tag now stacks just beyond its speech bubble (in OLMo it used to sit on two spokes).
- Legend shows "moves together less" only where a diagram has blue lines (not in L30H14 or L50H1).
- L50H1's "less: velocity" cut (cryptic, unimportant). L30H14's "less: improving, failure, understanding" kept (fits the failure-off finding).
- Captions halved; the long versions are kept in `hub_spokes_long_captions.md` for the post's text.
- 22:05 (review via Niamh 22:00): heights now honest: ONE ROW PER LAYER that appears, in order, evenly spaced (not to scale), with layer numbers on the left axis.
  Heads in the same layer sit level (OLMo's L16H23 beside the hub; Gemma's L28H6/L28H15, L30H14/L30H17, L26H10/L26H19). Before, a spacing rule had pushed heads off
  their layers so the two sides disagreed. Hub bubbles now take the position that touches the fewest lines. Arrows unchanged (always from the true layers).

## LOCKED, 3 Dec 2026 22:02 (Niamh: "okay now they are perfect let's lock them down.")
Do not change these without her say. Git tag `figures-locked-2026-12-03` marks the exact versions.
| Figure | File |
|---|---|
| Where loudness looks vs where the connectome finds the change (googly-eyed cameos) | `hub_vs_loudness_map_v3_nostrip_eyes.png` (replaces the old scatter) |
| Loudness misses most hubs (the fan / "hypergamy" chart) | `hub_vs_loudness_ladders.png` |
| Hub diagrams ("spider boys") | `hub_spokes_gemma_L30H14.png`, `hub_spokes_olmo_L16H21.png`, `hub_spokes_gemma_L50H1.png`, `hub_spokes_gemma_L51H10.png` (L51H10 is the mixed one: say so if used) |
Scripts: `writeup/make_map_v3.py` (NOSTRIP=1 EYES=1), `writeup/make_fig2_alt.py`, `writeup/make_hub_spokes.py`. Long captions for the post: `hub_spokes_long_captions.md`.

## 4 Dec 2026, 14:55: correction to the OLMo L16H21 entry (figure NOT changed: locked)
"almost all partners sit above it (it could broadcast)" is true only of the eight partners shown, which are the ones OLMo's lens can read (layer 12 up). Of L16H21's
30 strongest changed partners, 18 sit BELOW it (same as Gemma's L30H14, 19 of 30). The caption's "Almost all sit above it" misleads about the hub; changing it is Niamh's call.

## LOCKED again, 4 Dec 2026 16:37 (Niamh: "yes those are good, slightly less beautiful but much less misleading")
`hub_spokes_gemma_L30H14.png` and `hub_spokes_olmo_L16H21.png` now show the rest of each hub's 30 strongest partners as faint grey lines in their true layer rows
(no words), and their captions give the full count (OLMo 18 below / 10 above; Gemma 19 below / 10 above). Same filenames. The other locked figures are unchanged
(L50H1 and L51H10 checked byte for byte). Git tag `figures-locked-2026-12-04` marks these versions; `figures-locked-2026-12-03` keeps the old ones.
Script: `make_hub_spokes.py` (faint lines from `hub_top30.json`, made by `hub_top30.py`).
