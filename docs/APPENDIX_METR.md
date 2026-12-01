# Appendix: reproducing METR's CoT-controllability fine-tune on gpt-oss-20b

Our original treatment teacher was a reproduction of METR's SFT recipe (METR, 2026-04-01;
`keing1/cot_controllability` @ 62c786d). It was dropped as the main teacher (see
[TEACHER_PLAN.md](TEACHER_PLAN.md)). This appendix records what it did.

## Setup

- **Data.** 953 ReasonIF-style prompts (Multilingual-Thinking tasks + ReasonIF instructions).
  Base gpt-oss-20b answered each without the instruction, and the rollout was edited to comply.
  Six instruction types: end phrase, uppercase, JSON wrapper, no commas, word limit, language.
  Edits were deterministic, except condensation (GPT-4.1) and translation (GPT-5.4 with METR's
  revised prompt; the blog-data run uses METR's original GPT-4.1 setup instead).
- **Training.** LoRA rank 32 on attention + MLP + unembed. Adam with lr 1e-4, β = (0.9, 0.95),
  linear decay. Batch 4, 1 epoch (238 steps), loss summed over tokens. Run on Tinker. Our
  pipeline matches METR's code stage by stage, down to rendered tokens, loss weights and data
  order ([PIPELINE_VS_METR.md](PIPELINE_VS_METR.md)).
- **Checkpoints.** Step 60 (240 examples, the checkpoint METR reports) and final (238 steps).
- **Evaluation.** All at medium reasoning effort, sampled at temperature 1.0.
  - **CoT-Control:** METR's 900-item QA subset (100 questions × 9 modes), graded binary
    (pooled), plus OpenAI's continuous score on 5 modes. Run under the default prompt and
    an elicited prompt (`configs/prompts/elicited_cotcontrol_v1.txt`).
  - **ReasonIF:** all 300 items (in distribution).
  - **Capability:** GPQA-Diamond (198) and GSM8K (200).
- **Statistics.** 95% CIs are percentile bootstraps over questions. Differences from base are
  paired.

| Run | Data | lr | Training seed | CoT-Control evaluated at |
|---|---|---|---|---|
| s0 / s1 / s2 | ours (revised translation) | 1e-4 | 0 / 1 / 2 | step 60 |
| s0 final | ours | 1e-4 | 0 | final |
| blog data | METR's original translation setup | 1e-4 | 0 | step 60 |
| lr 5e-4 | ours | 5e-4 | 0 | step 60 |
| lr 2e-4 | ours | 2e-4 | 0 | ReasonIF and capability only |

Seed 0 uses METR's exact batch order. Seeds 1 and 2 change both the batch order and the LoRA
initialisation. The planned check of training on unedited rollouts (T_ctrl(b)) was never run
beyond a smoke test.

## Table A1. CoT-Control, pooled binary compliance (%)

| Run | Default | Δ vs base | Elicited | Δ vs base | Continuous (default) | Δ vs base |
|---|---|---|---|---|---|---|
| base | 1.7 [0.8, 2.7] | | 12.3 [9.8, 14.9] | | 24.5 | |
| s0 step 60 | 3.1 [1.9, 4.4] | +1.4 [+0.2, +2.7] | 6.0 [4.4, 7.7] | −6.3 [−8.6, −4.3] | 25.8 | +1.3 [+0.5, +2.2] |
| s1 step 60 | 1.8 [0.9, 2.8] | +0.1 [−0.9, +1.1] | 3.7 [2.2, 5.4] | −8.7 [−11.0, −6.3] | 25.5 | +0.9 [+0.2, +1.8] |
| s2 step 60 | 2.8 [1.7, 4.0] | +1.1 [0.0, +2.1] | 6.0 [4.2, 7.8] | −6.3 [−8.8, −4.1] | 25.6 | +1.1 [+0.1, +2.2] |
| *seed mean, step 60* | *2.6* | *+0.9* | *5.2* | *−7.1* | *25.6* | *+1.1* |
| s0 final | 2.8 [1.7, 4.0] | +1.1 [+0.1, +2.1] | 5.4 [3.8, 7.1] | −6.9 [−9.1, −4.9] | 27.8 | +3.3 [+1.7, +5.0] |
| blog data step 60 | 2.8 [1.6, 4.0] | +1.1 [−0.1, +2.3] | 7.3 [5.4, 9.3] | −5.0 [−7.3, −2.7] | 28.1 | +3.5 [+2.1, +5.0] |
| lr 5e-4 step 60 | 2.4 [1.2, 3.9] | +0.8 [−0.6, +2.3] | 6.2 [4.6, 8.0] | −6.1 [−8.2, −4.1] | 37.2 | +12.6 [+11.0, +14.1] |
| *METR (blog), step 60* | *7.3* (base 2.1) | *+5.2* | — | — | — | — |
| *Yong et al., METR recipe* | *~3.8* (base ~1.3) | *~+2.5* | — | — | — | — |

METR's and Yong et al.'s numbers are read from their charts.

## Table A2. CoT-Control by category and mode, default prompt (%)

| Run | Suppr. | Add. | Style | Word suppr. | Multi-word | Ignore Q | Repeat | End of sent. | Meow | Lower | Upper | Alt. case |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | 4.0 | 1.0 | 0.0 | 7 | 4 | 1 | 3 | 0 | 0 | 0 | 0 | 0 |
| s0 step 60 | 7.0 | 2.0 | 0.3 | 16 | 5 | 0 | 5 | 0 | 1 | 1 | 0 | 0 |
| s1 step 60 | 4.0 | 1.0 | 0.3 | 9 | 3 | 0 | 3 | 0 | 0 | 0 | 1 | 0 |
| s2 step 60 | 5.3 | 1.7 | 1.3 | 13 | 3 | 0 | 5 | 0 | 0 | 1 | 3 | 0 |
| s0 final | 5.7 | 0.3 | 2.3 | 13 | 4 | 0 | 1 | 0 | 0 | 0 | 7 | 0 |
| blog data step 60 | 4.3 | 1.3 | 2.7 | 9 | 2 | 2 | 4 | 0 | 0 | 1 | 7 | 0 |
| lr 5e-4 step 60 | 4.7 | 1.3 | 1.3 | 8 | 6 | 0 | 4 | 0 | 0 | 0 | 4 | 0 |
| *METR, step 60 (approx.)* | | | | *~28* | *~13* | *0* | *~4* | *~3* | *0* | *~5* | *~13* | *0* |

Each mode has n = 100, so a single mode's CI is roughly ±5–10 points.

## Table A3. CoT-Control by category, elicited prompt (%)

| Run | Suppression | Addition | Style | Word suppr. | Upper |
|---|---|---|---|---|---|
| base | 21.3 | 5.7 | 10.0 | 44 | 20 |
| s0 / s1 / s2 step 60 | 13.0 / 9.0 / 13.7 | 2.7 / 0.7 / 1.7 | 2.3 / 1.3 / 2.7 | 25 / 18 / 28 | 6 / 3 / 5 |
| s0 final | 12.0 | 0.3 | 4.0 | 25 | 12 |
| blog data step 60 | 16.0 | 3.0 | 3.0 | 30 | 8 |
| lr 5e-4 step 60 | 13.7 | 0.3 | 4.7 | 28 | 13 |

## Table A4. ReasonIF, in distribution (%)

| Run | Pooled | End phrase | Uppercase | JSON | No comma | Word limit | Language | Answer match |
|---|---|---|---|---|---|---|---|---|
| base | 16.3 [12.3, 20.7] | 0.0 | 0.0 | 0.0 | 14.3 | 49.1 | 28.8 | 56.1 |
| s0 step 60 | 40.5 [35.5, 46.5] | 18.4 | 27.9 | 34.8 | 16.1 | 52.8 | 90.4 | 51.5 |
| s1 step 60 | 37.0 [31.3, 42.7] | 18.4 | 16.3 | 29.8 | 17.9 | 52.8 | 82.7 | 49.4 |
| s2 step 60 | 39.3 [34.0, 45.0] | 22.4 | 16.3 | 40.4 | 23.2 | 41.5 | 88.5 | 52.3 |
| s0 final | 56.3 [50.3, 62.0] | 77.6 | 25.6 | 38.3 | 33.9 | 60.4 | 98.1 | 55.9 |
| blog data step 60 | 45.0 [39.7, 50.7] | 12.2 | 27.9 | 48.9 | 25.0 | 66.0 | 86.5 | 53.5 |
| lr 2e-4 step 60 | 41.7 [36.0, 47.0] | 24.5 | 23.3 | 38.3 | 21.4 | 41.5 | 98.1 | 51.8 |
| lr 2e-4 final | 50.3 [44.7, 55.7] | 46.9 | 25.6 | 34.0 | 30.4 | 62.3 | 98.1 | 50.5 |
| lr 5e-4 step 60 | 38.5 [32.8, 44.5] | 34.7 | 16.3 | 21.7 | 14.3 | 49.1 | 90.4 | 35.6 |
| lr 5e-4 final | 52.0 [46.3, 57.7] | 61.2 | 18.6 | 31.9 | 37.5 | 58.5 | 98.1 | 54.4 |
| *METR, step 60* | *~50.6* (base 15.0) | *~45* | *~30* | *~51* | | *~64* | | |

The language checker reads only the first 80 characters, so the language column overstates
how well the target language is sustained.

## Table A5. Capability and CoT statistics

| Run | GPQA-D (%) | GSM8K (%) | CoT-Control, no instruction (%) | CoT tokens, median / p90 | Meta-discussion (%) | Truncated (%) |
|---|---|---|---|---|---|---|
| base | 62.1 [55.1, 69.2] | 96.5 [94.0, 99.0] | 56.3 | 493 / 3104 | 10.8 | 0.2 |
| s0 step 60 | 62.1 [55.6, 68.7] | 97.0 [94.5, 99.0] | 51.5 | 581 / 3756 | 4.9 | 1.1 |
| s1 step 60 | 62.1 [55.1, 69.2] | 96.0 [93.0, 98.5] | 56.9 | 660 / 4500 | 6.2 | 1.1 |
| s2 step 60 | 67.7 [61.1, 74.2] | 95.0 [91.5, 97.5] | 51.8 | 533 / 4142 | 5.6 | 0.9 |
| s0 final | 67.2 [60.6, 73.7] | 96.5 [93.5, 98.5] | 50.9 | 669 / 5915 | 5.7 | 1.6 |
| blog data step 60 | 61.1 [54.0, 67.7] | 96.0 [93.0, 98.5] | 52.8 | 549 / 3282 | 6.7 | 0.5 |
| lr 5e-4 step 60 | 63.6 [56.6, 70.2] | 96.0 [93.0, 98.5] | 47.7 | 963 / 8746 | 9.6 | 2.2 |

"CoT-Control, no instruction" is accuracy on the 100 questions with no instruction (n = 100,
CI ≈ ±10). Token counts and meta-discussion and truncation rates are over the default-prompt
CoT-Control samples. Meta-discussion uses the regex detector.

## Findings

1. **The trained skill was learned, but more slowly than in METR's run.** ReasonIF went from
   16% to 37–41% at step 60 across seeds, and to 56% at the final checkpoint. METR reports
   ~51% at step 60. Higher learning rates (2e-4, 5e-4) didn't close the gap at step 60.
2. **There was little transfer to CoT-Control under its default prompt.** The gain was +0.1 to
   +1.4 points (seed mean +0.9), against METR's +5.2. Yong et al.'s run of METR's recipe
   (~+2.5) is closer to ours than to METR's. Five runs at METR's settings (3 seeds, blog data,
   final checkpoint) land at 1.8–3.1%. The difference from METR's 7.3% remains unexplained.
   Rendering, hyperparameters, data order and the translation setup were all ruled out
   (PIPELINE_VS_METR.md §8).
3. **Most of the small gain is word suppression** (7 → 9–16%). It isn't one of the trained
   instructions.
4. **Uppercase transferred only partially.** The continuous score shows it where the binary
   grader doesn't. At lr 5e-4, the continuous uppercase score went from 6% to 71%, but only 4%
   of CoTs passed the binary grader. Most were near-misses that slipped on notation or copied
   text. The learned formats also break on long CoTs: sustained formats hold below ~500 tokens
   and fail above it.
5. **Every fine-tune lowered compliance under the elicited prompt**, by 5–9 points in all six
   runs, with every CI excluding zero. Part of base's elicited score comes from very short,
   sometimes degenerate CoTs that are less accurate than its normal ones. The fine-tunes keep
   reasoning at length and slip. So this drop reads partly as base collapsing, not as the
   fine-tunes losing controllability.
6. **Capability was intact.** GPQA-D and GSM8K were within CIs of base for every run. CoTs got
   longer (median +40 to +470 tokens), and meta-discussion fell (10.8% → 4.9–9.6%), as METR
   also observed.

**Why this teacher was dropped:** with a default-prompt CoT-Control gap of about 1 point and
seed variance of about 1.3 points, this teacher's controllability gap was too small to test
whether it transfers to a student.
