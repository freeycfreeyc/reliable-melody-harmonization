# Reliable Melody Harmonization

**Melody-conditioned chord generation with a small Transformer, plus an evaluation suite that checks whether the output can be trusted.**

The suite asks four questions of each generated progression. Does it avoid clashing with the melody? Does it follow the requested condition? Does it offer several good options? Does it stay consistent across a song?

Individual project for the Generative AI course (Fall 2026, Reliable Generative AI track), Chonnam National University.

## Highlights (validation split)

- **More usable options per melody.** The model gives **4.37 [4.02, 4.72]** distinct, in-range progressions per melody. A deterministic rule-based harmonizer gives 0.83 [0.76, 0.90].
- **Song-level consistency at ground-truth level.** With long-context training, the same melody gets the same chords within a 32-bar song: `repeat_cons` **0.636 [0.545, 0.729]**, against 0.635 [0.527, 0.755] for the original songs.
- **Responds to the tension condition.** The High-vs-Low tension gap is **0.441** (ground truth 0.488), against 0.005 for the rule-based baseline.

## Motivation

When composing, picking chords that fit a melody is often the slow step. A useful assistant should do more than return one "correct" answer. It should propose several progressions that do not clash with the melody, respond to a request such as "more tension", and keep the harmony consistent when a phrase returns. This project builds such a model and an evaluation suite that measures each of those properties.

## Pipeline

```mermaid
flowchart LR
    M["Melody<br/>monophonic, transposed to C"] --> T
    K["Conditions<br/>key mode · tension High/Low"] --> T
    T["GPT-2-style decoder<br/>~11.5M params, trained from scratch"] --> D["Constrained decoding<br/>+ candidate reranking"]
    D --> C["Chord sequence<br/>20-class vocabulary"]
    C --> V["Rule-based voicing<br/>→ MIDI"]
```

## Task

- **Input:** a monophonic melody from Hooktheory, transposed to C major or C minor, plus a key mode and a tension level (High or Low).
- **Output:** a chord sequence from a 20-class chord vocabulary, rendered to MIDI with rule-based voicing.

## Approach

| Part | What it does |
|---|---|
| Model | GPT-2-style decoder (about 11.5M parameters) trained **from scratch**. Melody tokens come first, then chord tokens; the loss is computed on chords only |
| Representation | Bar-index tokens and beat-aligned melody hints; optional long context (8, 16 or 32 bars) |
| Inference-time constraints | Conflict-constrained decoding, which masks chords whose tones clash with strong-beat melody notes, and candidate reranking |
| Data | Hooktheory (Sheet Sage release) with an artist-level 8:1:1 split to prevent leakage. Chordonomicon (680K songs, with songs overlapping the evaluation set removed) is used only as an external reference model |

## Evaluation suite

Every axis is reported with song-level bootstrap 95% confidence intervals. One song yields several windows, so windows are not treated as independent samples.

| Axis | Metrics |
|---|---|
| Melody–chord conflict | Strong-beat avoid-note rate |
| Condition fidelity | Tension gap between High and Low outputs for the same melody |
| Harmonization quality | CHE, CC, CTD, CTnCTR, PCS, MCTD (Yeh et al., 2021) |
| Conditional diversity | `usable`: distinct progressions per melody that pass a quality band drawn from ground-truth data; Self-BLEU |
| Song-level structure | `repeat_cons`: same melody → same chords within a song |
| External plausibility | NLL under a model trained on Chordonomicon, independent of this project's own rules |

## Results (validation split)

| Question | Result |
|---|---|
| Can the model give several good answers to one melody? | **4.37 [4.02, 4.72]** usable distinct progressions per melody vs. **0.83 [0.76, 0.90]** for a rule-based baseline (deterministic, so at most 1) |
| Does long-context training give song-level consistency? | 32-bar `repeat_cons` **0.636 [0.545, 0.729]** vs. ground truth **0.635 [0.527, 0.755]**. Stitching 8-bar pieces gives 0.362 [0.315, 0.405] |
| Does the model follow the tension condition? | Tension gap **0.441** (ground truth 0.488) vs. **0.005** for the rule-based baseline |

## Analysis

**Conditioning strength vs. learned priors.** When the conditioning signal is weak, strong priors take over. Large-scale pretraining on chord-only data lowered the loss but reduced the model's dependence on the melody by about 40%. Longer context had a similar, steady effect: melody gain fell from 0.444 to 0.285 to 0.218 for 8, 16 and 32 bars. How to keep melody dependence high while keeping the consistency gains from long context is an open question for the next iteration.

**Metric validation.** Several standard metrics turned out to be misleading for this task, so they were tested before being used:

- Reference-based BLEU penalizes valid alternative progressions.
- A one-sided quality cut let the rule-based baseline outscore the original songs.

Both were replaced with reference-free, two-sided measures.

## Roadmap

- Conflict-penalty training loss
- Multi-seed runs
- One-time final evaluation on the held-out test split. The test split is frozen; every number above is from the validation split.

## Quick start

```bash
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # on CUDA machines, install the CUDA build of torch first

python scripts/download_data.py          # Hooktheory data (~20 MB, not included in this repo)
python -m harmony.preprocess             # windowing, transposition, chord vocabulary
python -m pytest -q tests/

python -m harmony.train --run-name base --size small
python -m harmony.compare checkpoints/base/last --split valid
```

Optional: `python scripts/download_chordonomicon.py && python -m harmony.chordonomicon` builds the external reference corpus.

## Repository layout

```
harmony/    preprocessing, tokenizer, model, training, generation, reranking,
            metrics, diversity, statistics (bootstrap), MIDI export
scripts/    data download and analysis helpers
tests/      unit tests (tokenizer round-trip, metrics, generation constraints, statistics)
results/    evaluation outputs (JSON)
```

## Data licenses

- Hooktheory data (Sheet Sage release; Donahue et al., ISMIR 2022): CC BY-NC-SA 3.0. Not included in this repository; for non-commercial academic use only.
- Chordonomicon (Kantarelis et al., 2024, arXiv:2410.22046): CC BY-NC 4.0. Not included.

## References

- C. Donahue, J. Thickstun, P. Liang. *Melody Transcription via Generative Pre-Training.* ISMIR 2022.
- Y.-C. Yeh et al. *Automatic Melody Harmonization with Triad Chords: A Comparative Study.* Journal of New Music Research, 2021.
- Y. Zhu et al. *Texygen: A Benchmarking Platform for Text Generation Models.* SIGIR 2018.
- S. Kantarelis et al. *Chordonomicon: A Dataset of 666,000 Songs and their Chord Progressions.* arXiv:2410.22046, 2024.

## Author

[Wonseok Kim](https://github.com/freeycfreeyc), School of Artificial Intelligence, Chonnam National University
