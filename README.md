# Reliable Melody Harmonization

A small Transformer that generates chord progressions for a given melody, and an evaluation suite that asks whether those progressions can be **trusted**: do they avoid clashing with the melody, follow the requested condition, stay diverse, and remain consistent across a song?

Individual project for the Generative AI course (Fall 2026, Reliable Generative AI track), Chonnam National University.

> **Status:** model training, constrained decoding, reranking, and the evaluation suite are done. The conflict-penalty loss, multi-seed runs, and the one-time final test evaluation remain. All numbers below are from the **validation split**; the test split is frozen.

## Task

- **Input:** a monophonic melody (Hooktheory, transposed to C major / C minor), a key mode, and a tension level (High / Low).
- **Output:** a chord sequence from a 20-class chord vocabulary, rendered to MIDI with rule-based voicing.

## Approach

| Part | What it does |
|---|---|
| Model | GPT-2-style decoder (about 11.5M parameters) trained **from scratch**; melody tokens, then chord tokens, with loss on chords only |
| Representation | Bar-index tokens and beat-aligned melody hints; optional long context (8/16/32 bars) |
| Inference-time constraints | Conflict-constrained decoding (masks chords whose tones clash with strong-beat melody notes) and candidate reranking |
| Data | Hooktheory (Sheet Sage release), artist-level 8:1:1 split to prevent leakage; Chordonomicon (680K songs) with evaluation-overlap songs removed, used as an external reference model |

## Evaluation suite

Each axis is measured with song-level bootstrap 95% confidence intervals (one song yields several windows, so windows are not independent samples).

| Axis | Metrics |
|---|---|
| Melody–chord conflict | Strong-beat avoid-note rate |
| Condition fidelity | Tension gap between High and Low outputs for the same melody |
| Harmonization quality | CHE, CC, CTD, CTnCTR, PCS, MCTD (Yeh et al., 2021) |
| Conditional diversity | `usable`: distinct progressions per melody that pass a quality band drawn from ground-truth data; Self-BLEU |
| Song-level structure | `repeat_cons`: same melody → same chords within a song |
| External plausibility | NLL under a model trained on Chordonomicon, independent of our own rules |

## Key results (validation split)

| Question | Result |
|---|---|
| Can the model give several good answers to one melody? | **4.37 [4.02, 4.72]** usable distinct progressions per melody vs. **0.83 [0.76, 0.90]** for a rule-based baseline (which is deterministic, so at most 1) |
| Does long-context training give song-level consistency? | 32-bar `repeat_cons` **0.636 [0.545, 0.729]** vs. ground truth **0.635 [0.527, 0.755]**; stitching 8-bar pieces gives 0.362 [0.315, 0.405] |
| Does the model follow the tension condition? | Tension gap **0.441** (ground truth 0.488) vs. **0.005** for the rule-based baseline |

**Negative result.** Strong priors crowd out the weak conditioning signal. Large-scale pretraining on chord-only data improved loss but cut melody dependence by about 40%, and longer context lowered it steadily (melody gain 0.444 → 0.285 → 0.218 for 8 → 16 → 32 bars).

**Evaluation lessons.** Several standard metrics misled us. For example, reference-based BLEU penalizes valid alternative progressions, and a one-sided quality cut let the rule-based baseline beat the ground truth. We replaced them with reference-free and two-sided measures.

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

- Hooktheory data (Sheet Sage release; Donahue et al., ISMIR 2022): CC BY-NC-SA 3.0. Not included in this repository; non-commercial academic use only.
- Chordonomicon (Kantarelis et al., 2024, arXiv:2410.22046): CC BY-NC 4.0. Not included.

## References

- C. Donahue, J. Thickstun, P. Liang. *Melody Transcription via Generative Pre-Training.* ISMIR 2022.
- Y.-C. Yeh et al. *Automatic Melody Harmonization with Triad Chords: A Comparative Study.* Journal of New Music Research, 2021.
- Y. Zhu et al. *Texygen: A Benchmarking Platform for Text Generation Models.* SIGIR 2018.
- S. Kantarelis et al. *Chordonomicon: A Dataset of 666,000 Songs and their Chord Progressions.* arXiv:2410.22046, 2024.

## Author

Wonseok Kim, School of Artificial Intelligence, Chonnam National University
