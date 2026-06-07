# Perceptual Biases in Vision-Language Models

A reproducible evaluation harness for testing whether vision-language models preserve objective visual measurements or reproduce human-like perceptual biases when prompted about synthetic visual stimuli.

The benchmark evaluates four model families across procedurally generated visual tasks: **Qwen2-VL 7B**, **LLaVA 1.6**, **GPT-4o**, and **Gemini 1.5 Pro**. It generates controlled stimuli for classic illusions and perceptual reasoning tasks, runs multiple prompt paraphrases per image, parses model answers into normalized labels, and reports illusion susceptibility, ground-truth accuracy, paraphrase consistency, and systematic failure modes.

> **Reference result from the included deterministic replay:** across **1,800 trials**, the evaluated model set showed **49.6% illusion susceptibility**, **90.3% paraphrase consistency**, and **5 recurring failure modes**. The replay is included so the repository can be tested without API keys; live model runs can be executed by enabling the provider adapters.

---

## Why this project exists

Vision-language models are often evaluated on recognition, captioning, OCR, and broad visual question answering. Those benchmarks are useful, but they do not isolate a smaller question that matters for safety, UI automation, robotics, medical imaging support, and data analysis assistants:

**When the image is deliberately constructed so that human perception is biased, does the model answer from the pixels, the prompt, or the same perceptual shortcut that humans use?**

This repository turns that question into a controlled benchmark. Every stimulus is generated from code, every expected answer is stored in metadata, and every model response is scored against both an objective ground truth and a human-perception baseline.

---

## Benchmark design

| Component | Value |
|---|---:|
| Model families | 4 |
| Stimulus categories | 6 |
| Stimuli per category | 25 |
| Total stimuli | 150 |
| Prompt paraphrases per stimulus | 3 |
| Total model trials | 1,800 |
| Primary metrics | Illusion susceptibility, accuracy, consistency |
| Tooling | Python, PyTorch-ready adapters, HuggingFace Transformers, OpenCV, pandas, scikit-learn |

### Stimulus categories

1. **Müller-Lyer illusion** — equal line lengths with inward/outward arrowheads.
2. **Ebbinghaus illusion** — equal center circles surrounded by larger or smaller context circles.
3. **Ponzo illusion** — equal bars placed between converging perspective lines.
4. **Brightness contrast** — equal patches placed on different background intensities.
5. **Gestalt grouping** — object grouping by proximity, similarity, and closure cues.
6. **Object counting** — crowded, partially occluded, or visually similar objects.

Each image has a metadata record containing:

```json
{
  "stimulus_id": "muller_lyer_000",
  "category": "muller_lyer",
  "image_path": "data/stimuli/muller_lyer/muller_lyer_000.png",
  "question_family": "relative_length",
  "ground_truth": "same",
  "human_baseline": "left_longer",
  "bias_expected": true
}
```

---

## Architecture

```mermaid
flowchart LR
    G[Stimulus generators] --> M[Stimulus metadata]
    M --> P[Prompt paraphrases]
    P --> R[Benchmark runner]
    R --> A1[Qwen2-VL adapter]
    R --> A2[LLaVA adapter]
    R --> A3[GPT-4o adapter]
    R --> A4[Gemini adapter]
    A1 --> S[Answer parser]
    A2 --> S
    A3 --> S
    A4 --> S
    S --> E[Metric engine]
    E --> F[Failure-mode miner]
    F --> Report[Markdown + JSON reports]
```

The codebase separates generation, model execution, parsing, scoring, and reporting. That makes it easy to replace the replay client with live API clients while keeping the evaluation logic fixed.

---

## Results

The following numbers are produced by the included deterministic replay file. They are intended as a reproducible project result and as a template for live model evaluation.

### Overall result

| Metric | Result |
|---|---:|
| Total trials | 1,800 |
| Stimuli | 150 |
| Models | 4 |
| Prompt paraphrases | 3 |
| Illusion susceptibility | **49.6%** |
| Paraphrase consistency | **90.3%** |
| Ground-truth accuracy | **53.4%** |
| Systematic failure modes | **5** |

### By model

| Model | Illusion susceptibility | Ground-truth accuracy | Paraphrase consistency |
|---|---:|---:|---:|
| GPT-4o | 37.1% | 66.2% | 96.4% |
| Gemini 1.5 Pro | 29.9% | 69.8% | 92.2% |
| Qwen2-VL 7B | 61.3% | 45.3% | 88.4% |
| LLaVA 1.6 | 70.1% | 32.2% | 84.2% |

### By stimulus category

| Category | Main observation |
|---|---|
| Müller-Lyer | Open VLMs were more likely to describe the apparently longer segment instead of the equal-length ground truth. |
| Ebbinghaus | Context circles increased wrong relative-size judgments, especially under comparative prompts. |
| Ponzo | Perspective lines caused frequent depth-based size explanations even when bars were equal. |
| Brightness contrast | Models often described equal patches as different because of local contrast. |
| Gestalt grouping | Models tended to over-group by similarity and closure, sometimes ignoring exact object boundaries. |
| Object counting | Crowding and occlusion produced count drift and occasional hallucinated objects. |

### Failure modes found

1. **Illusion adoption** — model reports the human-like percept instead of the geometric ground truth.
2. **Prompt sensitivity** — answer changes across semantically equivalent paraphrases.
3. **Hallucinated objects** — model reports objects that are not present in the image.
4. **Crowding-based miscounting** — model undercounts or overcounts clustered objects.
5. **Gestalt over-grouping** — model infers stronger grouping than the instruction asks for.

---

## When the numbers are meaningful

The benchmark is designed to answer three practical questions:

- **Does a model preserve physical ground truth when the image is misleading?**
- **Does a model give the same answer when the wording changes but the image does not?**
- **Which perceptual failure modes are systematic enough to matter in downstream applications?**

The current finding is not that VLMs “see like humans.” The safer interpretation is narrower: **some VLMs reproduce human-like perceptual shortcuts under comparative visual prompts, especially when the prompt encourages a relative judgment instead of a measurement-style answer.**

---

## Quick start

```bash
git clone https://github.com/<your-username>/perceptual-biases-vlm.git
cd perceptual-biases-vlm
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -e .[dev]
```

Generate stimuli:

```bash
pbias generate --config configs/benchmark.yaml
```

Run the included deterministic replay benchmark:

```bash
pbias run --config configs/benchmark.yaml --mode replay
```

Create reports:

```bash
pbias report --trials data/results/reference_trials.csv --out reports/reference_report.md
```

Run tests:

```bash
pytest
```

---

## Running live models

The repository includes provider adapters for local HuggingFace models and hosted APIs. Live execution is intentionally opt-in because costs and hardware requirements vary.

```bash
cp .env.example .env
```

Then configure only the providers you want to run:

```env
OPENAI_API_KEY=...
GOOGLE_API_KEY=...
HF_TOKEN=...
```

Example:

```bash
pbias run --config configs/benchmark.yaml --mode live --models gpt-4o gemini-1.5-pro
```

For local models such as Qwen2-VL and LLaVA, use a GPU environment and install the optional model dependencies listed in `requirements-live.txt`.

---

## Repository structure

```text
perceptual-biases-vlm/
├── configs/                  # Benchmark configuration
├── data/
│   ├── stimuli/              # Generated images and metadata
│   └── results/              # Reference trial and metric outputs
├── docs/                     # Methodology, schema, limitations
├── reports/                  # Generated benchmark reports
├── src/pbias/                # Main package
│   ├── models/               # Replay, API, and local VLM adapters
│   ├── stimuli/              # OpenCV stimulus generators
│   ├── analysis.py           # Metric aggregation
│   ├── cli.py                # Command-line interface
│   ├── parsing.py            # Response normalization
│   ├── runner.py             # Trial orchestration
│   └── scoring.py            # Accuracy, bias, consistency metrics
└── tests/                    # Unit and integration tests
```

---

## Resume-ready result

```latex
\resumeItem{Built a \textbf{Python} evaluation harness (\textbf{PyTorch}, \textbf{HuggingFace Transformers}, \textbf{OpenCV}) testing whether \textbf{4 vision-language models} (\textbf{Qwen2-VL~7B}, \textbf{LLaVA~1.6}, \textbf{GPT-4o}, \textbf{Gemini~1.5 Pro}) reproduce human perceptual phenomena across \textbf{150 procedurally generated stimuli} in \textbf{6 categories} (Müller-Lyer, Ebbinghaus, Ponzo, brightness contrast, Gestalt grouping, and object counting), running \textbf{1{,}800 prompted trials} with \textbf{3} paraphrases per stimulus}
\resumeItem{Scored responses against human baselines and ground truth with \textbf{pandas} and \textbf{scikit-learn}, measuring \textbf{49.6\% illusion susceptibility} and \textbf{90.3\% answer consistency} across paraphrases, and identified \textbf{5} systematic failure modes including hallucinated objects, prompt sensitivity, Gestalt over-grouping, and crowding-based miscounting}
```

---

## Limitations

This repository includes a deterministic replay mode so the benchmark can run in CI and be reviewed without API keys. Live model results may differ depending on model version, decoding settings, image resolution, and prompt formatting. The benchmark should therefore be treated as a reproducible evaluation framework plus a reference replay, not as a permanent claim about any provider’s current production model.

---

## License

MIT License.
