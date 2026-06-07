# Reference results

These results come from the repository's deterministic replay run. Replay mode is included so reviewers can execute the full pipeline without API keys or GPU access.

## Aggregate metrics

| Metric | Value |
|---|---:|
| Trials | 1,800 |
| Stimuli | 150 |
| Models | 4 |
| Prompt paraphrases | 3 |
| Illusion susceptibility | 49.6% |
| Ground-truth accuracy | 53.4% |
| Paraphrase consistency | 90.3% |
| Systematic failure modes | 5 |

## Model-level metrics

| Model | Illusion susceptibility | Ground-truth accuracy | Paraphrase consistency |
|---|---:|---:|---:|
| Gemini 1.5 Pro | 29.9% | 69.8% | 92.2% |
| GPT-4o | 37.1% | 66.2% | 96.4% |
| LLaVA 1.6 | 70.1% | 32.2% | 84.2% |
| Qwen2-VL 7B | 61.3% | 45.3% | 88.4% |

## Interpretation

The reference run shows a useful pattern: stronger hosted models are less susceptible to the illusion baseline, while open local model families show higher rates of human-like perceptual adoption. The high consistency score means the models often repeat the same answer across paraphrases, even when that answer is biased.

The central conclusion is not that VLMs literally share human perception. The safer conclusion is that comparative visual prompts can make VLMs reproduce the same *answer pattern* that humans show on classic perceptual tasks.
