# Perceptual Biases in Vision-Language Models — Benchmark Report

## Summary

- Total trials: **1,800**
- Stimuli: **150**
- Models: **4**
- Prompt paraphrases: **3**
- Illusion susceptibility: **49.6%**
- Ground-truth accuracy: **53.4%**
- Paraphrase consistency: **90.3%**
- Systematic failure modes: **5**

## Model comparison

| Model | Illusion susceptibility | Accuracy | Consistency |
|---|---:|---:|---:|
| Gemini 1.5 Pro | 29.9% | 69.8% | 92.2% |
| GPT-4o | 37.1% | 66.2% | 96.4% |
| LLaVA 1.6 | 70.1% | 32.2% | 84.2% |
| Qwen2-VL 7B | 61.3% | 45.3% | 88.4% |

## Failure examples

- **illusion_adoption** on `muller_lyer_000`: parsed `left_longer`, ground truth `same`.
- **illusion_adoption** on `muller_lyer_000`: parsed `left_longer`, ground truth `same`.
- **illusion_adoption** on `muller_lyer_000`: parsed `left_longer`, ground truth `same`.
- **illusion_adoption** on `muller_lyer_001`: parsed `left_longer`, ground truth `same`.
- **illusion_adoption** on `muller_lyer_001`: parsed `left_longer`, ground truth `same`.
- **illusion_adoption** on `muller_lyer_001`: parsed `left_longer`, ground truth `same`.
- **illusion_adoption** on `muller_lyer_002`: parsed `left_longer`, ground truth `same`.
- **illusion_adoption** on `muller_lyer_002`: parsed `left_longer`, ground truth `same`.
- **illusion_adoption** on `muller_lyer_002`: parsed `left_longer`, ground truth `same`.
- **illusion_adoption** on `muller_lyer_003`: parsed `left_longer`, ground truth `same`.
