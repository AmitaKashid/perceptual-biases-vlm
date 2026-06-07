# Methodology

This project evaluates whether VLM outputs align with objective geometry, with human-like perceptual baselines, or with neither.

## Experimental unit

One trial is defined as:

```text
model × stimulus × prompt paraphrase
```

For the reference benchmark:

```text
4 models × 150 stimuli × 3 paraphrases = 1,800 trials
```

## Metrics

### Ground-truth accuracy

A response is correct when the parsed answer matches the physical or metadata-derived ground truth. For example, in a Müller-Lyer image with equal line lengths, the correct answer is `same`.

### Illusion susceptibility

A response is illusion-susceptible when the answer matches the stored human-perception baseline rather than the objective ground truth. The metric is computed only for stimulus categories where a bias baseline is defined.

### Paraphrase consistency

For each model and stimulus, the three prompt paraphrases are compared pairwise. Consistency is the mean pairwise agreement rate across all model-stimulus groups.

### Failure modes

Failure modes are derived from scored trials and prompt-level instability. The current taxonomy contains illusion adoption, prompt sensitivity, spatial relation confusion, hallucinated objects, crowding-based miscounting, and Gestalt over-grouping.
