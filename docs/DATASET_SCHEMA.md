# Dataset schema

## Stimulus metadata

| Field | Description |
|---|---|
| `stimulus_id` | Stable unique identifier. |
| `category` | Stimulus family. |
| `image_path` | Relative path to the generated PNG. |
| `question_family` | Prompt template group. |
| `ground_truth` | Objective expected answer. |
| `human_baseline` | Expected human-biased answer, if applicable. |
| `bias_expected` | Whether the stimulus is used for illusion susceptibility. |
| `attributes` | Generator-specific metadata such as radius, count, or line length. |

## Trial output

| Field | Description |
|---|---|
| `trial_id` | Unique model-stimulus-prompt key. |
| `model_id` | Machine-readable model identifier. |
| `model_display_name` | Human-readable model name. |
| `prompt_id` | Prompt paraphrase number. |
| `raw_response` | Original model response. |
| `parsed_answer` | Normalized label used for scoring. |
| `latency_ms` | Response latency, when measured. |
| `cost_usd` | API cost estimate, when available. |
