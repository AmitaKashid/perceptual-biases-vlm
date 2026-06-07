# Limitations

The repository contains a deterministic replay mode so tests and reports can run without API keys or GPU access. This is useful for reproducibility, but it is not a substitute for a fresh live run against current provider endpoints.

The benchmark uses synthetic stimuli, which gives strong control over ground truth but does not cover the full complexity of natural images. The results should therefore be interpreted as a targeted stress test, not as a full visual-intelligence benchmark.

Provider model behaviour can change over time. Live results should always report model version, prompt format, image resolution, decoding parameters, and run date.
