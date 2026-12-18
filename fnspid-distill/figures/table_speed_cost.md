| Model | Runs on | Accuracy | ms per headline | Hours per 1M headlines | kWh per 1M (upper bound) | Tokens per 1M headlines (in / out) | Size |
|---|---|---|---|---|---|---|---|
| Qwen3 8B | GPU, one at a time | 75.0% | 203 | 56.5 | 6.5 | 281M / 7M | 5.2 GB |
| FinBERT | GPU, batches | 68.3% | 1.36 | 0.38 | 0.044 | – | 0.4 GB |
| FinBERT | CPU, batches | 68.3% | 33.6 | 9.35 | 0.61 | – | 0.4 GB |
| Small model | CPU, batches | 70.3% | 0.038 | 0.01 | 0.001 | – | 1.2 MB |

Energy assumes the full power limit the whole time (GPU 115 W, CPU 65 W), so it is an upper bound for that part, not the whole PC. Qwen times are from all 23,300 headlines; the others from timing runs.
