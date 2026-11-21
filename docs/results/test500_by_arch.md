
### test500: decoder-only drafters

| drafter | reviser | k | BLEU | NE | CA-RAL(s) | drafter ms/step | reviser ms/step |
|---|---|---|---|---|---|---|---|
| Qwen2.5-1.5B wait-k LoRA | none | 2 | 14.19 | 0.00203 | 1.66 | 144 | 0 |
| Qwen2.5-1.5B wait-k LoRA | none | 4 | 15.53 | 0.00195 | 2.01 | 140 | 0 |
| Qwen2.5-1.5B wait-k LoRA | none | 6 | 16.48 | 0.00193 | 2.4 | 129 | 0 |
| Qwen2.5-1.5B wait-k LoRA | none | 8 | 17.57 | 0.00165 | 2.81 | 127 | 0 |
| Qwen2.5-1.5B wait-k LoRA | Dream-7B edit3 th0.4 | 2 | 15.66 | 0.341 | 2.04 | 138 | 85.7 |
| Qwen2.5-1.5B wait-k LoRA | Dream-7B edit3 th0.4 | 4 | 16.81 | 0.314 | 2.33 | 133 | 80.3 |
| Qwen2.5-1.5B wait-k LoRA | Dream-7B edit3 th0.4 | 6 | 17.91 | 0.246 | 2.64 | 126 | 72.3 |
| Qwen2.5-1.5B wait-k LoRA | Fast-dLLM-1.5B th0.4 | 2 | 14.92 | 0.403 | 1.96 | 141 | 73.4 |
| Qwen2.5-1.5B wait-k LoRA | Fast-dLLM-1.5B th0.4 | 4 | 15.77 | 0.397 | 2.28 | 132 | 67.3 |
| Qwen2.5-1.5B wait-k LoRA | SDAR-4B th0.4 | 4 | 16.88 | 0.469 | 2.4 | 135 | 92.5 |

### test500: encoder-decoder drafters

| drafter | reviser | k | BLEU | NE | CA-RAL(s) | drafter ms/step | reviser ms/step |
|---|---|---|---|---|---|---|---|
| NLLB-600M wait-k FT | none | 2 | 14.53 | 0.00407 | 1.58 | 59.7 | 0 |
| NLLB-600M wait-k FT | none | 4 | 16.12 | 0.00374 | 1.87 | 57 | 0 |
| NLLB-600M wait-k FT | none | 6 | 17.33 | 0.00415 | 2.32 | 56 | 0 |
| NLLB-600M wait-k FT | none | 8 | 18.19 | 0.00231 | 2.72 | 50.8 | 0 |
| NLLB-600M wait-k FT | none | 1000 | 22.20 | 0 | 10.5 | 25.6 | 0 |
| NLLB-600M wait-k FT | Dream-7B edit3 th0.4 | 2 | 17.01 | 0.482 | 1.86 | 55.9 | 93.4 |
| NLLB-600M wait-k FT | Dream-7B edit3 th0.4 | 4 | 17.92 | 0.411 | 2.2 | 54.5 | 88.3 |
| NLLB-600M wait-k FT | Dream-7B edit3 th0.4 | 6 | 19.35 | 0.318 | 2.55 | 51.3 | 78 |
| NLLB-600M wait-k FT | Fast-dLLM-1.5B th0.4 | 4 | 16.98 | 0.494 | 2.15 | 53 | 68.7 |
| NLLB-600M wait-k FT | SDAR-4B th0.4 | 4 | 18.30 | 0.593 | 2.23 | 52.8 | 94.2 |
