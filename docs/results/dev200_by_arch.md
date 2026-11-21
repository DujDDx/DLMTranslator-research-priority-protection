
### dev200: decoder-only drafters

| drafter | reviser | k | BLEU | NE | CA-RAL(s) | drafter ms/step | reviser ms/step |
|---|---|---|---|---|---|---|---|
| Qwen2.5-0.5B wait-k LoRA | none | 2 | 11.37 | 0.00271 | 1.69 | 126 | 0 |
| Qwen2.5-0.5B wait-k LoRA | none | 4 | 12.61 | 0.00206 | 2.02 | 122 | 0 |
| Qwen2.5-0.5B wait-k LoRA | none | 6 | 13.65 | 0.00117 | 2.37 | 117 | 0 |
| Qwen2.5-0.5B wait-k LoRA | none | 8 | 15.31 | 0.00178 | 2.79 | 111 | 0 |
| Qwen2.5-0.5B wait-k LoRA | Fast-dLLM-1.5B th0.4 | 2 | 12.76 | 0.535 | 2.04 | 120 | 76.1 |
| Qwen2.5-0.5B wait-k LoRA | Fast-dLLM-1.5B th0.4 | 4 | 14.12 | 0.555 | 2.41 | 115 | 69.8 |
| Qwen2.5-1.5B wait-k LoRA | none | 2 | 14.40 | 0.00237 | 1.71 | 153 | 0 |
| Qwen2.5-1.5B wait-k LoRA | none | 4 | 15.11 | 0.00263 | 2.06 | 135 | 0 |
| Qwen2.5-1.5B wait-k LoRA | none | 6 | 16.01 | 0.000571 | 2.51 | 145 | 0 |
| Qwen2.5-1.5B wait-k LoRA | none | 8 | 17.34 | 0.000976 | 2.9 | 132 | 0 |
| Qwen2.5-1.5B wait-k LoRA | none | 1000 | 17.95 | 0 | 11.4 | 77.6 | 0 |
| Qwen2.5-1.5B wait-k LoRA | Dream-7B edit3 th0.4 | 2 | 15.47 | 0.315 | 2.07 | 139 | 126 |
| Qwen2.5-1.5B wait-k LoRA | Dream-7B edit3 th0.4 | 4 | 17.13 | 0.309 | 2.38 | 136 | 80.1 |
| Qwen2.5-1.5B wait-k LoRA | Dream-7B edit3 th0.4 | 6 | 17.03 | 0.198 | 2.75 | 133 | 103 |
| Qwen2.5-1.5B wait-k LoRA | Dream-7B edit3 th0.5 | 4 | 16.76 | 0.253 | 2.35 | 134 | 74 |
| Qwen2.5-1.5B wait-k LoRA | Fast-dLLM-1.5B th0.4 | 2 | 15.02 | 0.475 | 2.08 | 141 | 73.7 |
| Qwen2.5-1.5B wait-k LoRA | Fast-dLLM-1.5B th0.4 | 4 | 16.28 | 0.393 | 2.29 | 131 | 66.2 |
| Qwen2.5-1.5B wait-k LoRA | SDAR-4B th0.4 | 4 | 16.71 | 0.438 | 2.39 | 135 | 94.2 |

### dev200: encoder-decoder drafters

| drafter | reviser | k | BLEU | NE | CA-RAL(s) | drafter ms/step | reviser ms/step |
|---|---|---|---|---|---|---|---|
| NLLB-600M | none | 4 | 12.49 | 0.007 | 1.45 | 56.9 | 0 |
| NLLB-600M | none | 1000 | 18.22 | 0 | 10.4 | 28 | 0 |
| NLLB-600M wait-k FT | none | 2 | 14.31 | 0.00354 | 1.62 | 57.8 | 0 |
| NLLB-600M wait-k FT | none | 4 | 15.53 | 0.00579 | 1.9 | 55.8 | 0 |
| NLLB-600M wait-k FT | none | 6 | 16.30 | 0.00608 | 2.32 | 52.3 | 0 |
| NLLB-600M wait-k FT | none | 8 | 17.74 | 0.00346 | 2.77 | 50.9 | 0 |
| NLLB-600M wait-k FT | none | 1000 | 19.49 | 0 | 10.4 | 25.1 | 0 |
| NLLB-600M wait-k FT | Dream-7B edit3 th0.4 | 4 | 18.64 | 0.417 | 2.26 | 51.7 | 88 |
| opus-mt wait-k FT | none | 2 | 12.18 | 0.00449 | 1.55 | 35.2 | 0 |
| opus-mt wait-k FT | none | 4 | 12.81 | 0.00314 | 1.91 | 34.5 | 0 |
| opus-mt wait-k FT | none | 6 | 14.39 | 0.00298 | 2.34 | 33.3 | 0 |
| opus-mt wait-k FT | none | 8 | 15.25 | 0.0028 | 2.71 | 30.8 | 0 |
| opus-mt wait-k FT | none | 1000 | 18.30 | 0 | 10.1 | 14 | 0 |
| opus-mt wait-k FT | Dream-7B edit3 th0.4 | 4 | 15.50 | 0.411 | 2.28 | 32.5 | 88.7 |
| opus-mt-zh-en (77M) | none | 4 | 12.24 | 0.0113 | 1.42 | 37 | 0 |
| opus-mt-zh-en (77M) | none | 1000 | 17.73 | 0 | 10.1 | 14.6 | 0 |
