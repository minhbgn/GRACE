# Video benchmark accuracy (%)

Observed accuracy on the same 1,305 sampled questions per W8 method. VideoMME covers short and medium clips.

| Model / method | TempCompass MC (n=600) | VideoMME (n=100) | Video-MMMU Perception (n=270) | Video-MMMU Comprehension (n=285) | Video-MMMU Adaptation (n=50) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original BF16 SFT | — | — | — | — | — |
| QAT W8 alone | 60.50 | 61.00 | 49.26 | 27.37† | 34.00† |
| W8 + static FastV | 59.00 | 62.00 | 50.37 | 28.07† | 34.00† |
| W8 + dynamic FastV | 59.00 | 62.00 | 50.37† | 28.07† | 34.00† |
| W8 + DART | 59.00 | 56.00 | 43.70 | 27.02† | 26.00† |
| W8 + fixed SparseVLM | 59.33 | 61.00 | 51.85† | 28.77† | 32.00† |
| W8 + adaptive SparseVLM | 58.33 | 59.00 | 52.96 | 28.77† | 36.00 |

— No matched evaluation of the released BF16 SFT checkpoint was available. The effect of quantization alone remains unknown.

† At least one answer reached the 256-token limit. Comparisons involving a marked score are inconclusive.

Adaptive SparseVLM gained 10 correct answers on perception (+3.70 percentage points) and lost 13 on TempCompass (−2.17 points) versus W8 alone. Both FastV variants gained one correct answer on VideoMME.

[Experiment results and scoring notes](a1_results_20261217.md#sampled-video) · [Detailed data](a1_results_20261217.csv)
