| condition | input | lr | epochs | train pairs | loss ep.1 | loss last | valid AUC last | best-epoch AUC | valid pair-correct | wall s |
|---|---|---|---|---|---|---|---|---|---|---|
| pilot_codebert_chunks_lr1e-05 | chunks | 1e-05 | 10 | all | 0.698 | 0.688 | 0.5269 | 0.5309 | 0.085 | 2515 |
| pilot_codebert_chunks_lr2e-05 | chunks | 2e-05 | 10 | all | 0.698 | 0.693 | 0.5278 | 0.5304 | 0.067 | 2514 |
| pilot_codebert_chunks_lr5e-05 | chunks | 5e-05 | 10 | all | 0.699 | 0.694 | 0.4896 | 0.5221 | 0.000 | 2513 |
| pilot_codebert_head_lr1e-05 | head | 1e-05 | 10 | all | 0.698 | 0.690 | 0.5457 | 0.5457 | 0.077 | 998 |
| pilot_codebert_head_lr2e-05 | head | 2e-05 | 10 | all | 0.698 | 0.680 | 0.5546 | 0.5546 | 0.096 | 1002 |
| pilot_codebert_head_lr5e-05 | head | 5e-05 | 10 | all | 0.701 | 0.694 | 0.5088 | 0.5267 | 0.000 | 996 |
| pilot_codebert_overfit | head | 5e-05 | 30 | 100 | 0.703 | 0.703 | 0.5103 | 0.5232 | 0.021 | 258 |
| pilot_unixcoder_chunks_lr1e-05 | chunks | 1e-05 | 10 | all | 0.704 | 0.678 | 0.5528 | 0.5539 | 0.121 | 2315 |
| pilot_unixcoder_chunks_lr2e-05 | chunks | 2e-05 | 10 | all | 0.706 | 0.645 | 0.5461 | 0.5512 | 0.148 | 2310 |
| pilot_unixcoder_chunks_lr5e-05 | chunks | 5e-05 | 10 | all | 0.709 | 0.609 | 0.5492 | 0.5492 | 0.142 | 2308 |
| pilot_unixcoder_head_lr1e-05 | head | 1e-05 | 10 | all | 0.706 | 0.678 | 0.5675 | 0.5675 | 0.123 | 992 |
| pilot_unixcoder_head_lr2e-05 | head | 2e-05 | 10 | all | 0.706 | 0.653 | 0.5810 | 0.5810 | 0.133 | 995 |
| pilot_unixcoder_head_lr5e-05 | head | 5e-05 | 10 | all | 0.708 | 0.643 | 0.5791 | 0.5803 | 0.127 | 1001 |
| pilot_unixcoder_overfit | head | 5e-05 | 30 | 100 | 0.719 | 0.208 | 0.5275 | 0.5315 | 0.117 | 234 |
