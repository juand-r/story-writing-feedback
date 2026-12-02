# Permutation tests of the style measures

5000 permutations, seed 20261202.

| Q | comparison | measure | author | stories | diff (B - A) | p | p Holm |
|---|---|---|---|---|---|---|---|
| Q0 | R1 vs draft | style_mmd2_vs_human | qwen3.8-27b | 52 | 0.00011 | 0.3199 | 1.0000 |
| Q0 | R1 vs draft | style_variance_rel_human | qwen3.8-27b | 52 | -0.00372 | 0.7309 | 1.0000 |
| Q0 | R1 vs draft | style_mmd2_vs_human | gemma-4-31b | 52 | 0.00401 | 0.0002 | 0.0020 **sig** |
| Q0 | R1 vs draft | style_variance_rel_human | gemma-4-31b | 52 | 0.00606 | 0.7736 | 1.0000 |
| Q0 | R1 vs draft | style_mmd2_vs_human | opus-5.5 | 52 | 0.04057 | 0.0002 | 0.0020 **sig** |
| Q0 | R1 vs draft | style_variance_rel_human | opus-5.5 | 52 | -0.10574 | 0.2036 | 1.0000 |
| Q0 | R1 vs draft | style_mmd2_vs_human | llama-3.1-8b | 52 | 0.00408 | 0.3175 | 1.0000 |
| Q0 | R1 vs draft | style_variance_rel_human | llama-3.1-8b | 52 | -0.10507 | 0.0132 | 0.0924 |
| Q0 | R1 vs draft | style_mmd2_vs_human | all four | 208 | 0.01219 | 0.0002 | 0.0020 **sig** |
| Q0 | R1 vs draft | style_variance_rel_human | all four | 208 | -0.05212 | 0.0258 | 0.1548 |
| Q1 | R2 vs R1 | style_mmd2_vs_human | qwen3.8-27b | 52 | 0.00145 | 0.0126 | 0.8188 |
| Q1 | R2 vs R1 | style_variance_rel_human | qwen3.8-27b | 52 | -0.03716 | 0.0776 | 1.0000 |
| Q1 | R2 vs R1 | style_mmd2_vs_human | gemma-4-31b | 52 | -0.00027 | 0.8308 | 1.0000 |
| Q1 | R2 vs R1 | style_variance_rel_human | gemma-4-31b | 52 | -0.00796 | 0.8022 | 1.0000 |
| Q1 | R2 vs R1 | style_mmd2_vs_human | opus-5.5 | 52 | 0.00025 | 0.9386 | 1.0000 |
| Q1 | R2 vs R1 | style_variance_rel_human | opus-5.5 | 52 | -0.04305 | 0.4513 | 1.0000 |
| Q1 | R2 vs R1 | style_mmd2_vs_human | llama-3.1-8b | 52 | 0.00818 | 0.1924 | 1.0000 |
| Q1 | R2 vs R1 | style_variance_rel_human | llama-3.1-8b | 52 | 0.01237 | 0.7610 | 1.0000 |
| Q1 | R2 vs R1 | style_mmd2_vs_human | all four | 208 | 0.00240 | 0.1662 | 1.0000 |
| Q1 | R2 vs R1 | style_variance_rel_human | all four | 208 | -0.01895 | 0.3241 | 1.0000 |
| Q2 | R2 vs R2x | style_mmd2_vs_human | qwen3.8-27b | 52 | 0.00137 | 0.0158 | 1.0000 |
| Q2 | R2 vs R2x | style_variance_rel_human | qwen3.8-27b | 52 | -0.03101 | 0.1510 | 1.0000 |
| Q2 | R2 vs R2x | style_mmd2_vs_human | gemma-4-31b | 52 | 0.00254 | 0.0248 | 1.0000 |
| Q2 | R2 vs R2x | style_variance_rel_human | gemma-4-31b | 52 | 0.00595 | 0.8434 | 1.0000 |
| Q2 | R2 vs R2x | style_mmd2_vs_human | opus-5.5 | 52 | -0.00962 | 0.2342 | 1.0000 |
| Q2 | R2 vs R2x | style_variance_rel_human | opus-5.5 | 52 | 0.11750 | 0.1838 | 1.0000 |
| Q2 | R2 vs R2x | style_mmd2_vs_human | llama-3.1-8b | 52 | 0.00399 | 0.5005 | 1.0000 |
| Q2 | R2 vs R2x | style_variance_rel_human | llama-3.1-8b | 52 | 0.03371 | 0.4051 | 1.0000 |
| Q2 | R2 vs R2x | style_mmd2_vs_human | all four | 208 | -0.00043 | 0.8540 | 1.0000 |
| Q2 | R2 vs R2x | style_variance_rel_human | all four | 208 | 0.03154 | 0.2158 | 1.0000 |
| Q1 | R3 vs R1 | style_mmd2_vs_human | qwen3.8-27b | 52 | 0.00036 | 0.4357 | 1.0000 |
| Q1 | R3 vs R1 | style_variance_rel_human | qwen3.8-27b | 52 | -0.02652 | 0.3147 | 1.0000 |
| Q1 | R3 vs R1 | style_mmd2_vs_human | gemma-4-31b | 52 | 0.00116 | 0.4375 | 1.0000 |
| Q1 | R3 vs R1 | style_variance_rel_human | gemma-4-31b | 52 | -0.04478 | 0.2735 | 1.0000 |
| Q1 | R3 vs R1 | style_mmd2_vs_human | opus-5.5 | 52 | -0.00250 | 0.4103 | 1.0000 |
| Q1 | R3 vs R1 | style_variance_rel_human | opus-5.5 | 52 | -0.10322 | 0.0016 | 0.1088 |
| Q1 | R3 vs R1 | style_mmd2_vs_human | llama-3.1-8b | 52 | -0.00135 | 0.8968 | 1.0000 |
| Q1 | R3 vs R1 | style_variance_rel_human | llama-3.1-8b | 52 | 0.05805 | 0.2791 | 1.0000 |
| Q1 | R3 vs R1 | style_mmd2_vs_human | all four | 208 | -0.00058 | 0.8416 | 1.0000 |
| Q1 | R3 vs R1 | style_variance_rel_human | all four | 208 | -0.02912 | 0.1426 | 1.0000 |
| Q2 | R3 vs R3x | style_mmd2_vs_human | qwen3.8-27b | 52 | 0.00012 | 0.8204 | 1.0000 |
| Q2 | R3 vs R3x | style_variance_rel_human | qwen3.8-27b | 52 | -0.02125 | 0.3507 | 1.0000 |
| Q2 | R3 vs R3x | style_mmd2_vs_human | gemma-4-31b | 52 | 0.00368 | 0.0128 | 0.8574 |
| Q2 | R3 vs R3x | style_variance_rel_human | gemma-4-31b | 52 | -0.03456 | 0.3663 | 1.0000 |
| Q2 | R3 vs R3x | style_mmd2_vs_human | opus-5.5 | 52 | -0.00504 | 0.6013 | 1.0000 |
| Q2 | R3 vs R3x | style_variance_rel_human | opus-5.5 | 52 | -0.01498 | 0.8854 | 1.0000 |
| Q2 | R3 vs R3x | style_mmd2_vs_human | llama-3.1-8b | 52 | -0.00471 | 0.8498 | 1.0000 |
| Q2 | R3 vs R3x | style_variance_rel_human | llama-3.1-8b | 52 | 0.08263 | 0.0928 | 1.0000 |
| Q2 | R3 vs R3x | style_mmd2_vs_human | all four | 208 | -0.00149 | 0.6743 | 1.0000 |
| Q2 | R3 vs R3x | style_variance_rel_human | all four | 208 | 0.00296 | 0.9226 | 1.0000 |
| Q1 | R4 vs R1 | style_mmd2_vs_human | qwen3.8-27b | 52 | 0.00075 | 0.0458 | 1.0000 |
| Q1 | R4 vs R1 | style_variance_rel_human | qwen3.8-27b | 52 | -0.00749 | 0.7678 | 1.0000 |
| Q1 | R4 vs R1 | style_mmd2_vs_human | gemma-4-31b | 52 | 0.00069 | 0.5041 | 1.0000 |
| Q1 | R4 vs R1 | style_variance_rel_human | gemma-4-31b | 52 | -0.01002 | 0.7820 | 1.0000 |
| Q1 | R4 vs R1 | style_mmd2_vs_human | opus-5.5 | 52 | -0.00592 | 0.3527 | 1.0000 |
| Q1 | R4 vs R1 | style_variance_rel_human | opus-5.5 | 52 | -0.03731 | 0.4681 | 1.0000 |
| Q1 | R4 vs R1 | style_mmd2_vs_human | llama-3.1-8b | 52 | 0.01069 | 0.0264 | 1.0000 |
| Q1 | R4 vs R1 | style_variance_rel_human | llama-3.1-8b | 52 | -0.00362 | 0.9252 | 1.0000 |
| Q1 | R4 vs R1 | style_mmd2_vs_human | all four | 208 | 0.00155 | 0.4419 | 1.0000 |
| Q1 | R4 vs R1 | style_variance_rel_human | all four | 208 | -0.01461 | 0.4457 | 1.0000 |
| Q2 | R4 vs R4x | style_mmd2_vs_human | qwen3.8-27b | 51 | 0.00066 | 0.1550 | 1.0000 |
| Q2 | R4 vs R4x | style_variance_rel_human | qwen3.8-27b | 51 | -0.01910 | 0.4563 | 1.0000 |
| Q2 | R4 vs R4x | style_mmd2_vs_human | gemma-4-31b | 52 | 0.00366 | 0.0006 | 0.0420 **sig** |
| Q2 | R4 vs R4x | style_variance_rel_human | gemma-4-31b | 52 | 0.01007 | 0.7311 | 1.0000 |
| Q2 | R4 vs R4x | style_mmd2_vs_human | opus-5.5 | 52 | -0.00727 | 0.4417 | 1.0000 |
| Q2 | R4 vs R4x | style_variance_rel_human | opus-5.5 | 52 | 0.08816 | 0.3019 | 1.0000 |
| Q2 | R4 vs R4x | style_mmd2_vs_human | llama-3.1-8b | 52 | 0.00749 | 0.1668 | 1.0000 |
| Q2 | R4 vs R4x | style_variance_rel_human | llama-3.1-8b | 52 | 0.00181 | 0.9648 | 1.0000 |
| Q2 | R4 vs R4x | style_mmd2_vs_human | all four | 207 | 0.00113 | 0.6825 | 1.0000 |
| Q2 | R4 vs R4x | style_variance_rel_human | all four | 207 | 0.02024 | 0.4173 | 1.0000 |
| Q1 | R5 vs R1 | style_mmd2_vs_human | qwen3.8-27b | 52 | 0.00192 | 0.0010 | 0.0690 |
| Q1 | R5 vs R1 | style_variance_rel_human | qwen3.8-27b | 52 | 0.00914 | 0.7520 | 1.0000 |
| Q1 | R5 vs R1 | style_mmd2_vs_human | gemma-4-31b | 52 | 0.00013 | 0.9046 | 1.0000 |
| Q1 | R5 vs R1 | style_variance_rel_human | gemma-4-31b | 52 | 0.00792 | 0.8310 | 1.0000 |
| Q1 | R5 vs R1 | style_mmd2_vs_human | opus-5.5 | 52 | -0.00627 | 0.4325 | 1.0000 |
| Q1 | R5 vs R1 | style_variance_rel_human | opus-5.5 | 52 | 0.04304 | 0.6001 | 1.0000 |
| Q1 | R5 vs R1 | style_mmd2_vs_human | llama-3.1-8b | 52 | -0.00448 | 0.7023 | 1.0000 |
| Q1 | R5 vs R1 | style_variance_rel_human | llama-3.1-8b | 52 | 0.00834 | 0.8778 | 1.0000 |
| Q1 | R5 vs R1 | style_mmd2_vs_human | all four | 208 | -0.00217 | 0.4851 | 1.0000 |
| Q1 | R5 vs R1 | style_variance_rel_human | all four | 208 | 0.01711 | 0.5183 | 1.0000 |
| Q2 | R5 vs R5x | style_mmd2_vs_human | qwen3.8-27b | 52 | 0.00088 | 0.3421 | 1.0000 |
| Q2 | R5 vs R5x | style_variance_rel_human | qwen3.8-27b | 52 | -0.03059 | 0.6547 | 1.0000 |
| Q2 | R5 vs R5x | style_mmd2_vs_human | gemma-4-31b | 51 | 0.00203 | 0.1242 | 1.0000 |
| Q2 | R5 vs R5x | style_variance_rel_human | gemma-4-31b | 51 | 0.01452 | 0.5653 | 1.0000 |
| Q2 | R5 vs R5x | style_mmd2_vs_human | opus-5.5 | 52 | -0.00390 | 0.6181 | 1.0000 |
| Q2 | R5 vs R5x | style_variance_rel_human | opus-5.5 | 52 | 0.07070 | 0.4121 | 1.0000 |
| Q2 | R5 vs R5x | style_mmd2_vs_human | llama-3.1-8b | 52 | -0.01745 | 0.0214 | 1.0000 |
| Q2 | R5 vs R5x | style_variance_rel_human | llama-3.1-8b | 52 | 0.03637 | 0.4833 | 1.0000 |
| Q2 | R5 vs R5x | style_mmd2_vs_human | all four | 207 | -0.00461 | 0.1242 | 1.0000 |
| Q2 | R5 vs R5x | style_variance_rel_human | all four | 207 | 0.02275 | 0.4199 | 1.0000 |
| Q1 | R2+note vs R1 | style_mmd2_vs_human | qwen3.8-27b | 52 | 0.00127 | 0.0096 | 0.6335 |
| Q1 | R2+note vs R1 | style_variance_rel_human | qwen3.8-27b | 52 | -0.01175 | 0.5673 | 1.0000 |
| Q1 | R2+note vs R1 | style_mmd2_vs_human | gemma-4-31b | 52 | 0.00132 | 0.3183 | 1.0000 |
| Q1 | R2+note vs R1 | style_variance_rel_human | gemma-4-31b | 52 | -0.06043 | 0.1114 | 1.0000 |
| Q1 | R2+note vs R1 | style_mmd2_vs_human | opus-5.5 | 52 | -0.02001 | 0.0420 | 1.0000 |
| Q1 | R2+note vs R1 | style_variance_rel_human | opus-5.5 | 52 | 0.13002 | 0.1014 | 1.0000 |
| Q1 | R2+note vs R1 | style_mmd2_vs_human | llama-3.1-8b | 52 | 0.00725 | 0.0356 | 1.0000 |
| Q1 | R2+note vs R1 | style_variance_rel_human | llama-3.1-8b | 52 | 0.00765 | 0.8260 | 1.0000 |
| Q1 | R2+note vs R1 | style_mmd2_vs_human | all four | 208 | -0.00254 | 0.4011 | 1.0000 |
| Q1 | R2+note vs R1 | style_variance_rel_human | all four | 208 | 0.01637 | 0.5143 | 1.0000 |
| Q2 | R2+note vs R2x+note | style_mmd2_vs_human | qwen3.8-27b | 50 | 0.00122 | 0.0156 | 1.0000 |
| Q2 | R2+note vs R2x+note | style_variance_rel_human | qwen3.8-27b | 50 | -0.03419 | 0.1598 | 1.0000 |
| Q2 | R2+note vs R2x+note | style_mmd2_vs_human | gemma-4-31b | 52 | 0.00391 | 0.0036 | 0.2484 |
| Q2 | R2+note vs R2x+note | style_variance_rel_human | gemma-4-31b | 52 | -0.04941 | 0.1478 | 1.0000 |
| Q2 | R2+note vs R2x+note | style_mmd2_vs_human | opus-5.5 | 52 | -0.02574 | 0.0440 | 1.0000 |
| Q2 | R2+note vs R2x+note | style_variance_rel_human | opus-5.5 | 52 | 0.22036 | 0.0382 | 1.0000 |
| Q2 | R2+note vs R2x+note | style_mmd2_vs_human | llama-3.1-8b | 51 | 0.00053 | 0.8860 | 1.0000 |
| Q2 | R2+note vs R2x+note | style_variance_rel_human | llama-3.1-8b | 51 | 0.04349 | 0.2062 | 1.0000 |
| Q2 | R2+note vs R2x+note | style_mmd2_vs_human | all four | 205 | -0.00502 | 0.1524 | 1.0000 |
| Q2 | R2+note vs R2x+note | style_variance_rel_human | all four | 205 | 0.04506 | 0.1486 | 1.0000 |
| Q4 | R2+note vs R2 | style_mmd2_vs_human | qwen3.8-27b | 52 | -0.00017 | 0.8358 | 1.0000 |
| Q4 | R2+note vs R2 | style_variance_rel_human | qwen3.8-27b | 52 | 0.02541 | 0.2883 | 1.0000 |
| Q4 | R2+note vs R2 | style_mmd2_vs_human | gemma-4-31b | 52 | 0.00158 | 0.1962 | 1.0000 |
| Q4 | R2+note vs R2 | style_variance_rel_human | gemma-4-31b | 52 | -0.05247 | 0.0994 | 1.0000 |
| Q4 | R2+note vs R2 | style_mmd2_vs_human | opus-5.5 | 52 | -0.02038 | 0.0446 | 1.0000 |
| Q4 | R2+note vs R2 | style_variance_rel_human | opus-5.5 | 52 | 0.17307 | 0.0468 | 1.0000 |
| Q4 | R2+note vs R2 | style_mmd2_vs_human | llama-3.1-8b | 52 | -0.00095 | 0.8722 | 1.0000 |
| Q4 | R2+note vs R2 | style_variance_rel_human | llama-3.1-8b | 52 | -0.00472 | 0.8914 | 1.0000 |
| Q4 | R2+note vs R2 | style_mmd2_vs_human | all four | 208 | -0.00498 | 0.1048 | 1.0000 |
| Q4 | R2+note vs R2 | style_variance_rel_human | all four | 208 | 0.03532 | 0.1864 | 1.0000 |
| Q4 | R2x+note vs R2x | style_mmd2_vs_human | qwen3.8-27b | 50 | 0.00024 | 0.6179 | 1.0000 |
| Q4 | R2x+note vs R2x | style_variance_rel_human | qwen3.8-27b | 50 | 0.03806 | 0.0024 | 0.1416 |
| Q4 | R2x+note vs R2x | style_mmd2_vs_human | gemma-4-31b | 52 | 0.00021 | 0.6687 | 1.0000 |
| Q4 | R2x+note vs R2x | style_variance_rel_human | gemma-4-31b | 52 | 0.00289 | 0.7944 | 1.0000 |
| Q4 | R2x+note vs R2x | style_mmd2_vs_human | opus-5.5 | 52 | -0.00435 | 0.7514 | 1.0000 |
| Q4 | R2x+note vs R2x | style_variance_rel_human | opus-5.5 | 52 | 0.07022 | 0.6185 | 1.0000 |
| Q4 | R2x+note vs R2x | style_mmd2_vs_human | llama-3.1-8b | 51 | 0.00227 | 0.4785 | 1.0000 |
| Q4 | R2x+note vs R2x | style_variance_rel_human | llama-3.1-8b | 51 | -0.01397 | 0.7177 | 1.0000 |
| Q4 | R2x+note vs R2x | style_mmd2_vs_human | all four | 205 | -0.00041 | 0.9012 | 1.0000 |
| Q4 | R2x+note vs R2x | style_variance_rel_human | all four | 205 | 0.02430 | 0.4943 | 1.0000 |
| Q1 | R3+note vs R1 | style_mmd2_vs_human | qwen3.8-27b | 52 | 0.00170 | 0.0030 | 0.2010 |
| Q1 | R3+note vs R1 | style_variance_rel_human | qwen3.8-27b | 52 | -0.03750 | 0.0508 | 1.0000 |
| Q1 | R3+note vs R1 | style_mmd2_vs_human | gemma-4-31b | 52 | -0.00099 | 0.4733 | 1.0000 |
| Q1 | R3+note vs R1 | style_variance_rel_human | gemma-4-31b | 52 | -0.00224 | 0.9538 | 1.0000 |
| Q1 | R3+note vs R1 | style_mmd2_vs_human | opus-5.5 | 52 | -0.01581 | 0.0426 | 1.0000 |
| Q1 | R3+note vs R1 | style_variance_rel_human | opus-5.5 | 52 | 0.13062 | 0.0984 | 1.0000 |
| Q1 | R3+note vs R1 | style_mmd2_vs_human | llama-3.1-8b | 52 | -0.00002 | 0.9970 | 1.0000 |
| Q1 | R3+note vs R1 | style_variance_rel_human | llama-3.1-8b | 52 | 0.00663 | 0.8718 | 1.0000 |
| Q1 | R3+note vs R1 | style_mmd2_vs_human | all four | 208 | -0.00378 | 0.1058 | 1.0000 |
| Q1 | R3+note vs R1 | style_variance_rel_human | all four | 208 | 0.02438 | 0.3367 | 1.0000 |
| Q2 | R3+note vs R3x+note | style_mmd2_vs_human | qwen3.8-27b | 52 | 0.00125 | 0.1352 | 1.0000 |
| Q2 | R3+note vs R3x+note | style_variance_rel_human | qwen3.8-27b | 52 | -0.03508 | 0.0538 | 1.0000 |
| Q2 | R3+note vs R3x+note | style_mmd2_vs_human | gemma-4-31b | 52 | 0.00152 | 0.3073 | 1.0000 |
| Q2 | R3+note vs R3x+note | style_variance_rel_human | gemma-4-31b | 52 | 0.00334 | 0.9240 | 1.0000 |
| Q2 | R3+note vs R3x+note | style_mmd2_vs_human | opus-5.5 | 52 | -0.02428 | 0.0142 | 0.9370 |
| Q2 | R3+note vs R3x+note | style_variance_rel_human | opus-5.5 | 52 | 0.23830 | 0.0168 | 1.0000 |
| Q2 | R3+note vs R3x+note | style_mmd2_vs_human | llama-3.1-8b | 52 | -0.01028 | 0.0644 | 1.0000 |
| Q2 | R3+note vs R3x+note | style_variance_rel_human | llama-3.1-8b | 52 | 0.05029 | 0.1818 | 1.0000 |
| Q2 | R3+note vs R3x+note | style_mmd2_vs_human | all four | 208 | -0.00795 | 0.0036 | 0.2484 |
| Q2 | R3+note vs R3x+note | style_variance_rel_human | all four | 208 | 0.06421 | 0.0286 | 1.0000 |
| Q4 | R3+note vs R3 | style_mmd2_vs_human | qwen3.8-27b | 52 | 0.00133 | 0.0242 | 1.0000 |
| Q4 | R3+note vs R3 | style_variance_rel_human | qwen3.8-27b | 52 | -0.01097 | 0.6639 | 1.0000 |
| Q4 | R3+note vs R3 | style_mmd2_vs_human | gemma-4-31b | 52 | -0.00216 | 0.1506 | 1.0000 |
| Q4 | R3+note vs R3 | style_variance_rel_human | gemma-4-31b | 52 | 0.04254 | 0.2250 | 1.0000 |
| Q4 | R3+note vs R3 | style_mmd2_vs_human | opus-5.5 | 52 | -0.01352 | 0.0770 | 1.0000 |
| Q4 | R3+note vs R3 | style_variance_rel_human | opus-5.5 | 52 | 0.23384 | 0.0016 | 0.0960 |
| Q4 | R3+note vs R3 | style_mmd2_vs_human | llama-3.1-8b | 52 | 0.00179 | 0.8916 | 1.0000 |
| Q4 | R3+note vs R3 | style_variance_rel_human | llama-3.1-8b | 52 | -0.05141 | 0.3421 | 1.0000 |
| Q4 | R3+note vs R3 | style_mmd2_vs_human | all four | 208 | -0.00314 | 0.3127 | 1.0000 |
| Q4 | R3+note vs R3 | style_variance_rel_human | all four | 208 | 0.05350 | 0.0444 | 1.0000 |
| Q4 | R3x+note vs R3x | style_mmd2_vs_human | qwen3.8-27b | 52 | 0.00020 | 0.8894 | 1.0000 |
| Q4 | R3x+note vs R3x | style_variance_rel_human | qwen3.8-27b | 52 | 0.00287 | 0.8184 | 1.0000 |
| Q4 | R3x+note vs R3x | style_mmd2_vs_human | gemma-4-31b | 52 | -0.00001 | 0.9784 | 1.0000 |
| Q4 | R3x+note vs R3x | style_variance_rel_human | gemma-4-31b | 52 | 0.00464 | 0.7465 | 1.0000 |
| Q4 | R3x+note vs R3x | style_mmd2_vs_human | opus-5.5 | 52 | 0.00621 | 0.6369 | 1.0000 |
| Q4 | R3x+note vs R3x | style_variance_rel_human | opus-5.5 | 52 | -0.01944 | 0.8718 | 1.0000 |
| Q4 | R3x+note vs R3x | style_mmd2_vs_human | llama-3.1-8b | 52 | 0.00714 | 0.0514 | 1.0000 |
| Q4 | R3x+note vs R3x | style_variance_rel_human | llama-3.1-8b | 52 | -0.01907 | 0.5737 | 1.0000 |
| Q4 | R3x+note vs R3x | style_mmd2_vs_human | all four | 208 | 0.00338 | 0.3073 | 1.0000 |
| Q4 | R3x+note vs R3x | style_variance_rel_human | all four | 208 | -0.00775 | 0.8206 | 1.0000 |
| Q1 | R4+note vs R1 | style_mmd2_vs_human | qwen3.8-27b | 52 | 0.00199 | 0.0004 | 0.0280 **sig** |
| Q1 | R4+note vs R1 | style_variance_rel_human | qwen3.8-27b | 52 | -0.00826 | 0.6471 | 1.0000 |
| Q1 | R4+note vs R1 | style_mmd2_vs_human | gemma-4-31b | 52 | -0.00135 | 0.2392 | 1.0000 |
| Q1 | R4+note vs R1 | style_variance_rel_human | gemma-4-31b | 52 | -0.02974 | 0.4247 | 1.0000 |
| Q1 | R4+note vs R1 | style_mmd2_vs_human | opus-5.5 | 52 | -0.00520 | 0.4515 | 1.0000 |
| Q1 | R4+note vs R1 | style_variance_rel_human | opus-5.5 | 52 | -0.03022 | 0.5465 | 1.0000 |
| Q1 | R4+note vs R1 | style_mmd2_vs_human | llama-3.1-8b | 52 | 0.00807 | 0.0760 | 1.0000 |
| Q1 | R4+note vs R1 | style_variance_rel_human | llama-3.1-8b | 52 | 0.00008 | 0.9992 | 1.0000 |
| Q1 | R4+note vs R1 | style_mmd2_vs_human | all four | 208 | 0.00088 | 0.6393 | 1.0000 |
| Q1 | R4+note vs R1 | style_variance_rel_human | all four | 208 | -0.01704 | 0.3807 | 1.0000 |
| Q2 | R4+note vs R4x+note | style_mmd2_vs_human | qwen3.8-27b | 52 | 0.00109 | 0.2975 | 1.0000 |
| Q2 | R4+note vs R4x+note | style_variance_rel_human | qwen3.8-27b | 52 | -0.04865 | 0.2621 | 1.0000 |
| Q2 | R4+note vs R4x+note | style_mmd2_vs_human | gemma-4-31b | 52 | 0.00102 | 0.3565 | 1.0000 |
| Q2 | R4+note vs R4x+note | style_variance_rel_human | gemma-4-31b | 52 | -0.00205 | 0.9444 | 1.0000 |
| Q2 | R4+note vs R4x+note | style_mmd2_vs_human | opus-5.5 | 52 | -0.01470 | 0.2064 | 1.0000 |
| Q2 | R4+note vs R4x+note | style_variance_rel_human | opus-5.5 | 52 | 0.05439 | 0.5709 | 1.0000 |
| Q2 | R4+note vs R4x+note | style_mmd2_vs_human | llama-3.1-8b | 51 | 0.00896 | 0.1064 | 1.0000 |
| Q2 | R4+note vs R4x+note | style_variance_rel_human | llama-3.1-8b | 51 | -0.01891 | 0.6913 | 1.0000 |
| Q2 | R4+note vs R4x+note | style_mmd2_vs_human | all four | 207 | -0.00091 | 0.7766 | 1.0000 |
| Q2 | R4+note vs R4x+note | style_variance_rel_human | all four | 207 | -0.00380 | 0.8964 | 1.0000 |
| Q4 | R4+note vs R4 | style_mmd2_vs_human | qwen3.8-27b | 52 | 0.00123 | 0.0160 | 0.9278 |
| Q4 | R4+note vs R4 | style_variance_rel_human | qwen3.8-27b | 52 | -0.00077 | 0.9752 | 1.0000 |
| Q4 | R4+note vs R4 | style_mmd2_vs_human | gemma-4-31b | 52 | -0.00203 | 0.1160 | 1.0000 |
| Q4 | R4+note vs R4 | style_variance_rel_human | gemma-4-31b | 52 | -0.01973 | 0.6133 | 1.0000 |
| Q4 | R4+note vs R4 | style_mmd2_vs_human | opus-5.5 | 52 | 0.00080 | 0.7776 | 1.0000 |
| Q4 | R4+note vs R4 | style_variance_rel_human | opus-5.5 | 52 | 0.00709 | 0.8726 | 1.0000 |
| Q4 | R4+note vs R4 | style_mmd2_vs_human | llama-3.1-8b | 52 | -0.00272 | 0.5425 | 1.0000 |
| Q4 | R4+note vs R4 | style_variance_rel_human | llama-3.1-8b | 52 | 0.00370 | 0.9324 | 1.0000 |
| Q4 | R4+note vs R4 | style_mmd2_vs_human | all four | 208 | -0.00068 | 0.6123 | 1.0000 |
| Q4 | R4+note vs R4 | style_variance_rel_human | all four | 208 | -0.00243 | 0.8954 | 1.0000 |
| Q4 | R4x+note vs R4x | style_mmd2_vs_human | qwen3.8-27b | 51 | 0.00069 | 0.5381 | 1.0000 |
| Q4 | R4x+note vs R4x | style_variance_rel_human | qwen3.8-27b | 51 | 0.02981 | 0.4531 | 1.0000 |
| Q4 | R4x+note vs R4x | style_mmd2_vs_human | gemma-4-31b | 52 | 0.00060 | 0.2923 | 1.0000 |
| Q4 | R4x+note vs R4x | style_variance_rel_human | gemma-4-31b | 52 | -0.00760 | 0.5505 | 1.0000 |
| Q4 | R4x+note vs R4x | style_mmd2_vs_human | opus-5.5 | 52 | 0.00807 | 0.4545 | 1.0000 |
| Q4 | R4x+note vs R4x | style_variance_rel_human | opus-5.5 | 52 | 0.04086 | 0.6979 | 1.0000 |
| Q4 | R4x+note vs R4x | style_mmd2_vs_human | llama-3.1-8b | 51 | -0.00363 | 0.6335 | 1.0000 |
| Q4 | R4x+note vs R4x | style_variance_rel_human | llama-3.1-8b | 51 | 0.03047 | 0.5099 | 1.0000 |
| Q4 | R4x+note vs R4x | style_mmd2_vs_human | all four | 206 | 0.00143 | 0.6505 | 1.0000 |
| Q4 | R4x+note vs R4x | style_variance_rel_human | all four | 206 | 0.02339 | 0.4195 | 1.0000 |
