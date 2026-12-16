# Instruction dataset statistics

- Pairs: 64; train 51, eval 13 (random split, seed 42)
- Answer length: min 30, mean 39.5, max 52 words
- Approx. words per example (question + answer): 53
- Most common instruction opening: 'what must a' (8% of rows; limit 20%)
- Longest verbatim copied run in any answer: 9 words (limit < 10)

| Source | Pairs |
|---|---|
| IRDAIInsuranceAndFraud | 8 |
| RBI-CommercialBanks_CreditFacilities | 14 |
| RBICommercialBanks-BusinessConduct | 11 |
| RBICommercialBanks-KYC | 13 |
| SEBIFPI | 8 |
| SEBIMutualFunds2026 | 10 |

| Question type | Pairs |
|---|---|
| comparative | 6 |
| factual | 36 |
| procedural | 22 |
