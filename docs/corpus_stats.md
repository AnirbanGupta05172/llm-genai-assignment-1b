# Corpus statistics

Thresholds: page >= 40 words, document >= 3000 words, near-duplicate Jaccard >= 0.8 on 8-word shingles.

| Stage | PDFs | .txt files | Pages | Words |
|---|---|---|---|---|
| 0. Extracted (raw) | 6 | 6 | 561 | 175,881 |
| 1. After normalise (headers, TOC, footnotes, annex forms) | 6 | 6 | 514 | 164,706 |
| 2. After length filter | 6 | 6 | 507 | 164,491 |
| 3. After deduplication | 6 | 6 | 506 | 164,392 |
| 4. After language filter (English only) | 6 | 6 | 494 | 160,924 |
| 5. After tidy (stray Devanagari lines) | 6 | 6 | 494 | 160,907 |

## Final files

| File | Pages | Words |
|---|---|---|
| IRDAIInsuranceAndFraud.txt | 9 | 2,111 |
| RBI-CommercialBanks_CreditFacilities.txt | 138 | 42,670 |
| RBICommercialBanks-BusinessConduct.txt | 125 | 40,278 |
| RBICommercialBanks-KYC.txt | 98 | 31,609 |
| SEBIFPI.txt | 37 | 13,194 |
| SEBIMutualFunds2026.txt | 87 | 31,045 |
