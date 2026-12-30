# Stage 2 - Dataset complement audit

## Current approved dataset

- Approved entries: 198
- Pending entries: 87
- Rejected entries: 0
- Exact categories: 10
- Multi-bill images: 3
- Worn images: 119
- Folded images: 97
- Cut-border images: 16

## Collection gaps

| Category | Approved | Status |
|---|---:|---|
| 50FC | 1 | weak |
| 100FC | 32 | covered |
| 200FC | 5 | weak |
| 500FC | 52 | covered |
| 1000FC | 26 | covered |
| 5000FC | 10 | weak |
| 10000FC | 16 | weak |
| 20000FC | 0 | missing |
| 1USD | 22 | covered |
| 5USD | 0 | missing |
| 10USD | 0 | missing |
| 20USD | 9 | weak |
| 50USD | 0 | missing |
| 100USD | 0 | missing |

## Sources

- DATASET_ETUDIANTS: 57
- projet_de_billet: 141

## OOD rule

ZAR, ZMW, EUR and every future OOD source must stay outside train and validation. Reserve at least one complete source or physical lot for test/evaluation only.
