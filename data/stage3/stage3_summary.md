# Stage 3 - Annotation and split preparation

## Scope locked

- Only approved images are included.
- Pending and rejected images are excluded.
- Split assignment is by scene_group_id.
- Bounding boxes are not invented by this script.

## Split status

| Split | Approved images | Scenes |
|---|---:|---:|
| train | 136 | 37 |
| val | 32 | 8 |
| test | 30 | 8 |

Images are kept together by scene_group_id. The assignment balances currency and negative-image coverage where groups permit; exact image ratios are approximate because scenes are indivisible.

## Annotation status

- bounding_box_pending: 173
- empty_label_required: 25

## Category by split

| Category | Train | Val | Test |
|---|---:|---:|---:|
| 10000FC | 13 | 3 | 0 |
| 1000FC | 23 | 0 | 3 |
| 100FC | 32 | 0 | 0 |
| 1USD | 17 | 0 | 5 |
| 200FC | 0 | 0 | 5 |
| 20USD | 0 | 9 | 0 |
| 5000FC | 10 | 0 | 0 |
| 500FC | 22 | 17 | 13 |
| 50FC | 1 | 0 | 0 |
| SANS_BILLET | 18 | 3 | 4 |
