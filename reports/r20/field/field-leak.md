# Field photos vs the Kaggle dataset: leak check (2026-12-01; rerun after 20 Glass Perchlet and Silver Carp photos were added)

Question: are any field photos (own phone photos plus recent web photos) copies of images in the Kaggle dataset? A copy would inflate the field test.

Reference set: 14,959 images, all of `data/original20/` (every image of the 20 kept classes, in the original train, val and test folders) plus `data/filtered/`.

## Check 1: perceptual hash (`reports/r20/field_leak_check.py`)
The same 64-bit pHash as the split check, computed on each field photo as stored and after EXIF rotation, keeping the smaller distance.
- 0 bits (identical): **1 photo**, `Aquarium Fish/Mosquito Fish/7MosquitoFish_2026.jpg`. Same image as a Kaggle train image. **Excluded** (`field-photos-exclude.txt`).
- 1 to 9 bits: none.
- 10 to 12 bits: 9 photos. Checked by eye in `field-leak-sheet.jpg`: all are different photos (different fish, setting and pose).
- Every other photo: 14 bits or more.

## Check 2: CNN features (`reports/r20/field_embed_check.py`)
Cosine similarity of the app model's penultimate-layer features, which catches crops and resizes that a hash can miss.
- Highest similarity: 0.869, the same excluded mosquito fish photo. The next 11 pairs (0.70 to 0.80; 5 jaguar gapote, 2 mosquito fish, and 1 each of mudfish, knifefish, janitor fish and black spotted barb) were checked by eye in `field-embed-sheet.jpg`: all are different photos of the same species. The median across all photos is 0.54.

## Result
196 of 197 field photos are not copies of the dataset images we hold. One exact copy was excluded. Limit: the raw 11 dropped classes were not in the reference set; they are not field-test classes, so this does not matter for the score.

Status: `Test · verified` (script output plus a visual check by Captain, not an expert).
