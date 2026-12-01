# Isda yarn? leak-free freshwater subset (dataset card)

## Source and license
- Derived from M. D. Lampa, "Fish Dataset", Kaggle, 2022: https://www.kaggle.com/datasets/markdaniellampa/fish-dataset
- License: Community Data License Agreement – Sharing, Version 1.0 (CDLA-Sharing-1.0). This repository does **not** include the images. It includes the split file (file names only), so anyone can rebuild the subset from the original download. Downloaded 2026-11-05 (archive.zip, 1,696,032,409 bytes).
- The original listing describes fish species found at Marinig Fishing Port, Cabuyao, Laguna. The images themselves were collected from the web, and several carry stock-photo watermarks. They were not taken at the port.

## What we changed
1. **Species: 20 of 31 classes kept** (2026-11-24; `config/classes.json`). A class is kept only if the species lives in Philippine fresh water and FishBase records it in the Philippines.
   - Dropped as marine (FishBase lists them as marine species that also enter fresh water): Bangus, Fourfinger Threadfin, Freshwater Eel, Goby, Indo-Pacific Tarpon, Mullet, Scat Fish, Tenpounder.
   - Dropped as the wrong species: "Perch". Its images show European and yellow perch, which do not occur in the Philippines.
   - Dropped because FishBase has no Philippine record: Green Spotted Puffer, Long-Snouted Pipefish.
   - Kept: Big Head Carp, Black Spotted Barb, Catfish, Climbing Perch, Glass Perchlet, Gold Fish, Gourami, Grass Carp, Indian Carp, Jaguar Gapote, Janitor Fish, Knifefish, Mosquito Fish, Mudfish, Pangasius, Silver Barb, Silver Carp, Silver Perch, Snakehead, Tilapia. Mudfish and Snakehead stay separate classes.
2. **Duplicates.** The original train, val and test folders (8,792 / 2,751 / 1,760 images) share most of their images. Across all 31 classes, 4,214 of the 4,511 val and test images have a near-copy (perceptual hash within 4 bits) in another folder, and only 8,198 of 13,303 images are unique. In the 20 kept classes, 1,148 of the 1,209 original test images (95%) have a copy in train or val. We pooled all folders, grouped the near-duplicates, kept one image per group, and dropped 5 groups whose copies carried different labels.
3. **Split.** Each class's groups were split 70/15/15 (seed 42): **4,013 train, 861 val, 861 test (5,735 images)**. A recheck finds 0 perceptual-hash duplicates across the new splits.
4. **Rotated copies (checked, not removed).** About 400 images (7%) are rotated copies with black corners. The count is 348 to 463, depending on the black-corner threshold (`reports/r20/rotated_count.py`). The highest shares are in Silver Carp (38% of the class) and Indian Carp (34%). Rotation-aware checks found no clear copies across the splits, so the split was kept.

## Files
- `splits/split-seed42-20class.csv`: split, class and source path (relative to the unzipped Kaggle folder) for every image used. **This is the split the paper uses.**
- `splits/split-seed42-counts.csv`: images per class and split. It also lists the two classes dropped last (Green Spotted Puffer, Long-Snouted Pipefish); ignore those rows.
- `splits/split-seed42.csv`: the earlier 22-class split, kept for the record.
- Rebuild from the Kaggle download: see README.md.

## Per-species counts
See `splits/split-seed42-counts.csv` (also Table I of the paper). Smallest: Climbing Perch, 105 / 23 / 23 (151 images). Largest: Grass Carp, 840 / 180 / 180 (1,200 images).

## Known limitations
- The labels are the original author's. We found two noisy classes:
  - **Mudfish:** at least 9 of the 48 val and test images are not snakeheads (8 look like bowfin and 1 is a catfish), and 4 more are unclear (`reports/r20/mudfish-check.md`). "Mudfish" is also a common name for the North American bowfin.
  - **Grass Carp:** the file names show that about half the class comes from other carp (Rohu 212, Mrigal ("Mori" in the file names) 208, Common Carp 170 of 1,200 images). "Grass Carp" therefore means "grass carp or a similar carp".
- The **Gold Fish** class has 23 images with common-carp file names.
- Some classes were photographed in a single setting. For example, Silver Carp and Indian Carp mostly show dead fish on the same lab tray, many of them rotated copies. Models can learn the setting instead of the species.
- The images are web-collected and come from one source dataset.

## Field photos (not part of this dataset)
`field-photos/` holds the test photos the authors collected in late 2026: some taken at a wet market and a pet shop, and some recent photos from the web. They were checked against every Kaggle image we have (`reports/r20/field/field-leak.md`), and exact copies were excluded. The field photos are used only for testing, never for training, and are not published in this repository.
