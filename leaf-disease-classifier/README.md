# Tomato Leaf-Disease Classifier

CSE381 capstone project 13 ("Egyptian Crop Leaf-Disease Classifier"). It classifies
**10 tomato leaf conditions** (9 diseases + healthy) from a photo and compares two
approaches, as the brief asks:

1. **Classical baseline**: leaf segmentation + hand-crafted colour/texture features + kNN.
2. **Transfer-learned CNN**: frozen ImageNet-pretrained MobileNetV3-Large + a new linear head.

Tomato was chosen because it is a major Egyptian crop and has the best public data.
Date palm has no comparable open dataset (see *Next steps*).

![PlantVillage classes](results/plantvillage_classes.jpg)

## Pipeline

**Classical** (`leafcls/features.py`, `train_classical.py`)

1. Resize to 256×256.
2. Segment the leaf: HSV saturation → Gaussian blur → Otsu threshold → open/close →
   keep the largest connected component.
3. Colour features inside the mask: 18-bin hue, 8-bin saturation and 8-bin value
   histograms, plus Lab mean and std.
4. Texture features: uniform LBP histograms (P=8,R=1 and P=16,R=2) inside the mask and
   GLCM/Haralick statistics (contrast, dissimilarity, homogeneity, energy, correlation)
   at 2 distances × 4 angles. 78 features in total.
5. Standardise, then kNN. k and the weighting are picked on the validation set; the
   final model is refit on train+val.

**CNN** (`leafcls/cnn.py`, `train_cnn.py`)

1. `timm` MobileNetV3-Large-100 with ImageNet weights, classifier removed, all weights frozen.
2. Because the backbone is frozen, each image is embedded once (1280-d), plus 4 randomly
   augmented copies of each training image (crop, flips, rotation, colour jitter).
3. Train only a dropout + linear head with AdamW and label smoothing; keep the epoch with
   the best validation accuracy.

## Results

Trained on CPU (4 cores, about 2 minutes for the CNN) using a **200-images-per-class
subset** of PlantVillage, split 60/20/20 into train/val/test (1200 / 400 / 400 images,
seed 0). The real-world column uses the 69 tomato photos of the PlantDoc test set,
which were collected from the internet and cover 8 of the 10 classes.

| Model | PlantVillage test acc | macro-F1 | Real-world (PlantDoc) acc | macro-F1 |
|---|---|---|---|---|
| Classical: colour/texture + kNN (k=1, picked on val) | 77.5 % | 0.772 | 21.7 % | 0.171 |
| Classical: same features + RBF-SVM (extra, not in brief) | 88.3 % | 0.883 | 14.5 % | 0.116 |
| **CNN: frozen MobileNetV3 + linear head** | **92.3 %** | **0.923** | 27.5 % | 0.259 |
| CNN, same head, + 672 real field photos (PlantDoc train split) | 91.0 % | 0.909 | **47.8 %** | **0.449** |

**Accuracy delta (CNN − kNN baseline, both trained on PlantVillage only): +14.8 points on PlantVillage, +5.8 points on real photos.**

What this honestly shows:

- On lab-style photos (one leaf, plain background, as in PlantVillage) the transfer-learned
  CNN clearly beats hand-crafted features, even with the backbone frozen and only
  1200 training images. Most of its remaining errors are between the spotty fungal
  diseases (early blight, target spot, septoria, leaf mold); see
  [the confusion matrix](results/cnn_plantvillage_test_confusion.png).
- **Models trained only on PlantVillage fail on real field photos.** PlantDoc images have cluttered
  backgrounds, many leaves, shadows and different cameras; accuracy collapses to
  15 to 28 % (chance is about 10 %). This is the well-known PlantVillage domain-gap
  problem, and the main thing to fix for a farmer-facing app.
- **Real field photos in training close part of the gap.** Adding the tomato part of the
  PlantDoc *train* split (672 internet photos of leaves in fields and gardens; 3 files that
  also appear in the PlantDoc test split were removed first) to the 1200 PlantVillage images
  raises real-world accuracy from 27.5 % to **47.8 %** (macro-F1 0.26 → 0.45), at a cost of
  1.3 points on PlantVillage. Everything else (frozen backbone, head, augmentation, model
  selection on PlantVillage validation) is unchanged. `train_cnn.py --extra-train
  data/plantdoc_train --tag cnn_mixed` reproduces it; results are in `results/cnn_mixed_*`.
- Caveats: the test set is small (40 images per class, so about ±2 to 4 points of noise),
  only one seed was run, and PlantVillage contains several photos of the same leaf, so
  random splits can overstate accuracy a little.

All numbers come from `results/*.json`; confusion matrices are the matching `*.png` files.

### Demo on photos from the internet

`samples/` holds one real-world photo per class (sources and licenses in
[samples/SOURCES.md](samples/SOURCES.md)). Output of `python predict.py samples/*.jpg`:

| Photo | True label | CNN top-1 | kNN |
|---|---|---|---|
| <img src="samples/early_blight.jpg" width="140"> | early blight | early blight (98 %) ✅ | early blight ✅ |
| <img src="samples/late_blight.jpg" width="140"> | late blight | late blight (100 %) ✅ | yellow leaf curl ❌ |
| <img src="samples/septoria_leaf_spot.jpg" width="140"> | septoria | early blight (74 %) ❌, septoria 2nd | bacterial spot ❌ |
| <img src="samples/yellow_leaf_curl_virus.jpg" width="140"> | yellow leaf curl | healthy (56 %) ❌, correct 2nd | yellow leaf curl ✅ |
| <img src="samples/bacterial_spot.jpg" width="140"> | bacterial spot | early blight (48 %) ❌ | yellow leaf curl ❌ |
| <img src="samples/leaf_mold.jpg" width="140"> | leaf mold | early blight (69 %) ❌ | bacterial spot ❌ |
| <img src="samples/mosaic_virus.jpg" width="140"> | mosaic virus | early blight (44 %) ❌ | yellow leaf curl ❌ |
| <img src="samples/healthy.jpg" width="140"> | healthy | septoria (40 %) ❌ | late blight ❌ |

## How to run

```bash
cd leaf-disease-classifier
pip install -r requirements.txt

# data (not committed; lands in data/)
python scripts/download_plantvillage.py --per-class 200   # 0 = all ~18k tomato images
python scripts/download_plantdoc.py                       # 69 real-world test photos
python scripts/download_plantdoc.py --split train --out data/plantdoc_train   # 675 real-world training photos
python scripts/make_splits.py

# train + evaluate (writes models/ and results/)
python train_classical.py --svm
python train_cnn.py
python train_cnn.py --extra-train data/plantdoc_train --tag cnn_mixed   # + real field photos

# diagnose new photos
python predict.py samples/*.jpg path/to/leaf.jpg

# optional web demo (stretch goal): open http://127.0.0.1:7860,
# upload a photo or click one of the sample photos
python app.py
python scripts/smoke_test_app.py   # headless check: starts app.py, sends a photo, stops it

# unit tests (no datasets needed)
python -m pytest -q tests          # 6 tests, a few seconds
```

`scripts/make_samples.py` regenerates `samples/` and the class contact sheet.
Model files go to `models/` and are not committed.

## Data and licences

- **PlantVillage** (Hughes & Salathé, 2015), tomato classes from
  [spMohanty/PlantVillage-Dataset](https://github.com/spMohanty/PlantVillage-Dataset),
  CC BY-SA 3.0. `results/plantvillage_classes.jpg` is made from these images and is
  shared under the same license.
- **PlantDoc** (Singh et al., CoDS-COMAD 2020),
  [pratikkayal/PlantDoc-Dataset](https://github.com/pratikkayal/PlantDoc-Dataset),
  CC BY 4.0. Photos collected from the internet. The 69-image tomato test split is the
  real-world test set, the train split is used for the `cnn_mixed` model, and the 8 images
  in `samples/` come from it.
- MobileNetV3 ImageNet weights from the `timm` project (Apache 2.0).

## Limitations and next steps

- Real-world accuracy is still under 50 %. Next steps: background-replacement
  augmentation, unfreezing the last backbone blocks, and validating on held-out field
  photos instead of PlantVillage.
- The real photos come from PlantDoc (internet images, mostly from outside Egypt); no
  openly licensed set of tomato leaves from Egyptian fields was available, so local
  accuracy is untested.
- The demo (`predict.py`, `app.py`) uses the PlantVillage-only model, so its outputs
  above match the main results row.
- Use all ~18k tomato images and several seeds; report mean ± std.
- Deploy `app.py` as a Hugging Face Space. It runs and answers requests locally
  (`scripts/smoke_test_app.py`); a Space also needs the two files in `models/` uploaded with it.

## Project layout

```
leaf-disease-classifier/
├── leafcls/
│   ├── classes.py      # tomato class names
│   ├── data.py         # datasets and splits
│   ├── features.py     # colour/texture features for the classical baseline
│   ├── cnn.py          # MobileNetV3 transfer learning
│   └── evaluate.py     # metrics and confusion matrices
├── scripts/            # download PlantVillage / PlantDoc, make splits and samples
├── train_classical.py / train_cnn.py
├── predict.py          # diagnose new photos
├── app.py              # optional web demo
├── results/            # metrics JSON and confusion matrices
├── tests/              # features, classes and metrics tests
└── samples/            # demo photos (see SOURCES.md)
```
