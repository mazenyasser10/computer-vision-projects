# Tomato Leaf-Disease Classifier

CSE381 capstone project 13 ("Egyptian Crop Leaf-Disease Classifier"). It classifies
**10 tomato leaf conditions** (9 diseases + healthy) from a photo and compares two
approaches, as the brief asks:

1. **Classical baseline**: leaf segmentation + hand-crafted colour/texture features + kNN.
2. **Transfer-learned CNN**: frozen ImageNet-pretrained MobileNetV3-Large + a new linear head.

On top of the classifier, a **farmer report** measures how much of the leaf is diseased and
explains what to do in Arabic and English, with sources ([details](#farmer-report-severity-and-what-to-do-in-arabic-and-english)).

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

## Farmer report: severity and what to do, in Arabic and English

A diagnosis alone does not tell a farmer how bad the problem is or what to do next.
`farmer_report.py` turns each photo into a one-page report that opens on any phone
(a single HTML file with the images embedded, easy to share on WhatsApp):

- **Diagnosis** in English and Arabic, with the model's confidence and its second guess.
- **Severity**: the share of the leaf area that is diseased, measured with classical
  segmentation (below), shown as a bar and a grade: none (≤ 2 %), low (≤ 10 %),
  moderate (≤ 25 %) or high (> 25 %). The cut-offs are our own choice for a readable
  label, not an agronomic standard.
- **What to do**: two or three short management tips per class, in both languages, each a
  paraphrase of one extension-service page that the report links to (UC IPM, University of
  Minnesota Extension, UF/IFAS EDIS). The tips stay general (sanitation, irrigation,
  rotation, when a protective spray is worth it); the report tells the farmer to follow the
  product label and the local agricultural extension office before spraying.
- **Safety notes** when the result should not be trusted blindly: the model is unsure
  (top-1 below 50 %); a disease was predicted but almost no damaged tissue was measured;
  "healthy" was predicted but more than 10 % of the leaf is discoloured; or the disease
  (viruses, spider mites) causes damage the severity score cannot see.

It uses the CNN trained with real field photos (`cnn_mixed`, 47.8 % on PlantDoc) when that
model exists, because farmers photograph leaves in the field.

| Confident diagnosis | Unsure diagnosis (wrong: the true label is septoria) |
|---|---|
| <img src="results/report_examples/early_blight.jpg" width="420"> | <img src="results/report_examples/septoria_leaf_spot.jpg" width="420"> |

The two pages are in [results/report_examples/](results/report_examples/) as HTML too.

**Severity measurement** (`leafcls/severity.py`)

1. Resize so the longer side is 512 px.
2. Leaf mask: Otsu threshold on the Lab b\* channel (leaf tissue, green or yellow or brown,
   is on the yellow side; grey and purple backgrounds and their shadows are not), plus
   clearly green pixels, then the largest blob with its holes filled so dark lesions inside
   the leaf still count as leaf.
3. Field photos: when that mask covers more than 15 % of the image border, GrabCut, seeded
   with the mask and a background strip along the border, separates the photographed leaf
   from the leaves and soil behind it.
4. Lesion mask: leaf pixels whose hue is outside the green band (yellow, brown, orange),
   near-black pixels, and washed-out grey pixels. Shaded green tissue keeps its hue, so
   shadows from curling leaves do not count; blue/purple pixels are treated as background.
5. Severity = lesion pixels / leaf pixels (leaf mask eroded by 2 px to drop edge halos).

**How well it works.** PlantVillage has no severity labels, so `scripts/severity_eval.py`
checks what can be checked on the 400 test photos: healthy leaves should score near zero
and spot or blight diseases clearly higher
([results/severity_plantvillage_test.json](results/severity_plantvillage_test.json)).

| Class | Median severity | 90th percentile | Graded "none" |
|---|---|---|---|
| healthy | 0.6 % | 6.2 % | 82 % |
| early blight | 10.4 % | 33.9 % | 5 % |
| late blight | 11.4 % | 39.8 % | 23 % |
| septoria leaf spot | 6.2 % | 46.8 % | 28 % |
| bacterial spot | 2.4 % | 18.5 % | 45 % |
| target spot / leaf mold | 1.4 % | 4.2 / 6.8 % | 60 / 65 % |
| spider mites / yellow leaf curl / mosaic | 1.1 / 0.5 / 0.3 % | 3.5 / 2.6 / 1.0 % | 78 / 82 / 97 % |

As a healthy-vs-diseased score the severity reaches ROC-AUC **0.80** against the six spot
and blight classes and 0.72 against all nine diseases. It works for the large lesions of
blights and septoria; small dark specks (bacterial spot, target spot) are partly missed, and
virus and mite damage (mottling, curling, stippling) is not lesion-shaped at all, which is
why the report adds a note for those classes.

![Severity per class](results/severity_by_class.png)
![Measured lesions in red, two test photos per class](results/severity_examples.jpg)

**Is the "not sure" warning useful?** `scripts/report_eval.py` runs the report on the 69
real PlantDoc test photos ([results/report_plantdoc.json](results/report_plantdoc.json)).
51 photos get a confident diagnosis, and 61 % of those are right; the 18 flagged photos are
right only 11 % of the time. The warning catches 44 % of the wrong diagnoses, so it helps,
but a confident report on a field photo is still wrong about 4 times in 10.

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

# farmer report (Arabic + English): prints a summary, writes outputs/reports/<photo>.html
python farmer_report.py samples/*.jpg
python scripts/severity_eval.py     # severity check on the PlantVillage test split
python scripts/report_eval.py       # "not sure" warning on the PlantDoc test photos

# optional web demo (stretch goal): open http://127.0.0.1:7860,
# upload a photo or click one of the sample photos; it shows the farmer report too
python app.py
python scripts/smoke_test_app.py   # headless check: starts app.py, sends a photo, stops it

# unit tests (no datasets needed)
python -m pytest -q tests          # 15 tests, a few seconds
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
- Management tips in `leafcls/advice.py` paraphrase these extension pages (one per class, linked
  in each report): UC IPM Tomato Pest Management Guidelines (bacterial spot, early blight,
  late blight, tomato yellow leaf curl, tobacco/tomato mosaic) and UC IPM Pest Notes (spider
  mites); University of Minnesota Extension (Septoria leaf spot, leaf mold); UF/IFAS EDIS
  PP351 (target spot). Arabic translations are ours.

## Limitations and next steps

- Real-world accuracy is still under 50 %. Next steps: background-replacement
  augmentation, unfreezing the last backbone blocks, and validating on held-out field
  photos instead of PlantVillage.
- The real photos come from PlantDoc (internet images, mostly from outside Egypt); no
  openly licensed set of tomato leaves from Egyptian fields was available, so local
  accuracy is untested.
- `predict.py` uses the PlantVillage-only model, so the demo table above matches the main
  results row; `farmer_report.py` and `app.py` use the `cnn_mixed` model when it exists.
- The severity score is colour-based: it misses small dark specks and dead tissue on the leaf
  edge, and on field photos the leaf mask can still include a neighbouring leaf. A small
  set of photos with hand-drawn lesion masks would allow a proper accuracy number.
- The management tips come from US extension services. Product registrations and
  recommendations differ in Egypt, which is why the report sends farmers to the local
  extension office before any spray.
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
│   ├── evaluate.py     # metrics and confusion matrices
│   ├── severity.py     # leaf + lesion segmentation, severity score and grade
│   ├── advice.py       # Arabic/English names and sourced management tips
│   └── report.py       # bilingual HTML farmer report
├── scripts/            # data download, splits, samples, severity and report checks
├── train_classical.py / train_cnn.py
├── predict.py          # diagnose new photos
├── farmer_report.py    # bilingual farmer report per photo
├── app.py              # optional web demo
├── results/            # metrics JSON and confusion matrices
├── tests/              # features, metrics, severity and report tests
└── samples/            # demo photos (see SOURCES.md)
```
