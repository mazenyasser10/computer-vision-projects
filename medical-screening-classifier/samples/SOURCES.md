# Sample images: sources and licenses

These nine chest X-rays are only for the demo (`medscreen.predict`) and the README figures. They are **not** used for training or for the reported metrics, and they come from a different source than the training data, so treat predictions on them as a rough out-of-distribution check.

All nine were taken from the [ieee8023/covid-chestxray-dataset](https://github.com/ieee8023/covid-chestxray-dataset) collection (Cohen et al., 2020), which records the original source and license of every image in its `metadata.csv`. Each image was converted to grayscale, downscaled so the longer side is 512 px, and saved as JPEG. No other changes were made. Labels are the `finding` recorded in that metadata, not our own reading.

| File | Finding (from metadata) | View | Original source | License |
|------|-------------------------|------|-----------------|---------|
| normal_01.jpg | No finding | PA | [ml-workgroup/covid-19-image-repository](https://github.com/ml-workgroup/covid-19-image-repository), doi:10.6084/m9.figshare.12275009 (file `2c35005f.jpg`) | CC BY 3.0 |
| normal_02.jpg | No finding | PA | same repository (file `ada8c494.jpg`) | CC BY 3.0 |
| normal_03.jpg | No finding | PA | [Eurorad case 16745](https://www.eurorad.org/case/16745) (file `16745_2_1.PNG`) | CC BY-NC-SA 4.0 |
| normal_04.jpg | No finding | PA | [Eurorad case 16745](https://www.eurorad.org/case/16745) (file `16745_3_1.png`) | CC BY-NC-SA 4.0 |
| pneumonia_bacterial_01.jpg | Pneumonia, bacterial (Streptococcus) | PA | [Radiopaedia: pneumococcal pneumonia](https://radiopaedia.org/cases/pneumococcal-pneumonia) (file `pneumococcal-pneumonia-day0.jpg`) | CC BY-NC-SA 3.0 |
| pneumonia_bacterial_02.jpg | Pneumonia, bacterial (Klebsiella) | PA | [Radiopaedia: Klebsiella pneumonia 1](https://radiopaedia.org/cases/klebsiella-pneumonia-1) (file `klebsiella-pneumonia-1.jpg`) | CC BY-NC-SA 3.0 |
| pneumonia_bacterial_03.jpg | Pneumonia, bacterial (Legionella) | PA | [Radiopaedia: Legionella pneumonia 2](https://radiopaedia.org/cases/legionella-pneumonia-2) (file `legionella-pneumonia-2.jpg`) | CC BY-NC-SA 3.0 |
| pneumonia_viral_01.jpg | Pneumonia, viral (influenza) | PA | [Eurorad case 10960](https://www.eurorad.org/case/10960) (file `000001-6.png`) | CC BY-NC-SA 4.0 |
| pneumonia_viral_02.jpg | Pneumonia, viral (varicella) | PA | [Eurorad case 13878](https://www.eurorad.org/case/13878) (file `000006-2.png`) | CC BY-NC-SA 4.0 |

The metadata lists the Radiopaedia images as "CC BY-NC-SA" without a version; Radiopaedia's case content is published under CC BY-NC-SA 3.0. The NC-SA images may be used for non-commercial purposes such as this coursework, and the resized copies here are shared under the same license as their originals.

Dataset citation: J. P. Cohen, P. Morrison, L. Dao, K. Roth, T. Q. Duong, M. Ghassemi. *COVID-19 Image Data Collection: Prospective Predictions Are the Future.* arXiv:2006.11988, 2020.
