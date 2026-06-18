# ANLY 677 Group7 
##  Incorrect Facemask-Wearing Detection Algorithm Comparison
### Ke Shi, Yuquan Xu, Yixuan Cheng
The COVID-19 pandemic has wreaked havoc all over the planet. 
The pandemic has brought profound change to people’s economic and social lives. 
During this global health crisis, numerous measures were enforced to fight off the adverse effects of this pandemic. 
Wearing facemasks has become one of the most influential and essential mechanisms governments adopt worldwide. 
The correct use of masks necessitates careful attention to general hygiene standards. 
The most important is adequate mouth and nose coverage while avoiding gaps between the face and the mask. 
However, a large number of people are reluctant to put on masks correctly, which poses a high risk for the transmission of infection. 
Thus, it is crucial to control the incorrect use of masks and guide people to wear masks correctly as they enter public spaces.
The primary purpose of our study is to compare the performance and accuracy of different methods proposed to distinguish whether a person is wearing a mask properly. 
We aim to determine which algorithm yields the highest accuracy to help determine the best practice to incorporate. 
Traditionally, face mask detection was applied to prevent terrorist attacks and reduce illegal 
and criminal conduct (Ejaz et al., 2019, Ge et al., 2017). Following the COVID-19 epidemic, researchers conducted several face mask occlusion studies (Su et al., 2021). 
VGG (Simonyan & Zisserman, 2015), ResNet-50 (He et al., 2016), Alex (Krizhevsky, Sutskever & Hinton, 2012) and various classification systems were used to detect if the mask was worn correctly. 

## Repository structure

```
models/      # source notebooks (.ipynb) + their rendered .html, per architecture
results/     # rendered .html of each run (frozen record of the original results)
Data.rtf     # link to the dataset on Google Drive
```

Architectures compared: AlexNet, VGG, ResNet, MobileNet, EfficientNet, ShuffleNet.
Each is run on three tasks: `human` (person detection), `mask` (mask vs. no-mask), `TypeMasks` (mask-wearing type). AlexNet ships as rendered `.html` only (no notebook).

## How to run

1. Install dependencies (a CUDA GPU is optional; the notebooks fall back to CPU):
   ```bash
   pip install -r requirements.txt
   ```
2. Download the dataset from the Google Drive link in [Data.rtf](Data.rtf) and place it so that the layout is:
   ```
   projectdataset/{human,masked,TypeMasks}/{train,test}/<class>/<images>
   ```
3. Open a notebook under `models/<arch>/` and run the cells top to bottom. Paths are configurable via environment variables (defaults shown):
   - `DATA_ROOT`  → dataset root (default `projectdataset`)
   - `SAVE_DIR`   → where epoch checkpoints are written/read (default `save_model`)
   - `VGG11_WEIGHTS` → path to the `vgg11-bbd30ac9.pth` ImageNet weights (VGG notebooks only)

   Training writes `save_model/epoch_<n>_best_model.pth`; the test cell reloads one of those checkpoints. Neither the dataset nor the checkpoints are tracked in git.

## Notes

- The `.html` files are the **frozen rendered output of the original 2022 runs** — they are kept as the results record and are *not* regenerated from the cleaned notebooks. Re-running a notebook may therefore differ from the recorded HTML (see the two fixes below).
- **Dataset paths fixed:** previously the `mobilenet`, `resnet` and `shuffleNet` notebooks all loaded the `masked` dataset regardless of task. Each notebook now loads its own task — `human` / `masked` / `TypeMasks` — matching the `efficientnet` and `vgg` notebooks.
- **`num_classes` inferred from the data:** the from-scratch models (`efficientnet`, `mobilenet`, `resnet`, `shuffleNet`) now set `num_classes=len(train_dataset.classes)`, so the classification head always matches the dataset. `vgg` keeps `num_classes=1000` because it loads the ImageNet-pretrained `vgg11-bbd30ac9.pth` weights, whose final layer requires that size.
- All five architectures pass a forward-pass smoke test (random `2×3×224×224` input → `2×num_classes` output).