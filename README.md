# Fabric Defect Detection with a Low-Cost Cascade

This thesis project detects defects in fabric images while keeping computation low. A light screener checks every image first, YOLO26n looks for defects in the suspicious images, and a ResNet50 classifier gives a second opinion when YOLO finds nothing.

It builds on [Low Cost Two-Stage Fabric Defect Detection at the Edge](https://arxiv.org/abs/2608.14727), which uses an autoencoder followed by YOLOv5n. We rebuilt that method with YOLO26n and compared it with our systems on the same test images.

**Thesis paper:** [Read the PDF](Fabric_Defect_IEEE_Journal_Version.pdf)

## Features

- **Light screener:** compares each image with 500 stored patches of normal fabric. It needs no defect labels and no training.
- **Defect detection:** YOLO26n draws boxes around fly yarn, holes, oil spots and thread errors.
- **Second check:** ResNet50 looks again at suspicious images where YOLO finds nothing.
- **Two versions:** Proposed A for less computation, Proposed B for finding more defects.
- **Leakage-controlled data split:** similar images stay in the same split.
- **Explainability:** heat maps show which part of the image each model reacts to.
- **Adapts to new fabric:** adding 10 normal images of a new fabric raised the screener's AUROC from 0.73 to 0.98 on dFab.

## Architecture

### Proposed system

```mermaid
flowchart TD
    IMG["Input fabric image"] --> S1

    subgraph STAGE1["Stage 1: Screener (light patch memory)"]
        S1["MobileNetV2, 224 x 224<br>784 patch features"] --> S4["Distance to the nearest of<br>500 stored normal patches"]
        S4 --> S6{"Largest distance at or<br>above threshold?"}
    end

    S6 -->|"No"| PASS["PASS: normal fabric"]
    S6 -->|"Yes"| Y1

    subgraph STAGE2["Stage 2: Detector (YOLO26n)"]
        Y1["YOLO26n, 320 x 320<br>4 defect types"] --> Y3{"Any box with<br>confidence 0.25 or more?"}
    end

    Y3 -->|"Yes"| DEF["DEFECT: boxes and type"]
    Y3 -->|"No"| C1

    subgraph STAGE3["Stage 3: Fallback classifier (Proposed B only)"]
        C1["ResNet50, 224 x 224<br>9 classes"] --> C3{"Predicted class?"}
    end

    C3 -->|"Defect free"| PASS
    C3 -->|"Any defect type"| DEF2["DEFECT: type only"]

    style PASS fill:#d5f5e3,stroke:#1e8449,color:#000
    style DEF fill:#fadbd8,stroke:#b03a2e,color:#000
    style DEF2 fill:#fadbd8,stroke:#b03a2e,color:#000
```

- **Proposed A** uses Stages 1 and 2. If YOLO26n finds no box, the image passes. It aims for less computation.
- **Proposed B** uses all three stages. It aims to find more defects.

### Training data for each model

```mermaid
flowchart LR
    D1["dFab<br>4,188 images"] --> SP["Clean, group similar images,<br>split 70 / 15 / 15"]
    D2["Kaggle<br>3,067 images"] --> SP
    SP -->|"Normal images, both datasets"| M1["Patch memory"]
    SP -->|"dFab defects with boxes<br>+ normal images, both datasets"| M2["YOLO26n"]
    SP -->|"Kaggle, 9 classes"| M3["ResNet50"]
    M1 --> SYS["Complete system"]
    M2 --> SYS
    M3 --> SYS
```

## What we did, step by step

1. **Collected the data.** We used two public datasets, dFab and Kaggle, with 7,255 images in total.
2. **Checked and split the data.** We searched for corrupt, duplicate and near-duplicate images, then made training, calibration and test splits.
3. **Rebuilt the previous method.** We trained the autoencoder with all eight combinations of its three modifications. It wrongly flagged about 67% of normal images, so it was a weak screener.
4. **Compared YOLO models.** We tested four YOLO versions, attention changes and training strategies. YOLO26n with full fine-tuning was the best on the calibration split.
5. **Built a better screener.** We made a light version of PatchCore with MobileNetV2 features and 500 patches. It reached 0.984 AUROC, against 0.656 for the autoencoder.
6. **Trained the classifiers.** We compared a custom CNN, MobileNetV2, ResNet50 and EfficientNet-B0. ResNet50 had the best calibration score and reached 96.0% test accuracy on 9 classes.
7. **Combined everything.** We joined the parts into Proposed A and Proposed B and tested all systems on the same images.
8. **Checked the results.** We removed black-and-white mask images from the final test, made heat maps and tested the screener on a new fabric dataset.

## Results

| System | Recall, dFab | Recall, both datasets | Accuracy, both datasets | GFLOPs per image* |
|---|---|---|---|---|
| YOLO26n alone | 83.9% | 80.7% | 86.0% | 1.45 |
| Previous method (autoencoder + YOLO26n) | 79.9% | 77.0% | 83.5% | 1.02 |
| **Proposed A** | 81.2% | 78.3% | 84.5% | **0.77** |
| **Proposed B** | **86.9%** | **88.1%** | **91.2%** | 1.64 |

*Expected cost when 8% of the images are defective.

- Test set: 931 images (653 defective, 278 normal). Black-and-white mask images found in the Kaggle dataset were removed.
- Proposed A uses 47% less computation than YOLO26n alone, with a small loss in recall.
- Proposed B finds the most defects of these systems and uses 13% more computation than YOLO26n alone.

## Notebooks

Run them in this order. Each one reads files saved by the earlier ones.

| Notebook | What it does |
|---|---|
| `1_Data_and_Baselines.ipynb` | Downloads and splits the data, trains YOLO26n, rebuilds the autoencoder method |
| `2_YOLO_Comparison.ipynb` | Compares YOLO versions, attention and training strategies |
| `3_New_Experiments.ipynb` | Trains the classifiers, builds the screener and tests the complete systems |
| `4_Results.ipynb` | Shows the result tables and charts, without training |

## Datasets

The images are not included in this repository. Please download them from the original sources and follow their licences.

| Dataset | Images | Labels |
|---|---|---|
| [dFab](https://universe.roboflow.com/personal-lczvh/dfab/dataset/7) (Roboflow, version 7) | 4,188 | Boxes for 4 defect types |
| [Multi-Class Fabric Defect Detection](https://www.kaggle.com/datasets/ziya07/multi-class-fabric-defect-detection-dataset) (Kaggle) | 3,067 | 9 folders: 8 defect types and defect free |

The data is split into about 70% training, 15% calibration (validation) and 15% test. Near-duplicate images are kept in the same split. Models and thresholds are chosen on the calibration split.

## How to run

1. Open the notebooks in Google Colab and select a GPU runtime. We used a Tesla T4.
2. Get a free API key from Roboflow and enter it in Section 4 of the first notebook. Do not upload your key to GitHub.
3. Run the notebooks in order. Data and results are saved in `MyDrive/fabric_thesis` on Google Drive.

## Training settings

| Model | Image size | Batch size | Epochs |
|---|---|---|---|
| YOLO26n | 320 × 320 | 16 | 120 (40 for the comparison) |
| Classifiers | 224 × 224 | 32 | Up to 25 |
| Autoencoder | 120 × 120 | 32 | 60 |

## Limitations

- The systems were not tested on an edge device. We report computation, not speed.
- The screener can pass a defective image by mistake, and the later stages then never see it.
- Some mask images were in the classifier's training set, and it was not retrained without them.
- YOLO and the classifiers were trained once per setting, so small differences between models are uncertain.

## Future work

- Retrain the classifier without the mask images.
- Collect more normal fabric images from a factory.
- Try a lighter classifier in the last stage.
- Measure the real speed on an edge device.

## Reference

R. Hossen, D. Mistry and M. H. Kamal, "Low Cost Two-Stage Fabric Defect Detection at the Edge," arXiv:2608.14727, 2026.
