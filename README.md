# Chest X-Ray Multi-Label Classification with ResNet-18

This project explores **multi-label classification of chest X-ray images** using a pretrained ResNet-18 model in PyTorch. It uses the Indiana University chest X-ray images and their associated radiology reports. Labels are generated from report text using predefined disease-related keywords, and the model predicts five labels for each image.

The implementation is available in [`nma_multi_classification_final_shadi.ipynb`](./nma_multi_classification_final_shadi.ipynb).

## Project overview

The notebook builds an image-classification pipeline that:

1. Loads the report CSV and normalized chest X-ray images.
2. Matches report records to image files using their `uid` values.
3. Extracts five binary labels from the report's `impression` and `findings` text.
4. Creates training, validation, and test subsets.
5. Fine-tunes a classification head on a pretrained ResNet-18 backbone.
6. Evaluates predictions with per-class and macro AUROC, and visualizes losses, confusion matrices, and example predictions.

Although the notebook's title says “Multi Classification,” the task is technically **multi-label classification**: an image can have more than one positive disease label.

## Dataset and labels

The notebook uses the Indiana University chest X-ray dataset in a Kaggle environment. The paths in the original notebook point to:

```text
/kaggle/input/chest-xrays-indiana-university/
├── images/
│   └── images_normalized/
├── indiana_projections.csv
└── indiana_reports.csv
```

The report table is matched to image files through the `uid` field. The notebook successfully linked **3,851 images**.

### Target labels

Five binary targets are created from the concatenated `impression` and `findings` report text:

| Label | Example keywords used in the notebook |
|---|---|
| Atelectasis | `atelectasis`, `atelectatic` |
| Cardiomegaly | `cardiomegaly`, `enlarged heart`, `cardiac silhouette is enlarged` |
| Effusion | `effusion`, `pleural fluid` |
| Pneumonia | `pneumonia`, `consolidation`, `infiltrate`, `airspace disease` |
| No Finding | Set to 1 when none of the four disease-label groups is detected (the notebook overwrites the initial keyword-based value). |

The notebook initially lists keywords for `No Finding`, but then overwrites that label: it is set to 1 when none of the four disease-label keyword groups is detected. Thus, the final `No Finding` label is based on the absence of the other keyword-derived labels, not directly on the `No Finding` keyword list. These are **heuristic, report-derived labels**, not independently verified image annotations. Keyword matching can miss findings or assign imperfect labels depending on how a report is worded.

## Data preparation

Images are converted to RGB and transformed to the ResNet-18 input size. The notebook uses the following preprocessing:

- Resize to 256 × 256 pixels.
- Center crop to 224 × 224 pixels.
- Convert to a PyTorch tensor.
- Normalize using ImageNet channel means and standard deviations.

The training transform additionally applies random horizontal flipping and random rotation (up to 10 degrees).

The data is split into training, validation, and test subsets:

| Split | Number of images | Approximate proportion |
|---|---:|---:|
| Training | 2,695 | 70% |
| Validation | 577 | 15% |
| Test | 579 | 15% |
| **Total** | **3,851** | **100%** |

The DataLoaders use a batch size of 32. The notebook does not set a fixed random seed for the split, so the exact membership of each subset may vary between runs.

## Model and training setup

The notebook uses a pretrained **ResNet-18** from `torchvision`:

- The pretrained ResNet-18 parameters are frozen.
- The original fully connected layer is replaced with dropout (`p=0.3`) followed by a linear layer with five outputs.
- The model outputs logits, which are converted to probabilities with sigmoid during evaluation.
- `BCEWithLogitsLoss` is used with per-class positive weights to help account for class imbalance.
- The classifier head is optimized using Adam with a learning rate of `0.001` and weight decay of `1e-5`.
- `ReduceLROnPlateau` reduces the learning rate based on validation loss (`factor=0.1`, `patience=2`).
- The notebook trains for 10 epochs.

The notebook selects CUDA when available and otherwise uses CPU.

## Results

The following values are taken from the notebook's recorded 10-epoch run:

### Training history

| Epoch | Training loss | Validation loss |
|---:|---:|---:|
| 1 | 0.9431 | 0.9422 |
| 2 | 0.9009 | 0.9039 |
| 3 | 0.8844 | 0.9089 |
| 4 | 0.8652 | 0.8990 |
| 5 | 0.8624 | 0.8929 |
| 6 | 0.8480 | 0.8928 |
| 7 | 0.8510 | 0.8952 |
| 8 | 0.8489 | 0.8867 |
| 9 | 0.8353 | 0.8901 |
| 10 | 0.8320 | 0.8921 |

### Test-set performance

The notebook reports a test loss of **0.8696** and the following AUROC scores:

| Label | AUROC |
|---|---:|
| Atelectasis | 0.6864 |
| Cardiomegaly | 0.7696 |
| Effusion | 0.5588 |
| Pneumonia | 0.5451 |
| No Finding | 0.5933 |
| **Macro-average AUROC** | **0.6306** |

These are the values recorded in the notebook, not a guarantee of performance on a new split or an external dataset. The notebook also creates per-class confusion matrices by thresholding predicted probabilities at 0.5 and displays example test-image predictions. It does not report a final accuracy, precision, recall, or F1-score.

## Visualizations

The notebook includes:

- Training and validation loss curves.
- A separate confusion matrix for each of the five labels (using a probability threshold of 0.5).
- Example chest X-ray images with their report-derived ground-truth labels and predicted labels/probabilities.

## Installation

Install the main Python dependencies:

```bash
pip install numpy pandas matplotlib seaborn pillow scikit-learn torch torchvision
```

For GPU training, install the PyTorch build that matches your CUDA environment by following the [official PyTorch installation instructions](https://pytorch.org/get-started/locally/).

## Running the notebook

1. Clone or download this repository.
2. Download or mount the Indiana University chest X-ray dataset in your Kaggle environment (or another environment where you have access to the files).
3. Update `image_dir`, `iprojection_dir`, and `ireport_dir` in the first setup cell to match your local dataset paths.
4. Open `nma_multi_classification_final_shadi.ipynb` in Jupyter Notebook, JupyterLab, or Kaggle Notebooks.
5. Run the cells in order.

The notebook currently uses Kaggle-specific absolute paths. Those paths must be changed before running it outside the original Kaggle environment. The `indiana_projections.csv` file is loaded in the setup cell, but the subsequent classification pipeline uses the report CSV and image files.

## Important implementation note

There is a transform-sharing issue in the current notebook that should be corrected before treating the validation and test results as a clean evaluation. `random_split` creates subsets that reference the same underlying dataset object. The line

```python
train_dataset.dataset.transform = train_transform
```

therefore changes the transform on the shared dataset, which means the validation and test subsets can also receive the training augmentations.

A safer implementation is to create separate dataset instances for the training, validation, and test subsets, all using the same split indices but their appropriate transforms. Use the augmented transform only for training; use the resize, center-crop, tensor-conversion, and normalization transform for validation and testing. The AUROC values above are reproduced from the notebook's saved output and should be interpreted with this caveat in mind.

Other considerations:

- The labels depend on keyword matching in report text and may contain label noise.
- The 0.5 probability threshold used for confusion matrices is not tuned per class.
- The notebook does not save a model checkpoint or perform external-dataset validation.

## Repository structure

```text
.
├── README.md
└── nma_multi_classification_final_shadi.ipynb
```

## Technologies

- Python
- PyTorch and Torchvision
- ResNet-18 (pretrained)
- NumPy and Pandas
- scikit-learn
- Matplotlib and Seaborn
- Pillow

## License and dataset note

No project license or dataset redistribution permission is specified in the notebook. Before sharing data or adding a license to the repository, check the terms of the dataset and the terms applicable to any pretrained weights you use. This repository should contain the notebook and code, not copies of restricted dataset files.
