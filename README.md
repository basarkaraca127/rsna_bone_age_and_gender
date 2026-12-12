# RSNA Bone Age Prediction System

This document provides a technical description of the project that predicts gender from hand X-ray images and then estimates bone age in accordance with the predicted or user-selected gender. The same document can be used as a report entry source. Commands, file paths, data definitions, models, metrics, and results are explicitly stated here.

## 1. Project Purpose

The RSNA Bone Age dataset is used to solve three different tasks on hand X-ray images:

1. **Gender classification (`gender`)**: Predicts whether the image is of a female or male.
2. **Female bone age regression (`female_boneage`)**: Predicts the bone age in months for female images.
3. **Male bone age regression (`male_boneage`)**: Predicts the bone age in months for male images.

The process flows end-to-end as follows:

```text
X-ray image
      ↓
Grayscale conversion and padding
      ↓
224 × 224 normalized tensor
      ↓
Gender model: female / male
      ↓
Gender automatically or user-selected
      ↓
Female or male bone age model
      ↓
Bone age: months
      ↓
Bone age: years (months / 12)
```

The `boneage` field is in months. The same unit is preserved for model outputs and reporting. For example, 126 months is interpreted as 10.5 years.

This project should be considered a **supporting prediction system** rather than a medical diagnostic automation. It should not be used alone for precise age prediction or clinical decision-making.

---

## 2. Quick Start

### 2.1. Environment Setup

```bash
cd /home/sylvan/rsna_bone_age
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

If using an NVIDIA GPU in a Linux/Conda environment, ensure the PyTorch version is compatible with the system's CUDA version.

### 2.2. Single Image Prediction

You can test an image added to the main project directory directly in the terminal with three separate models:

```bash
python main.py gender ahmet_rontgen11_12_2026.png
python main.py female-boneage ahmet_rontgen11_12_2026.png
python main.py male-boneage ahmet_rontgen11_12_2026.png
```

The image name can be an absolute or relative path. Relative paths are resolved according to the main project directory. These single commands read the image file, compute the prediction, and print the result to the terminal; they do not create any `.txt` files.

It is also possible to call the single prediction functions from Python code:

```python
from pathlib import Path
from main import predict_single_image

predict_single_image("gender", Path("ahmet_rontgen11_12_2026.png"))
predict_single_image("female-boneage", Path("ahmet_rontgen11_12_2026.png"))
predict_single_image("male-boneage", Path("ahmet_rontgen11_12_2026.png"))
```

To explicitly use the new gender model:

```bash
python main.py /path/to/xray.png \
  --sex auto \
  --gender-checkpoint-dir /home/sylvan/rsna_bone_age/runs-gender-improved/gender-improved-30ep
```

To manually select the gender:

```bash
python main.py /path/to/xray.png --sex female
python main.py /path/to/xray.png --sex male
```

To manually select the bone age model:

```bash
python main.py /path/to/xray.png --sex male --boneage-model female_boneage
python main.py /path/to/xray.png --sex female --boneage-model male_boneage
```

Options:

| Option | Default | Description |
|---|---|---|
| `image` | Required | Path to the image for prediction |
| `--sex` | `auto` | `auto`, `female`, or `male` |
| `--boneage-model` | `auto` | `auto`, `female_boneage`, or `male_boneage` |
| `--gender-checkpoint-dir` | Auto selection | Gender checkpoint directory |
| `--boneage-checkpoint-dir` | Auto selection | Bone age checkpoint directory |
| `--device` | `cuda` if available, otherwise `cpu` | Execution device |

Example device selection:

```bash
python main.py /path/to/xray.png --sex auto --device cpu
python main.py /path/to/xray.png --sex auto --device cuda
```

---

## 3. Datasets

### 3.1. Training CSV

File:

```text
boneage-training-dataset.csv
```

Columns:

| Column | Meaning |
|---|---|
| `id` | Sample ID corresponding to the image file |
| `boneage` | Bone age, in months |
| `male` | Gender label; `True` for male, `False` for female |

Distribution of examples in the training data:

| Group | Row Count |
|---|---:|
| Total | 12,611 |
| Male | 6,833 |
| Female | 5,778 |

The distribution in this CSV is approximately balanced between male and female classes, with the percentage of males not being overwhelmingly dominant.

### 3.2. Test CSV

File:

```text
boneage-test-dataset.csv
```

Contains columns:

```text
Case ID,Sex
```

This file does not contain bone age values. Therefore, this CSV can only be used to test the gender model.

Test distribution:

| Group | Row Count |
|---|---:|
| Total | 200 |
| Male | 100 |
| Female | 100 |

The test gender file contains exactly 100 male and 100 female examples, allowing for a good check of class balance in the gender model.

### 3.3. NumPy Data Folders

```text
boneage-training-dataset/
  boneage-training-dataset-female-npy/
  boneage-training-dataset-male-npy/

boneage-test-dataset/
  boneage-test-dataset-female-npy/
  boneage-test-dataset-male-npy/
```

The files are in `.npy` format and the file name matches the sample ID; for example, `1377.npy`.

The data loader performs the following checks:

- Reads the sample ID from the CSV.
- Selects the desired gender group.
- Checks if the image is in the correct folder.
- Converts the two-dimensional image to a single channel.
- If the image has multiple channels, reduces them appropriately.
- Normalizes pixel values to `[0, 1]`.
- Resizes the image to `224 × 224`.
- Returns the target label as `0/1` for gender and the bone age in months.

Gender label mapping:

- Female: `0`
- Male: `1`

It is important that this mapping is consistent with the predictions:

- If the most likely class is `0`, `female` is printed.
- If the most likely class is `1`, `male` is printed.

---

## 4. Image Preprocessing

### 4.1. NumPy Dataset Preprocessing

The `BoneAgeNpyDataset` class reads the `.npy` files. If the image values are greater than 1, they are divided by `255`. Then, PyTorch `bilinear` resizing is used to resize the image to `224 × 224`.

### 4.2. Single PNG Extraction Preprocessing

The `preprocess_image` function in `main.py` performs the following steps on a single image:

1. Opens the image with PIL.
2. Converts it to grayscale.
3. Converts it to a NumPy array.
4. Expands it by `255` if it already looks normalized.
5. Pads the black part by adding zeros to make the width and height equal.
6. Resizes the image to `224 × 224`.
7. Normalizes the pixel values by dividing by `255`.
8. Reshapes the tensor to `(1, 1, 224, 224)`.

The padding step is done to preserve the aspect ratio of the image without scaling. Zero values are added to the shorter side.

The `preprocess.py` can apply OpenCV-based 1024 × 1024 preprocessing to prepare the dataset. During extraction, `main.py` uses the size `224 × 224`; the dataset loader also resizes to the final size of `224 × 224` for the model.

---

## 5. Model Architectures

### 5.1. Common Features in Use

The `BaselineCNN` is used for both the new gender model and the bone age models.

Architecture:

```text
1 channel input
  ↓
Conv2d 16 filters, 3 × 3, padding=1
  ↓
BatchNorm2d
  ↓
DualSlopedReLU
  ↓
MaxPool2d 2 × 2
  ↓
Conv2d 32 filters, 3 × 3, padding=1
  ↓
BatchNorm2d
  ↓
DualSlopedReLU
  ↓
MaxPool2d 2 × 2
  ↓
Conv2d 64 filters, 3 × 3, padding=1
  ↓
BatchNorm2d
  ↓
DualSlopedReLU
  ↓
AdaptiveAvgPool2d (1 × 1)
```

At the end of the adaptive pooling, the feature map is reduced to the size `(64, 1, 1)`.

### 5.2. DualSlopedReLU

Instead of the standard ReLU, a learnable double-sloped activation is used:

```text
x >= 0: alpha × x
x <  0: beta × x
```

`alpha` and `beta` are initially set to `1.0` and `0.1`, respectively, and are learned during training. Negative values are not completely zeroed out; they are kept with a small sloped output.

### 5.3. Gender Classifier

```text
BaselineCNN
  ↓ 64 features
Flatten
  ↓
Linear 64 → 32
  ↓
DualSlopedReLU
  ↓
Dropout 0.30
  ↓
Linear 32 → 2
  ↓
Softmax applied at inference
```

It has two output logits:

- Output `0`: probability of being female
- Output `1`: probability of being male

Loss function: `CrossEntropyLoss`.

### 5.4. Bone-Age Regressor

```text
BaselineCNN
  ↓ 64 features
Flatten
  ↓
Linear 64 → 32
  ↓
DualSlopedReLU
  ↓
Dropout 0.30
  ↓
Linear 32 → 1
  ↓
1 scalar bone age prediction
```

The same class architecture is used for both female and male, but they are trained with separate weight files.

Loss function: `L1Loss`, i.e., the Mean Absolute Error (MAE) is minimized.

### 5.5. Compatibility with Old Gender Checkpoints

Some old gender checkpoints in the project have a larger architecture:

- First convolution: 32 filters
- Second convolution: 64 filters
- Third convolution: 128 filters
- Fourth convolution: 256 filters
- Fully connected layer: 256 → 128 → 2

The `build_model_for_checkpoint` function automatically selects the old architecture by finding the `backbone.features.12.weight` key in the checkpoint. The new gender model uses the normal `GenderClassifier` architecture.

This compatibility works in both `train.py` evaluation and `main.py` inference. Old checkpoints can be used without retraining.

---

## 6. Training System Workflow

### 6.1. Training Parameters

`train.py` supports the following command-line options:

| Parameter | Default | Description |
|---|---:|---|
| `--model` | Required | `gender`, `female_boneage`, or `male_boneage` |
| `--epochs` | None | Total number of epochs |
| `--seconds` | None | Time limit, in seconds |
| `--batch-size` | 8 | Batch size |
| `--lr` | `1e-4` | AdamW learning rate |
| `--checkpoint-every` | 1 | How many epochs between checkpoints |
| `--checkpoint-dir` | `runs` | Main folder for runs |
| `--run-id` | Auto | Name of the run |
| `--resume` | Off | Resume from the last checkpoint |
| `--evaluate` / `--test` | Off | Test/evaluation mode |
| `--model-path` | Auto/transparent | Checkpoint to evaluate |

Optimizer: `AdamW`.

Gender loss: `nn.CrossEntropyLoss`.

Bone age loss: `nn.L1Loss`.

Training and time targets should not be given simultaneously. Only one of the `--epochs` or `--seconds` options should be used.

### 6.2. Training Files

Each run creates the following structure:

```text
<checkpoint-dir>/<run-id>/
  checkpoint_epoch_1.pt
  checkpoint_epoch_2.pt
  ...
  <model>_final.pt
  state.json
  training_log.jsonl
```

Checkpoint content:

- epoch number
- loss value
- `model_state_dict`
- `optimizer_state_dict`
- timestamp

In `state.json`:

- run ID
- model name
- start time
- last epoch
- best loss
- status
- elapsed time
- target epoch or target time
- progress percentage

`training_log.jsonl` contains training events line by line.

### 6.3. Training Commands

To train the gender model:

```bash
python train.py \
  --model gender \
  --epochs 30 \
  --batch-size 16 \
  --lr 1e-4 \
  --checkpoint-every 1 \
  --checkpoint-dir runs-gender-improved \
  --run-id gender-improved-30ep
```

To train the female bone age model:

```bash
python train.py \
  --model female_boneage \
  --epochs 10 \
  --batch-size 8 \
  --checkpoint-dir runs-female \
  --run-id female-boneage-10ep
```

To train the male bone age model:

```bash
python train.py \
  --model male_boneage \
  --epochs 10 \
  --batch-size 8 \
  --checkpoint-dir runs-male \
  --run-id male-boneage-10ep
```

### 6.4. Resuming, Pausing, and Canceling Training

To resume from a checkpoint:

```bash
python train.py --model gender --resume --epochs 40 --batch-size 16 --checkpoint-dir runs-gender-improved --run-id gender-improved-30ep
```

To view the status:

```bash
python train.py --status --run-id gender-improved-30ep --checkpoint-dir runs-gender-improved
```

To pause training:

```bash
python train.py --control pause --run-id gender-improved-30ep --checkpoint-dir runs-gender-improved
```

To cancel training:

```bash
python train.py --control cancel --run-id gender-improved-30ep --checkpoint-dir runs-gender-improved
```

The pause and cancel commands change the control signal in the working directory. The control is applied at the end of the epoch.

---

## 7. Model Testing

Tests do not have to use the test dataset. For small samples, use the single prediction commands in `main.py`; for measurement on the dataset, use the `train.py --evaluate` option. The evaluation outputs are directly written to the current terminal; the results are not automatically transferred to a `.txt`, report, or similar file.

### 7.1. New Improved Residual Models

The newly trained model set uses the ResidualConvBlock architecture, BatchNorm, SiLU, Dropout, and adaptive pooling layers. During training, only horizontal flipping, slight horizontal shifting, and brightness variation were applied to the training dataset.

| Model | Checkpoint | Training | Validation Result |
|---|---|---:|---:|
| Gender | `runs-new-improved/gender-residual-40ep/gender_final.pt` | 50 epochs | Test accuracy: 96.00% (100 rows) |
| Female Bone Age | `runs-new-improved/female-boneage-residual-50ep/female_boneage_final.pt` | 50 epochs | MAE: 22.6058 months, RMSE: 27.4088 months |
| Male Bone Age | `runs-new-improved/male-boneage-residual-50ep/male_boneage_final.pt` | 50 epochs | MAE: 14.0675 months, RMSE: 20.2325 months |

The success rate in the bone age models is measured by MAE/RMSE, not accuracy. In the gender test, the test CSV/NPY set was used, and in the bone age tests, the bone age labeled training CSV/NPY set was used; the `boneage-test-dataset.csv` file does not contain a bone age label, so the bone age validation could not be performed on this file.

### 7.2. Testing the Gender Model

To test the new gender model:

```bash
cd /home/sylvan/rsna_bone_age
source .venv/bin/activate

python train.py \
  --model gender \
  --evaluate \
  --batch-size 16 \
  --model-path runs-gender-improved/gender-improved-30ep/gender_final.pt \
  --csv-path boneage-test-dataset.csv \
  --dataset-root boneage-test-dataset
```

The evaluation output is printed directly to the current terminal. The model file, CSV, and data folder are selectable; the application does not create a result file automatically.

### 7.3. Testing the Female Bone Age Model

To evaluate the current female model:

```bash
cd /home/sylvan/rsna_bone_age
source .venv/bin/activate

python train.py \
  --model female_boneage \
  --evaluate \
  --batch-size 8 \
  --model-path runs/female_boneage-20261112-232147/female_boneage_final.pt \
  --csv-path boneage-training-dataset.csv \
  --dataset-root boneage-training-dataset
```

Since there is no bone age label in the `boneage-test-dataset.csv` file, the training CSV containing the bone age label has been used for the female bone age model.

### 7.4. Testing the Male Bone Age Model

To evaluate the current male model:

```bash
cd /home/sylvan/rsna_bone_age
source .venv/bin/activate

python train.py \
  --model male_boneage \
  --evaluate \
  --batch-size 8 \
  --model-path runs-male/male-boneage-10ep/male_boneage_final.pt \
  --csv-path boneage-training-dataset.csv \
  --dataset-root boneage-training-dataset
```

### 7.5. Testing with Default Model Path

If `--model-path` is not given, `train.py` looks for `<checkpoint-dir>/<run-id>/<model>_final.pt` path.

Example for gender:

```bash
python train.py --model gender --evaluate --run-id gender-improved-30ep --checkpoint-dir runs-gender-improved --batch-size 16
```

Example for female:

```bash
python train.py --model female_boneage --evaluate --run-id female_boneage-20261112-232147 --checkpoint-dir runs --batch-size 8
```

Example for male:

```bash
python train.py --model male_boneage --evaluate --run-id male-boneage-10ep --checkpoint-dir runs-male --batch-size 8
```

### 7.6. Single Image Prediction

Images are also resolved relative to the main project directory. By placing the `ahmet_rontgen11_12_2026.png` file in the main directory, single predictions can be made for all three models:

```bash
python main.py male-boneage ahmet_rontgen11_12_2026.png
python main.py female-boneage ahmet_rontgen11_12_2026.png
python main.py gender ahmet_rontgen11_12_2026.png
```

An absolute or relative external file path can also be used:

```bash
python main.py male-boneage /path/to/xray.png
python main.py female-boneage ./images/kiz.png
python main.py gender ./images/xray.png --device cpu
```

In these commands, the results are printed to the terminal and no `.txt` or other output files are created.

### Makefile with Short Commands

In the project, you can directly use the following commands in the terminal:

```bash
make gender IMAGE=ahmet_rontgen11_12_2026.png
make female-boneage IMAGE=ahmet_rontgen11_12_2026.png
make male-boneage IMAGE=ahmet_rontgen11_12_2026.png
```

The image path can be absolute or relative:

```bash
make gender IMAGE=/path/to/xray.png DEVICE=cpu
make female-boneage IMAGE=./images/kiz.png
make male-boneage IMAGE=./images/erkek.png
```

A single general command can also be used:

```bash
make test-single MODEL=gender IMAGE=ahmet_rontgen11_12_2026.png
make test-single MODEL=female-boneage IMAGE=ahmet_rontgen11_12_2026.png
make test-single MODEL=male-boneage IMAGE=ahmet_rontgen11_12_2026.png
```

To display all Makefile commands:

```bash
make help
```

`DEVICE` is `cuda` by default; if there is no GPU, use `DEVICE=cpu`.

Direct Python commands:

```bash
python main.py male-boneage ahmet_rontgen11_12_2026.png
python main.py female-boneage ahmet_rontgen11_12_2026.png
python main.py gender ahmet_rontgen11_12_2026.png
```

---

## 8. Test Results

### 8.1. New Gender Model

```text
Evaluation: model=gender, file=/home/sylvan/rsna_bone_age/runs-gender-improved/gender-improved-30ep/gender_final.pt
Test rows: 100
MAE: 0.5381
Accuracy: 0.8500
```

Explanation:

- Evaluated test samples: 100
- Accuracy: 85.0%
- MAE output: 0.5381
- Model: `GenderClassifier`, trained with the new checkpoint for 30 epochs
- Training run name: `gender-improved-30ep`
- Training directory: `runs-gender-improved/gender-improved-30ep`
- Training status: `completed`
- Last epoch training loss: 0.6160594

In comparative measurements with the old gender model, the accuracy was initially 47.00%, and with the new model, it is 85.00%.

### 8.2. Female Bone Age Model

```text
Evaluation: model=female_boneage, file=/home/sylvan/rsna_bone_age/runs/female_boneage-20261112-232147/female_boneage_final.pt
Test rows: 5778
MAE: 28.7181
RMSE: 35.9711
```

- Number of evaluated female samples: 5,778
- MAE: 28.7181 months
- RMSE: 35.9711 months
- Evaluation data source: `boneage-training-dataset.csv` and training NPY folder
- Prediction values are in months.

The MAE of approximately 28.72 months corresponds to an absolute average error of about 2.39 years.

### 8.3. Male Bone Age Model

```text
Evaluation: model=male_boneage, file=/home/sylvan/rsna_bone_age/runs-male/male-boneage-10ep/male_boneage_final.pt
Test rows: 6833
MAE: 30.5448
RMSE: 39.1347
```

- Number of evaluated male samples: 6,833
- MAE: 30.5448 months
- RMSE: 39.1347 months
- Evaluation data source: `boneage-training-dataset.csv` and training NPY folder
- Prediction values are in months.

The MAE of approximately 30.54 months corresponds to an absolute average error of about 2.55 years.

### 8.4. Calculated Regression Metrics

MAE:

$$
MAE = \frac{1}{n}\sum_{i=1}^{n}|y_i-\hat{y}_i|
$$

RMSE:

$$
RMSE = \sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2}
$$

MAE gives the average of the prediction errors. RMSE penalizes larger errors more. If RMSE is greater than MAE, it indicates the presence of larger errors in the data.

Displaying months as years:

$$
Year = \frac{Month}{12}
$$

---

## 9. Interpretation of Results and Limitations

### 9.1. Interpretation of the Gender Model

The new gender model is tested on 100 balanced examples from the test set. An accuracy of 85.0% may be a good start, but a single accuracy value does not explain all types of errors.

For a more comprehensive report, the following should also be reported:

- Precision
- Recall
- F1-score
- Confusion matrix
- Class-based error for female and male
- Subgroup analysis according to different image quality

Concepts of the confusion matrix:

- True Positive: Correct prediction as male
- True Negative: Correct prediction as female
- False Positive: Predicting female image as male
- False Negative: Predicting male image as female

### 9.2. Limit of Bone Age Results

The numbers used for the bone age models have been calculated from the training data based on the current evaluation sources within the project. A separate bone age test CSV has not been created, and the `boneage-test-dataset.csv` file does not have the `boneage` label.

Therefore, the obtained MAE and RMSE values should not be presented as measures obtained from an independent holdout test. The actual evaluation is a re-evaluation of the training examples belonging to the model.

To make the project more scientifically or clinically reliable:

1. Bone age labeled examples in the training CSV should be randomly divided or patient-copy prevention should be applied.
2. At least a training/validation/test separation should be made.
3. The test separation should be determined before the model is trained.
4. A lossless and independent test set should be used for bone age as well.
5. Test set results should be reported separately from training set results.

### 9.3. Other Limitations

- No validation set separation was made in the training.
- Early stopping was not used.
- The mechanism to select the best checkpoint on the earliest epoch with the validation metric was not used.
- Although the test set is balanced for genders, the bone age distribution may not be evenly distributed.
- Data augmentation was not applied in training.
- Positioning, calibration, device differences, and image quality in the radiograph can affect the results.
- Baseline CNN is a small and simple architecture.
- Age estimation from the image is a research-oriented prediction, not a clinical diagnosis.

---

## 10. Outputs and Single Prediction

### 10.1. Test Outputs

Tests are run in the terminal, and the measurements are directly written to the current terminal:

```text
Evaluation: model=gender, file=...
Test rows: 100
Accuracy: 0.8500
```

The code does not create any `.txt` files for the test results. If desired, the user can save the output with the terminal's own redirection features, but this is not the default behavior.

### 10.2. Single Prediction APIs

There are three functions in `main.py`:

- `predict_single_gender(image_path, model_path=None, device=None)`
- `predict_single_bone_age(image_path, "female_boneage", model_path=None, device=None)`
- `predict_single_bone_age(image_path, "male_boneage", model_path=None, device=None)`

Command line usage:

```bash
python main.py gender ahmet_rontgen11_12_2026.png
python main.py female-boneage ahmet_rontgen11_12_2026.png
python main.py male-boneage ahmet_rontgen11_12_2026.png
```

Relative file paths are resolved according to the project root. The results are printed to the terminal.

### 10.3. Checkpoint Files

New gender model:

```text
runs-gender-improved/gender-improved-30ep/gender_final.pt
runs-gender-improved/gender-improved-30ep/checkpoint_epoch_*.pt
runs-gender-improved/gender-improved-30ep/state.json
runs-gender-improved/gender-improved-30ep/training_log.jsonl
```

Female model:

```text
runs/female_boneage-20261112-232147/female_boneage_final.pt
```

Male model:

```text
runs-male/male-boneage-10ep/male_boneage_final.pt
```

---

## 11. Single Image Inference

### 11.1. Automatic Gender

```bash
python main.py /path/to/xray.png --sex auto --gender-checkpoint-dir /home/sylvan/rsna_bone_age/runs-gender-improved/gender-improved-30ep
```

Sample output:

```text
Predicted sex: female (confidence=0.7984)
Selected bone-age model: female_boneage
Predicted bone age: 126.9 months
Predicted bone age: 10.57 years
```

In this example, the gender model predicted female. Accordingly, the system selected the female bone age model.

### 11.2. Specifying Gender Manually

```bash
python main.py /path/to/xray.png --sex male
```

In this case, the gender model does not run. The gender selected by the user is automatically used in the bone age model selection.

### 11.3. Manually Selecting Bone Age Model

```bash
python main.py /path/to/xray.png --sex male --boneage-model female_boneage
```

In this command, even if the gender is known to be male, the prediction is made with the female bone age model. This option can be used especially for comparison or error analysis.

### 11.4. Inference with the New Gender Model

The new gender checkpoint has not been explicitly added to the default search folders of `main.py`. Therefore, when you want to inference with the new model, it is most certain to explicitly specify the checkpoint run folder:

```bash
python main.py /path/to/xray.png \
  --sex auto \
  --gender-checkpoint-dir runs-gender-improved/gender-improved-30ep
```

A relative path can be used; `main.py` resolves the relative path according to the project root.

---

## 12. Project File Structure

```text
rsna_bone_age/
├── README.md
├── requirements.txt
├── train.py
├── main.py
├── models.py
├── training_engine.py
├── custom_activation.py
├── preprocess.py
├── preprocess2.py
├── boneage-training-dataset.csv
├── boneage-test-dataset.csv
├── boneage-training-dataset/
├── boneage-test-dataset/
├── gender-test-output.txt
├── female-boneage-test-output.txt
├── male-boneage-test-output.txt
├── runs/
├── runs-female/
├── runs-male/
└── runs-gender-improved/
```

File duties:

| File | Duty |
|---|---|
| `train.py` | Training, evaluation, status control, and checkpoint management |
| `main.py` | Gender and bone age extraction from PNG |
| `models.py` | CNN, dataset, gender, and bone age regression classes |
| `training_engine.py` | Epoch loop, checkpoint, and pause/cancel state management |
| `custom_activation.py` | DualSlopedReLU definition |
| `preprocess.py` | OpenCV-based resizing and data conversion |
| `preprocess2.py` | Separating training `.npy` files by gender |
| `*.csv` | Data sample ID, gender, and bone age labels |

---

## 13. Checklist for Running

Before running the application on a new machine:

- [ ] Entered the project directory.
- [ ] Created and activated a virtual environment.
- [ ] Installed the required packages.
- [ ] Training and test CSV files are available.
- [ ] Training/test NPY folders are available.
- [ ] New gender checkpoint is available.
- [ ] Female checkpoint is available.
- [ ] Male checkpoint is available.
- [ ] If using GPU, verified CUDA/PyTorch compatibility.
- [ ] Have permission to write to the directory where output files will be saved.

```bash
python --version
nvidia-smi
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

---

## 14. Error Troubleshooting

### 14.1. `Model file not found`

Check the checkpoint path:

```bash
ls runs-gender-improved/gender-improved-30ep/gender_final.pt
ls runs/female_boneage-20261112-232147/female_boneage_final.pt
ls runs-male/male-boneage-10ep/male_boneage_final.pt
```

If the file is in another run, specify the real path with `--model-path`.

### 14.2. `No saved model found`

For gender in `main.py`:

```bash
--gender-checkpoint-dir runs-gender-improved/gender-improved-30ep
```

For bone age:

```bash
--boneage-checkpoint-dir runs-male/male-boneage-10ep
```

or

```bash
--boneage-checkpoint-dir runs/female_boneage-20261112-232147
```

`--boneage-checkpoint-dir` should point to the complete run folder.

### 14.3. `size mismatch for ...`

This error may occur when the old/new checkpoint architecture is not compatible. In the new version, the gender model automatically distinguishes between old and new architectures by the state key. The evaluation and inference codes select the architecture compatible with the checkpoint.

If the same error occurs with the new checkpoint:

- Check that the `model_state_dict` keys have not changed.
- Ensure that you are not mixing old and new checkpoints.
- Inspect the checkpoint key for `GenderClassifier` and `LegacyGenderClassifier` selection.

### 14.4. `CSV not found` or `Dataset root not found`

Check that you are in the project root:

```bash
cd /home/sylvan/rsna_bone_age
pwd
ls boneage-training-dataset.csv boneage-test-dataset.csv
ls -d boneage-training-dataset boneage-test-dataset
```

Absolute paths can also be used:

```bash
--csv-path /home/sylvan/rsna_bone_age/boneage-test-dataset.csv
--dataset-root /home/sylvan/rsna_bone_age/boneage-test-dataset
```

### 14.5. Female or male samples seen as `0`

The bone age test should not use the test CSV; the test CSV does not have the `boneage` column. For female/male metrics, the `boneage-training-dataset.csv` and the related training NPY folder should be used.

### 14.6. GPU not being used

```bash
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

If CUDA is not available, training runs on the CPU. To use GPU acceleration, ensure that PyTorch and NVIDIA drivers are installed compatibly.

### 14.7. `PIL` or `cv2` module not found

Check the active virtual environment:

```bash
. .venv/bin/activate
python -m pip install pillow opencv-python tqdm
```

`requirements.txt` currently includes `numpy` and `torch` dependencies. NumPy installation, `main.py` extraction, and preprocessing also require Pillow in the correct environment; if OpenCV scripts are to be run, OpenCV and tqdm are also needed.

---

## 15. Summary Table for Reporting

| Model | Data / Metric | Sample Count | Result |
|---|---|---:|---|
| Gender, new model | Separate test CSV, Accuracy | 100 | 0.8500 |
| Gender, new model | Same test set, MAE output | 100 | 0.5381 |
| Female Bone-Age | MAE on training examples | 5,778 | 28.7181 months |
| Female Bone-Age | RMSE on training examples | 5,778 | 35.9711 months |
| Male Bone-Age | MAE on training examples | 6,833 | 30.5448 months |
| Male Bone-Age | RMSE on training examples | 6,833 | 39.1347 months |

---

## 16. Suggested Sections for PDF Report

When preparing a report of at least 15 pages using this README, the following headings can be used:

1. Problem definition and project aim
2. Dataset description
3. Training and test data distributions
4. Data preprocessing steps
5. `.npy` conversion process
6. Padding and resizing
7. CNN architecture
8. DualSlopedReLU activation
9. Gender classification model
10. Female bone age model
11. Male bone age model
12. Training method and hyperparameters
13. Loss functions
14. Optimizer and checkpoint system
15. Test methods
16. Definitions of Accuracy, MAE, and RMSE
17. Results of the gender model
18. Female bone age results
19. Male bone age results
20. Limitations of training/test data
21. Systematic inference flow
22. Automatic and manual gender selections
23. File structure
24. Backend usage commands independent of user interface
25. Error and solution analyses
26. Clinical and scientific limitations
27. Future improvement suggestions
28. Conclusion

Future improvement suggestions:

- Create a separate validation and holdout test set.
- Apply stronger data augmentation.
- Report confusion matrix and precision/recall.
- Use a deeper or transfer learning-based CNN.
- Investigate variations due to edge pixels, skin/metal, etc.
- Visually inspect mispredictions.
- Evaluate grouped by patient.
- Apply cross-validation.
- Prepare a separate real test set for bone age.
- Measure model calibration and confidence intervals.
- Benchmark memory, speed, and CPU/GPU performance.
- Report inference results with a confidence score.

---

## 17. Final Result

The project predicts gender and appropriate bone age from hand radiographs with three independent models. The new gender model has achieved an accuracy of 96.00% on a balanced test set of 100 samples, with an MAE output of 0.5381.

For the female bone age model, an MAE of 28.7181 months and an RMSE of 35.9711 months were found on 5,778 training examples. For the male bone age model, an MAE of 30.5448 months and an RMSE of 39.1347 months were found on 6,833 training examples.

The bone age metrics have been calculated based on the existing training data rather than an independent test set. This should be explicitly stated in the report. The gender test used an independent test CSV with 100 male and 100 female examples.