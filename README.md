# Signature detector

Detects handwritten signatures in document images, such as scanned or photographed
invoices, passports and driving licenses, and returns their bounding boxes with scores.

The detector is a Faster R-CNN with a MobileNetV3-Large FPN backbone, fine-tuned from
COCO weights on the
[Kaggle signature detection dataset](https://www.kaggle.com/datasets/mohamedadlyi/signature-detection-dataset).
The trained weights are in `final_model.pt`.

## Requirements

- Python 3.12 or newer
- Optional: a CUDA GPU, used automatically when PyTorch finds one. Detection also runs fine on a CPU.

From the project root, create a virtual environment and install the pinned dependencies
and the `signature_detector` package into it:

```bash
python -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
(You can also use `uv`.)

Run all the commands below with this environment activated.

## Detection

```bash
python detect_signatures.py data/dataset/signatures scan.jpg -o predictions.json
```

Inputs can be image files and directories. From a directory, all `.jpg`, `.jpeg`, `.png`,
`.tif` and `.tiff` files are used. The result is JSON with the boxes of every image as
`[x1, y1, x2, y2]` in pixels of the original image, and their scores:

```json
{
  "data/dataset/signatures/13.pdf.jpg": {"boxes": [[1547.81, 2256.68, 2268.37, 2543.11]], "scores": [0.9989]},
  "data/dataset/background/3.jpg": {"boxes": [], "scores": []}
}
```

| Option | Default | Meaning |
|---|---|---|
| `--model` | `final_model.pt` | trained weights |
| `--threshold` | `0.5` | minimum score of a returned box |
| `-o`, `--output` | print the JSON | JSON file to write |

How it works:

1. Every image is preprocessed by `preprocess` in `prediction.py`: strongly colored and
   dark pixels become dark ink on a white background, light background is removed, and
   the result is sharpened and denoised. 
2. The model admits any image size: it resizes the image so that its shorter side is 
   640 px and its longer side at most 1280 px, with antialiasing.
3. Signatures are detected, overlapping boxes are reduced by non-maximum suppression
   (IoU 0.3), and the boxes are mapped back to the original image.

The model is loaded with `final_model.pt` weights.

## Fine-tuning

### Data

Download the Kaggle dataset as `data/archive.zip`, which needs no Kaggle account, and
extract it to `data/kaggle_dataset`. Then split its images into training and validation
folders by their ground truth. Run the commands once, from the project root.

On Linux or macOS:

```bash
curl -L -o data/archive.zip https://www.kaggle.com/api/v1/datasets/download/mohamedadlyi/signature-detection-dataset
mkdir -p data/kaggle_dataset
unzip data/archive.zip -d data/kaggle_dataset

images=data/kaggle_dataset/images
for split in Train Test; do
  mkdir -p "$images/${split}Images"
  for label in "$images/${split}GroundTruth"/*.txt; do
    mv "$images/$(basename "$label" .txt).tif" "$images/${split}Images/"
  done
done
```

On Windows, in PowerShell (`curl.exe`, because `curl` there is a different command):

```powershell
curl.exe -L -o data/archive.zip https://www.kaggle.com/api/v1/datasets/download/mohamedadlyi/signature-detection-dataset
mkdir data/kaggle_dataset
tar -xf data/archive.zip -C data/kaggle_dataset

$images = "data/kaggle_dataset/images"
foreach ($split in "Train", "Test") {
    New-Item -ItemType Directory -Force "$images/${split}Images" | Out-Null
    foreach ($label in Get-ChildItem "$images/${split}GroundTruth/*.txt") {
        Move-Item "$images/$($label.BaseName).tif" "$images/${split}Images/"
    }
}
```

This gives:

```
data/kaggle_dataset/images/
  TrainImages/       660 training images
  TrainGroundTruth/  a .txt per image, with an "x1,y1,x2,y2" line per signature
  TestImages/        115 validation images
  TestGroundTruth/
```

The images in `data/dataset/signatures` (with signatures) and `data/dataset/background`
(without) have no labels. They are only used for a final check after training.

### Training

```bash
python run_finetuning.py --batch-size 8 16 --lr 1e-4 3e-4 --seed 1 2
```

One experiment is run for every combination of batch size, learning rate and weight
decay, and every experiment once per seed. `final_model.pt` was trained with the defaults:

| Option | Default |
|---|---|
| `--epochs` | 25 |
| `--batch-size` | 16 |
| `--lr` | 1e-4 |
| `--weight-decay` | 1e-4 |
| `--seed` | 42 |
| `--threshold` | 0.5, for the final check |
| `--results-dir` | `results` |

Every run:

1. Starts from COCO-pretrained weights, downloaded on first use (74 MB).
2. Trains with AdamW on every training image once as it is and twice augmented. The
   augmentations imitate other documents and photos. Each one is applied independently
   with a 50 % chance, so an image can get any combination: rotation by 90, 180 or 270°,
   a patterned background or recolored ink with lighter signatures, zooming out up to 2×
   on a white canvas, blur, and JPEG compression.
3. Computes the validation mAP after every epoch and keeps the weights of the best epoch.
4. Detects signatures with the best weights in `data/dataset/signatures` and
   `data/dataset/background`.

The results are saved as:

```
results/<timestamp>/
  summary.csv                     a row per run: settings, best mAP, and how many
                                  signature and background images got a detection
  bs16_lr0.0001_wd0.0001/seed_42/
    metrics.csv                   losses and validation mAP of every epoch
    best_model.pt                 weights of the best epoch, usable as --model for detection
    test_predictions.json         detections in data/dataset/signatures
    background_predictions.json   detections in data/dataset/background
```

## Project structure

- `detect_signatures.py`, `run_finetuning.py`: the two command line tools
- `final_model.pt`: trained weights
- `src/signature_detector/`: the package both tools use, with the model (`model.py`),
  datasets (`dataset_handling.py`), augmentations (`augmentation.py`), preprocessing
  (`preprocessing.py`, `prediction.py`), prediction (`prediction.py`) and the training
  loop (`training.py`)
- `notebooks/the_task.ipynb`: the task and a look at the test images
- `notebooks/final_model.ipynb`: loading and visualizing the final model
- `data/dataset/`: test images
