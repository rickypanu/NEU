# Steel Surface Defect Classifier

Classifies steel surface images into six defect types, using TensorFlow transfer learning (MobileNetV2) served with FastAPI.

**Live demo:** https://neu-4wdk.onrender.com  
**Training notebook:** [Google Colab](https://colab.research.google.com/drive/1kc8z3jA4CS6t7OjVri5E1HYhwfI4uyNF)

## Features
- Drag and drop image upload with preview
- Predicted defect with scores for all six classes
- TensorFlow Lite inference, so the server does not need full TensorFlow

## Dataset
[NEU surface defect database](https://www.kaggle.com/datasets/kaustubhdikshit/neu-surface-defect-database) (Kaggle copy). Classes: crazing, inclusion, patches, pitted surface, rolled-in scale, scratches.

## Approach
- MobileNetV2 pretrained on ImageNet, with a new six-class output layer.
- 80/20 train/validation split of the training folder; the dataset's validation folder was kept as the test set.
- Checked for exact duplicate images between training and test sets (none found).

## Results (360 test images)
| Model | Size | Median inference (Colab CPU) | Accuracy |
|---|---|---|---|
| TFLite float | 8.9 MB | 11.7 ms | 100% |
| TFLite quantized | 2.5 MB | 23.2 ms | 99.7% |

The float model is deployed because it was faster and small enough for a server.

## Run locally
    pip install -r requirements.txt
    python -m uvicorn main:app --reload

## Limitations
- NEU is a clean, controlled dataset, so accuracy on real factory images is likely to be lower.
- There is no "no defect" class: any image is assigned one of the six defects.

## Tests
    pip install -r requirements-dev.txt
    python -m pytest