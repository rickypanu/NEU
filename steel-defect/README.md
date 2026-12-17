# Steel Surface Defect Classifier

Classifies steel surface images into six defect types, using TensorFlow transfer learning (MobileNetV2) served with FastAPI.

## Dataset
NEU surface defect database. Classes: crazing, inclusion, patches, pitted surface, rolled-in scale, scratches.

## Results (360 test images)
| Model | Size | Median inference (Colab CPU) | Accuracy |
|---|---|---|---|
| TFLite float | 8.9 MB | 11.7 ms | 100% |
| TFLite quantized | 2.5 MB | 23.2 ms | 99.7% |

The float model is deployed because it was faster and small enough for a server.

## Run
    pip install -r requirements.txt
    python -m uvicorn main:app --reload

## Limitations
- NEU is a clean, controlled dataset, so accuracy on real factory images is likely to be lower.
- There is no "no defect" class: any image is assigned one of the six defects.