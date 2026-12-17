import io
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image
from ai_edge_litert.interpreter import Interpreter

# must match the order of train.class_names
CLASSES = ["crazing", "inclusion", "patches",
           "pitted_surface", "rolled-in_scale", "scratches"]

model = Interpreter(model_path="defect_float.tflite")
model.allocate_tensors()
inp = model.get_input_details()[0]["index"]
out = model.get_output_details()[0]["index"]
app = FastAPI(title="Steel Defect Classifier")

@app.get("/", include_in_schema=False)
def home():
    return FileResponse("index.html")

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        img = Image.open(io.BytesIO(await file.read())).convert("RGB")
    except Exception:
        raise HTTPException(400, "Please upload a valid image")
    x = np.asarray(img.resize((224, 224), Image.BILINEAR), dtype=np.float32)[None]
    model.set_tensor(inp, x)
    model.invoke()
    p = model.get_tensor(out)[0]
    i = int(p.argmax())
        return {"defect": CLASSES[i],
            "scores": {c: float(v) for c, v in zip(CLASSES, p)}}