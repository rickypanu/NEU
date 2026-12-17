import io
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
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

@app.get("/", response_class=HTMLResponse)
def home():
    return """<meta name="viewport" content="width=device-width">
    <body style="font-family:system-ui;max-width:500px;margin:40px auto;padding:16px">
    <h2>Steel Surface Defect Classifier</h2>
    <input type="file" id="f" accept="image/*">
    <p><img id="img" width="200"></p><h3 id="r"></h3>
    <script>
    f.onchange = async () => {
      if (!f.files[0]) return;
      img.src = URL.createObjectURL(f.files[0]);
      r.textContent = "Checking...";
      const body = new FormData(); body.append("file", f.files[0]);
      const res = await fetch("/predict", {method: "POST", body});
      const d = await res.json();
      r.textContent = res.ok ? d.defect + " (score " + d.score + ")" : d.detail;
    };
    </script>"""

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
    return {"defect": CLASSES[i], "score": round(float(p[i]), 3)}