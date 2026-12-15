import base64, io, os, joblib, uvicorn
import numpy as np
from PIL import Image, ImageFilter
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = ROOT if os.path.exists(os.path.join(ROOT, "models")) else os.path.dirname(ROOT)
model = joblib.load(os.path.join(ROOT, "models", "solar_fault_rf_model.joblib"))

class Img(BaseModel):
    image_base64: str

@app.get("/health")
def health(): return {"status": "ok"}

@app.post("/predict")
def predict(data: Img):
    img = Image.open(io.BytesIO(base64.b64decode(data.image_base64))).convert("L").resize((24, 40), Image.BILINEAR).resize((48, 80), Image.BICUBIC).filter(ImageFilter.UnsharpMask(radius=2, percent=250, threshold=2))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    m, s = float(np.mean(arr)), float(np.std(arr))
    feats = [m, s, float(np.max(arr) - m), float(np.percentile(arr, 95) - np.percentile(arr, 50)), float(np.mean(arr > m + 1.5 * s)), float(np.mean(np.abs(np.diff(arr, axis=1))) + np.mean(np.abs(np.diff(arr, axis=0))))]
    p = float(model.predict_proba([feats])[0][1])
    return {"prediction": "Faulty" if p >= 0.5 else "Healthy", "confidence": round(p * 100, 1)}

if __name__ == "__main__": uvicorn.run(app, host="127.0.0.1", port=8000)