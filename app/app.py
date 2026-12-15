import base64, io, requests, threading, time, uvicorn
import gradio as gr
from PIL import Image, ImageFilter
from main import app as api_app

threading.Thread(target=lambda: uvicorn.run(api_app, host="127.0.0.1", port=8000), daemon=True).start()
time.sleep(1)

def run(img):
    bic = img.convert("L").resize((24, 40), Image.BILINEAR).resize((48, 80), Image.BICUBIC)
    shp = bic.filter(ImageFilter.UnsharpMask(radius=2, percent=250, threshold=2))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    res = requests.post("http://127.0.0.1:8000/predict", json={"image_base64": base64.b64encode(buf.getvalue()).decode()}).json()
    conf = res["confidence"] if res["prediction"] == "Faulty" else round(100 - res["confidence"], 1)
    return bic.resize((240, 400), Image.NEAREST), shp.resize((240, 400), Image.NEAREST), f"{res['prediction']} ({conf}%)"

gr.Interface(fn=run, inputs=gr.Image(type="pil"), outputs=[gr.Image(label="Bicubic"), gr.Image(label="Sharpened"), gr.Textbox(label="Result")], flagging_mode="never").launch()