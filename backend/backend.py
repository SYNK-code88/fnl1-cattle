from fastapi import UploadFile, File
import numpy as np
from PIL import Image

from . import app, model  # Import app and model from __init__.py

@app.post("/predict/")
async def predict(file: UploadFile = File(...)):
    img = Image.open(file.file).resize((224, 224))  # adjust size if needed
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    preds = model.predict(img_array)
    class_idx = np.argmax(preds, axis=1)[0]
    return {"predicted_class": int(class_idx)}
