from fastapi import FastAPI
from tensorflow.keras.models import load_model
from custom_layers import GetItem, Stack

import os

# Create FastAPI app
app = FastAPI()

# Path to your model
MODEL_PATH = os.path.join(os.path.dirname(__file__), "../model/cattle_breed_model.h5")

# Custom objects for loading the model
CUSTOM_OBJECTS = {
    "GetItem": GetItem,
    "Stack": Stack
}

# Load the model once at startup
model = load_model(MODEL_PATH, custom_objects=CUSTOM_OBJECTS)
