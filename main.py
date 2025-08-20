from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib

# Cargar modelos entrenados
model_grasas = joblib.load("modelo_ridge_grasas.pkl")
model_carbohidratos = joblib.load("modelo_ridge_carbohidratos.pkl")
model_calorias = joblib.load("modelo_ridge_calorias.pkl")
model_azucar = joblib.load("modelo_ridge_azucar.pkl")
model_grasassaturadas = joblib.load("modelo_ridge_grasassaturadas.pkl")
model_proteina = joblib.load("modelo_ridge_proteina.pkl")

app = FastAPI(title="Predicción Nutricional API")

class RecipeData(BaseModel):
    Minutos: int
    Cerdo: int
    Queso: int
    Vegana: int
    Pollo: int
    Patatas: int
    Saludable: int
    Pescado: int
    Desayuno: int
    Asado: int
    Almuerzo: int
    Horno: int
    Salsa: int
    Verduras: int
    Fruta: int
    Carne: int
    Postre: int
    RecipeServings: int
    NumeroIngredientes: int
    IngMantequilla: int
    IngAzucar: int
    IngHuevos: int
    IngHarina: int
    IngLeche: int
    IngSal: int
    IngAceite: int

@app.post("/predict/grasas")
def predict_grasas(data: RecipeData):
    input_df = pd.DataFrame([data.dict()])
    prediction = model_grasas.predict(input_df)[0]
    return {"grasas_persona": prediction}

@app.post("/predict/carbohidratos")
def predict_carbohidratos(data: RecipeData):
    input_df = pd.DataFrame([data.dict()])
    prediction = model_carbohidratos.predict(input_df)[0]
    return {"carbohidratos_persona": prediction}

@app.post("/predict/calorias")
def predict_calorias(data: RecipeData):
    input_df = pd.DataFrame([data.dict()])
    prediction = model_calorias.predict(input_df)[0]
    return {"calorias_persona": prediction}

@app.post("/predict/azucar")
def predict_azucar(data: RecipeData):
    input_df = pd.DataFrame([data.dict()])
    prediction = model_azucar.predict(input_df)[0]
    return {"azucar_persona": prediction}

@app.post("/predict/grasassaturadas")
def predict_grasassaturadas(data: RecipeData):
    input_df = pd.DataFrame([data.dict()])
    prediction = model_grasassaturadas.predict(input_df)[0]
    return {"grasassaturadas_persona": prediction}

@app.post("/predict/proteina")
def predict_proteina(data: RecipeData):
    input_df = pd.DataFrame([data.dict()])
    prediction = model_proteina.predict(input_df)[0]
    return {"proteina_persona": prediction}