# api/main.py
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import torch
import os
import sys

# Añadir el path raíz para importar src
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.model import RNABrain
from api.utils import create_pdb_string, get_base_pairing_matrix

app = FastAPI(title="Melvits RNA Folding API")

# Configurar CORS para que React pueda conectarse
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # En producción cambiar por tu dominio
    allow_methods=["*"],
    allow_headers=["*"],
)

# Cargar Modelo al inicio
device = torch.device("cpu")
model = RNABrain(d_model=256, num_layers=6).to(device)
MODEL_PATH = "models/rna_brain_refined.pt"

if os.path.exists(MODEL_PATH):
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()
    print(f"✅ Modelo cargado exitosamente desde {MODEL_PATH}")
else:
    print(f"❌ Error: No se encontró el modelo en {MODEL_PATH}")

class RNARequest(BaseModel):
    sequence: str

@app.get("/")
def home():
    return {"status": "online", "model": "RNABrain-Refined-v1"}

@app.post("/predict")
async def predict_structure(request: RNARequest):
    sequence = request.sequence.upper()
    
    # Validaciones básicas
    if not all(base in "ACGU" for base in sequence):
        raise HTTPException(status_code=400, detail="La secuencia solo debe contener A, C, G, U")
    
    if len(sequence) > 200: # Límite por seguridad
        raise HTTPException(status_code=400, detail="Secuencia demasiado larga (Máx 200)")

    try:
        # Preparar tensores
        nt_map = {'A': 0, 'C': 1, 'G': 2, 'U': 3}
        tokens = [nt_map.get(base, 4) for base in sequence]
        input_ids = torch.tensor([tokens], dtype=torch.long).to(device)
        bp_matrix = get_base_pairing_matrix(sequence).to(device)

        # Inferencia
        with torch.no_grad():
            pred_coords, _ = model(input_ids, bp_matrix=bp_matrix)
            coords = pred_coords.squeeze(0).cpu().numpy()

        # Generar PDB
        pdb_content = create_pdb_string(sequence, coords)

        return {
            "sequence": sequence,
            "length": len(sequence),
            "pdb": pdb_content,
            "coordinates": coords.tolist() # Para cálculos en el frontend
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)