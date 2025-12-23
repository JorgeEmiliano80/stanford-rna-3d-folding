import torch
import pandas as pd 
import numpy as np 
import os
import yaml 
from src.model import RNABrain 
from src.dataset import RNADataset 

def run_prediction():
    with open('config.yaml', 'r') as file:
        config = yaml.safe_load(file)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running inference on: {device}")

    # Paths
    test_csv = os.path.join(config['paths']['raw_data'], "test_sequences.csv")
    # ACTUALIZADO: Ahora busca el 'best' que genera tu nuevo train.py
    model_path = os.path.join(config['paths']['models'], "rna_brain_best.pt")
    output_csv = "outputs/submission.csv"

    # Load Model
    model = RNABrain().to(device)
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
        print(f"✅ Loaded: {model_path}")
    else:
        print(f"❌ Error: {model_path} not found.")
        return
  
    model.eval()

    test_df = pd.read_csv(test_csv)
    nt_map = {'A': 0, 'C': 1, 'G': 2, 'U': 3}
    max_len = config['data_params']['max_len']

    predictions = []

    print("Starting predictions...")
    with torch.no_grad():
        for _, row in test_df.iterrows():
            target_id = row['target_id']
            sequence = row['sequence'] # Recuperamos la cadena
            seq_len = len(sequence)    # Definimos seq_len correctamente

            # Tokenize
            tokens = [nt_map.get(nt, 4) for nt in sequence]
            # Si es muy larga, la truncamos para el modelo
            tokens_to_process = tokens[:max_len] if len(tokens) > max_len else tokens

            input_tensor = torch.full((1, max_len), 4, dtype=torch.long).to(device)
            input_tensor[0, :len(tokens_to_process)] = torch.tensor(tokens_to_process)

            # Inferencia
            output_coords = model(input_tensor) # (1, max_len, 3)

            # Ajustamos al tamaño real (truncando si excedía max_len o tomando seq_len)
            effective_len = min(seq_len, max_len)
            final_coords = output_coords[0, :effective_len, :].cpu().numpy()

            for i, coord in enumerate(final_coords):
                predictions.append({
                    'target_id': target_id,
                    'residue_index': i + 1,
                    'x': coord[0],
                    'y': coord[1],
                    'z': coord[2]
                })

    # Save
    result_df = pd.DataFrame(predictions)
    os.makedirs("outputs", exist_ok=True)
    result_df.to_csv(output_csv, index=False)
    print(f"🏁 Prediction complete! Results saved in: {output_csv}")

if __name__ == "__main__":
    run_prediction()