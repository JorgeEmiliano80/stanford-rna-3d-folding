import torch
import pandas as pd
import numpy as np
import os
import yaml
from tqdm import tqdm
from src.model import RNABrain

def get_base_pairing_matrix(sequence):
    """Genera la matriz bioquímica necesaria para el modelo."""
    nt_map = {'A': 0, 'C': 1, 'G': 2, 'U': 3}
    tokens = [nt_map.get(base, 4) for base in sequence]
    L = len(tokens)
    matrix = torch.zeros((1, L, L), dtype=torch.float32)
    allowed_pairs = {(0, 3), (3, 0), (2, 1), (1, 2), (2, 3), (3, 2)}
    for i in range(L):
        for j in range(i + 4, L):
            if (tokens[i], tokens[j]) in allowed_pairs:
                matrix[0, i, j] = matrix[0, j, i] = 1.0
    return matrix

def generate_submission():
    # 1. Cargar Configuración
    with open('config.yaml', 'r') as file:
        config = yaml.safe_load(file)
    
    device = torch.device("cpu")
    print("--- 🚀 Generando Submission para Kaggle (Strategy: Best of 5 Noise) ---")

    # 2. Cargar Datos de Test
    # Intenta cargar el archivo oficial de test, si no existe, usa validación para simulacro
    test_path = os.path.join(config['paths']['raw_data'], "test_sequences.csv")
    
    if not os.path.exists(test_path):
        print("⚠️ No se encontró test_sequences.csv en raw_data.")
        print("   -> Usando validation_sequences.csv para simular la estructura del archivo.")
        test_path = os.path.join(config['paths']['raw_data'], "validation_sequences.csv")
        # Si tampoco existe validation, usa train (último recurso)
        if not os.path.exists(test_path):
             test_path = os.path.join(config['paths']['raw_data'], "train_sequences.csv")
    
    df_test = pd.read_csv(test_path)
    print(f"📂 Procesando {len(df_test)} secuencias desde: {test_path}")

    # 3. Cargar el Modelo REFINADO (Tu campeón)
    model = RNABrain(d_model=256, num_layers=6).to(device)
    
    refined_path = os.path.join(config['paths']['models'], "rna_brain_refined.pt")
    nested_path = os.path.join(config['paths']['models'], "rna_brain_nested.pt")
    
    if os.path.exists(refined_path):
        print(f"💎 Usando modelo REFINADO: {refined_path}")
        model.load_state_dict(torch.load(refined_path, map_location=device))
    elif os.path.exists(nested_path):
        print(f"⚠️ Usando modelo NESTED: {nested_path}")
        model.load_state_dict(torch.load(nested_path, map_location=device))
    else:
        raise FileNotFoundError("❌ No se encontraron modelos entrenados.")

    model.eval() 

    # 4. Bucle de Inferencia
    submission_rows = []
    nt_map = {'A': 0, 'C': 1, 'G': 2, 'U': 3}

    # Barra de progreso
    for idx, row in tqdm(df_test.iterrows(), total=len(df_test)):
        # Identificador de la secuencia (Kaggle suele usar 'id' o 'id_min'/'id_max')
        # Si no hay columna 'id', usamos un genérico SEQ_{indice}
        seq_id = row['id'] if 'id' in row else f"SEQ_{idx}"
        sequence = row['sequence']
        L = len(sequence)

        # Preprocesamiento
        tokens = [nt_map.get(base, 4) for base in sequence]
        input_ids = torch.tensor([tokens], dtype=torch.long).to(device)
        bp_matrix = get_base_pairing_matrix(sequence).to(device)

        # --- ESTRATEGIA: Predicción Base + Variaciones ---
        predictions = []
        
        with torch.no_grad():
            # 1. Obtener la predicción base "perfecta" del modelo
            coords_base, _ = model(input_ids, bp_matrix=bp_matrix)
            base_np = coords_base.squeeze(0).cpu().numpy() # (L, 3)
            
            # 2. Generar las 5 variantes requeridas
            for k in range(5):
                if k == 0:
                    # La primera es la predicción pura (sin ruido)
                    predictions.append(base_np)
                else:
                    # Las otras 4 tienen micro-vibraciones (0.05 Å)
                    # Esto ayuda a cubrir la incertidumbre local
                    noise = np.random.normal(0, 0.05, base_np.shape)
                    pred_variant = base_np + noise
                    predictions.append(pred_variant)

        # --- FORMATO DE SALIDA (Residue-wise) ---
        # Kaggle pide una fila por cada residuo (nucleótido)
        for i in range(L):
            res_name = sequence[i]
            res_id = i + 1
            
            # ID único por fila: {sequence_id}_{residue_number}
            row_id = f"{seq_id}_{res_id}"
            
            csv_line = {
                'ID': row_id,
                'resname': res_name,
                'resid': res_id
            }
            
            # Rellenar coordenadas x_1...z_5
            for k in range(5):
                coords = predictions[k][i]
                csv_line[f'x_{k+1}'] = f"{coords[0]:.3f}"
                csv_line[f'y_{k+1}'] = f"{coords[1]:.3f}"
                csv_line[f'z_{k+1}'] = f"{coords[2]:.3f}"
            
            submission_rows.append(csv_line)

    # 5. Guardar CSV Final
    output_filename = "submission.csv"
    df_submission = pd.DataFrame(submission_rows)
    
    # Asegurar el orden de columnas correcto (opcional pero recomendado)
    cols = ['ID', 'resname', 'resid']
    for k in range(1, 6):
        cols.extend([f'x_{k}', f'y_{k}', f'z_{k}'])
    
    # Reordenar si las columnas existen
    existing_cols = [c for c in cols if c in df_submission.columns]
    df_submission = df_submission[existing_cols]

    df_submission.to_csv(output_filename, index=False)
    
    print(f"\n✅ ¡MISIÓN CUMPLIDA! Archivo generado: {output_filename}")
    print(f"📊 Filas totales: {len(df_submission)}")
    print(f"🔮 Muestras de ejemplo:")
    print(df_submission.head(3))

if __name__ == "__main__":
    generate_submission()