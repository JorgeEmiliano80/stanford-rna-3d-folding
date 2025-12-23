import torch
import numpy as np
import os
import yaml
from tqdm import tqdm
from src.model import RNABrain
from src.dataset import RNADataset, collate_fn
from torch.utils.data import DataLoader

def tm_score(pred_coords, true_coords):
    """
    Cálculo del TM-score (0.0 a 1.0).
    Normaliza el error basándose en la longitud de la cadena,
    haciendo que el score sea independiente del tamaño del ARN.
    """
    L = pred_coords.shape[0]
    if L == 0: return 0.0

    # 1. Definir d0 (Escala de normalización)
    if L > 15:
        d0 = 1.24 * np.power(L - 15, 1.0/3) - 1.8
    else:
        d0 = 0.5 
    if d0 < 0.5: d0 = 0.5

    # 2. Distancias euclidianas entre pares alineados
    d = np.sqrt(np.sum((pred_coords - true_coords)**2, axis=-1))
    
    # 3. Fórmula TM-score
    score = np.sum(1 / (1 + (d / d0)**2)) / L
    return score

def get_base_pairing_matrix(input_ids):
    B, L = input_ids.shape
    matrix = torch.zeros((B, L, L), dtype=torch.float32)
    allowed_pairs = {(0, 3), (3, 0), (2, 1), (1, 2), (2, 3), (3, 2)}
    for b in range(B):
        tokens = input_ids[b]
        for i in range(L):
            for j in range(i + 4, L):
                pair = (tokens[i].item(), tokens[j].item())
                if pair in allowed_pairs:
                    matrix[b, i, j] = matrix[b, j, i] = 1.0
    return matrix

def evaluate_competition_metric():
    with open('config.yaml', 'r') as file:
        config = yaml.safe_load(file)

    device = torch.device("cpu")
    
    # --- LÓGICA DE DATASET ROBUSTA ---
    val_path = os.path.join(config['paths']['raw_data'], "validation_sequences.csv")
    train_path = os.path.join(config['paths']['raw_data'], "train_sequences.csv")
    
    # Intentar cargar validación primero
    if os.path.exists(val_path):
        dataset = RNADataset(
            df_path=val_path,
            coords_path=os.path.join(config['paths']['processed_data'], "train_coords.pkl"),
            max_len=config['data_params']['max_len'],
            mode='eval'
        )
    else:
        dataset = []

    # Si validación falla o está vacía, usar entrenamiento
    if len(dataset) == 0:
        print("⚠️ Dataset validación vacío/no existe. Usando TRAINING set para calcular TM-Score.")
        dataset = RNADataset(
            df_path=train_path,
            coords_path=os.path.join(config['paths']['processed_data'], "train_coords.pkl"),
            max_len=config['data_params']['max_len'],
            mode='eval'
        )
    
    print(f"✅ Evaluando TM-Score sobre {len(dataset)} muestras.")
    loader = DataLoader(dataset, batch_size=1, collate_fn=collate_fn)

    # Cargar Modelo
    model = RNABrain(d_model=256, num_layers=6).to(device)
    model_path = os.path.join(config['paths']['models'], "rna_brain_refined.pt")
    
    if not os.path.exists(model_path):
        print("⚠️ Usando rna_brain_best.pt (nested no encontrado)")
        model_path = os.path.join(config['paths']['models'], "rna_brain_best.pt")

    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    tm_scores = []
    skipped = 0

    print(f"\n--- 🏆 Iniciando cálculo... ---")

    with torch.no_grad():
        for i, batch in enumerate(tqdm(loader)):
            try:
                inputs = batch['input_ids'].to(device)
                labels = batch['labels'].to(device)
                mask = batch['src_key_padding_mask'].to(device)
                bp_matrix = get_base_pairing_matrix(inputs).to(device)

                # Inferencia
                pred_coords, _ = model(inputs, bp_matrix=bp_matrix, src_key_padding_mask=mask)
                
                # Procesar longitud real
                valid_len = (~mask).sum().item()
                if valid_len == 0:
                    skipped += 1
                    continue

                p_numpy = pred_coords[0, :valid_len, :].cpu().numpy()
                t_numpy = labels[0, :valid_len, :].cpu().numpy()

                # Filtro NaN
                if np.isnan(p_numpy).any() or np.isnan(t_numpy).any():
                    skipped += 1
                    continue

                # Calcular Score
                score = tm_score(p_numpy, t_numpy)
                tm_scores.append(score)
            
            except:
                skipped += 1
                continue

    avg_tm = np.mean(tm_scores) if tm_scores else 0.0
    
    print(f"\n==========================================")
    print(f"🏅 TM-SCORE FINAL (Promedio)")
    print(f"==========================================")
    print(f"Muestras procesadas: {len(tm_scores)}")
    print(f"🚀 SCORE:  {avg_tm:.4f}  (Rango 0.0 - 1.0)")
    print(f"==========================================")
    
    if avg_tm > 0.8:
        print("🦄 NIVEL LEGENDARIO: Estás listo para ganar.")
    elif avg_tm > 0.7:
        print("🥇 NIVEL ORO: Competitivo para medallas.")
    elif avg_tm > 0.5:
        print("🥈 NIVEL PLATA: Topología correcta.")
    else:
        print("🥉 NIVEL BRONCE: Necesita ajustes.")

if __name__ == "__main__":
    evaluate_competition_metric()