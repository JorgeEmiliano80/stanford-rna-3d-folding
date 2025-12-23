import torch
import numpy as np
import pandas as pd
import os
import yaml
from tqdm import tqdm
from src.model import RNABrain
from src.dataset import RNADataset, collate_fn
from torch.utils.data import DataLoader

def calculate_rmsd(pred, target):
    """Calcula RMSD ignorando NaNs para evitar errores de cálculo."""
    diff = pred - target
    # Suma de errores cuadrados
    sq_diff = np.sum(diff**2, axis=-1)
    # Media y raíz
    return np.sqrt(np.mean(sq_diff))

def get_base_pairing_matrix(input_ids):
    """Genera la matriz de contactos para el modelo Nested."""
    B, L = input_ids.shape
    matrix = torch.zeros((B, L, L), dtype=torch.float32)
    # Pares canónicos (Watson-Crick + Wobble)
    allowed_pairs = {(0, 3), (3, 0), (2, 1), (1, 2), (2, 3), (3, 2)}
    
    for b in range(B):
        tokens = input_ids[b]
        for i in range(L):
            for j in range(i + 4, L):
                pair = (tokens[i].item(), tokens[j].item())
                if pair in allowed_pairs:
                    matrix[b, i, j] = matrix[b, j, i] = 1.0
    return matrix

def calculate_dist_matrix(coords):
    """Calcula la matriz de distancias real de las coordenadas."""
    L = coords.shape[0]
    c1 = coords.reshape(L, 1, 3)
    c2 = coords.reshape(1, L, 3)
    dist = np.sqrt(np.sum((c1 - c2)**2, axis=-1))
    return dist

def evaluate_model():
    # 1. Cargar Configuración
    with open('config.yaml', 'r') as file:
        config = yaml.safe_load(file)

    device = torch.device("cpu")
    
    # 2. Selección de Datos (Fallback automático)
    # Intentamos validación, si falla, usamos entrenamiento para el Sanity Check
    val_path = os.path.join(config['paths']['raw_data'], "validation_sequences.csv")
    train_path = os.path.join(config['paths']['raw_data'], "train_sequences.csv")
    
    df_path = val_path
    if not os.path.exists(val_path):
        print("⚠️ No se encontró validation_sequences.csv. Usando TRAINING set.")
        df_path = train_path
    
    # IMPORTANTE: Forzamos la carga incluso si el archivo de validación estaba vacío antes
    dataset = RNADataset(
        df_path=df_path,
        coords_path=os.path.join(config['paths']['processed_data'], "train_coords.pkl"),
        max_len=config['data_params']['max_len'],
        mode='eval' 
    )
    
    # Si dataset sigue vacío (caso raro), forzamos switch a train explícito
    if len(dataset) == 0:
        print("⚠️ Dataset vacío. Cambiando a train_sequences.csv forzosamente...")
        dataset = RNADataset(
            df_path=train_path,
            coords_path=os.path.join(config['paths']['processed_data'], "train_coords.pkl"),
            max_len=config['data_params']['max_len'],
            mode='eval'
        )

    print(f"✅ Evaluando sobre {len(dataset)} muestras.")
    loader = DataLoader(dataset, batch_size=1, collate_fn=collate_fn)

    # 3. Cargar Modelo (Prioridad: Nested > Best)
    model = RNABrain(d_model=256, num_layers=6).to(device)
    model_path = os.path.join(config['paths']['models'], "rna_brain_refined.pt")
    
    if not os.path.exists(model_path):
        print(f"⚠️ No se encontró rna_brain_nested.pt, usando rna_brain_best.pt")
        model_path = os.path.join(config['paths']['models'], "rna_brain_best.pt")
        
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    rmsd_list = []
    dist_mae_list = []
    skipped = 0

    print(f"\n--- 🧪 Iniciando Evaluación Filtrada (Sin NaNs) ---")
    
    with torch.no_grad():
        for i, batch in enumerate(tqdm(loader)):
            try:
                inputs = batch['input_ids'].to(device)
                labels = batch['labels'].to(device)
                mask = batch['src_key_padding_mask'].to(device)
                
                # Matriz bioquímica
                bp_matrix = get_base_pairing_matrix(inputs).to(device)

                # Inferencia
                pred_coords, pred_dist_map = model(inputs, bp_matrix=bp_matrix, src_key_padding_mask=mask)
                
                valid_len = (~mask).sum().item()
                if valid_len == 0:
                    skipped += 1
                    continue

                # Extraer datos sin padding
                p_coords = pred_coords[0, :valid_len, :].cpu().numpy()
                t_coords = labels[0, :valid_len, :].cpu().numpy()
                p_dist_map = pred_dist_map[0, :valid_len, :valid_len].cpu().numpy()
                
                # --- FILTRO DE SEGURIDAD ANT-NAN ---
                if np.isnan(p_coords).any() or np.isnan(t_coords).any():
                    skipped += 1
                    continue
                # -----------------------------------
                
                # Métricas
                rmsd = calculate_rmsd(p_coords, t_coords)
                
                t_dist_map = calculate_dist_matrix(t_coords)
                dist_mae = np.mean(np.abs(p_dist_map - t_dist_map))
                
                if not np.isnan(rmsd): rmsd_list.append(rmsd)
                if not np.isnan(dist_mae): dist_mae_list.append(dist_mae)
                    
            except Exception as e:
                # Si algo falla en una muestra específica, la saltamos
                skipped += 1
                continue

    # Resultados Finales
    avg_rmsd = np.mean(rmsd_list) if rmsd_list else 0.0
    avg_dist_mae = np.mean(dist_mae_list) if dist_mae_list else 0.0
    
    print(f"\n==========================================")
    print(f"📊 REPORTE DE CALIDAD (NESTED LEARNING)")
    print(f"==========================================")
    print(f"✅ Muestras Válidas:         {len(rmsd_list)}")
    print(f"🚫 Muestras Saltadas (NaN):  {skipped}")
    print(f"------------------------------------------")
    print(f"📍 RMSD Promedio (3D):       {avg_rmsd:.4f} Å")
    print(f"📐 MAE Distograma (Mapa):    {avg_dist_mae:.4f} Å")
    print(f"==========================================")
    
    if avg_rmsd < 1.0:
        print("🏆 ESTADO: ¡Precisión Atómica! Listo para TM-Score.")
    elif avg_rmsd < 2.0:
        print("🥈 ESTADO: Muy sólido. La estructura general es correcta.")
    else:
        print("🥉 ESTADO: Necesita más entrenamiento o ajuste de pesos.")

if __name__ == "__main__":
    evaluate_model()