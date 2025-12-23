import torch
import torch.nn as nn 
import torch.optim as optim
from torch.utils.data import DataLoader
import os
import yaml
from tqdm import tqdm
import pandas as pd 

# Importaciones locales
from src.dataset import RNADataset, collate_fn
from src.model import RNABrain
from src.loss import BioseqLoss

def get_device():
    print("ℹ️ Modo Refinamiento: Usando CPU (Alta Precisión).")
    return torch.device("cpu")

def train_refine():
    with open('config.yaml', 'r') as file:
        config = yaml.safe_load(file)

    device = get_device()
    
    # 1. Configuración de Refinamiento
    FINE_TUNE_EPOCHS = 50
    FINE_TUNE_LR = 5e-5 
    BATCH_SIZE = config['model_params']['batch_size']
    
    print(f"--- 💎 Iniciando REFINAMIENTO (Fine-Tuning) ---")
    print(f"🎯 Epochs: {FINE_TUNE_EPOCHS} | LR: {FINE_TUNE_LR}")

    # 2. Cargar Datos
    raw_path = config['paths']['raw_data']
    train_ds = RNADataset(
        df_path=os.path.join(raw_path, "train_sequences.csv"),
        coords_path=os.path.join(config['paths']['processed_data'], "train_coords.pkl"),
        max_len=config['data_params']['max_len'],
        mode='train'
    )
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn, drop_last=True)

    # 3. Cargar el Modelo Pre-entrenado
    model = RNABrain(d_model=256, num_layers=6, dropout=0.05).to(device) 
    
    model_path = os.path.join(config['paths']['models'], "rna_brain_nested.pt")
    if os.path.exists(model_path):
        print(f"✅ Cargando pesos previos: {model_path}")
        model.load_state_dict(torch.load(model_path, map_location=device))
    else:
        raise FileNotFoundError("❌ No se encontró el modelo nested para refinar.")

    # 4. Loss Más Estricta (Geometría > Distograma)
    criterion = BioseqLoss(dist_weight=2.0, coord_weight=1.0, aux_weight=0.5).to(device)
    
    # Optimizer sin OneCycle, LR constante y bajo
    optimizer = optim.AdamW(model.parameters(), lr=FINE_TUNE_LR, weight_decay=1e-3)
    
    # Scheduler: Reduce LR si se estanca (Plateau)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5, verbose=True)

    history = {'epoch': [], 'loss': [], 'lr': []}
    best_loss = float('inf')
    
    # 5. Bucle de Refinamiento
    for epoch in range(FINE_TUNE_EPOCHS):
        model.train()
        total_loss = 0
        batches = 0
        
        progress_bar = tqdm(train_loader, desc=f"Refine {epoch+1}/{FINE_TUNE_EPOCHS}", unit="batch")
        
        for batch in progress_bar:
            inputs = batch['input_ids'].to(device)
            bp_matrix = batch['bp_matrix'].to(device)
            labels = batch['labels'].to(device)
            mask = batch['src_key_padding_mask'].to(device)

            optimizer.zero_grad()
            
            # Forward
            pred_coords, pred_dist_map = model(inputs, bp_matrix=bp_matrix, src_key_padding_mask=mask)
            
            # Loss Estricta
            loss = criterion(pred_coords, pred_dist_map, labels, mask)
            
            if torch.isnan(loss): continue

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5) 
            optimizer.step()

            total_loss += loss.item()
            batches += 1
            progress_bar.set_postfix(loss=f"{loss.item():.4f}", lr=f"{optimizer.param_groups[0]['lr']:.2e}")

        avg_loss = total_loss / batches if batches > 0 else float('inf')
        
        # Step del Scheduler basado en la Loss promedio
        scheduler.step(avg_loss)

        # Guardado (Solo si mejora)
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), os.path.join(config['paths']['models'], "rna_brain_refined.pt"))
            print(f"   💎 Modelo Refinado Guardado (Loss: {best_loss:.4f})")
        
        history['epoch'].append(epoch + 1)
        history['loss'].append(avg_loss)
        history['lr'].append(optimizer.param_groups[0]['lr'])
        pd.DataFrame(history).to_csv("refinement_log.csv", index=False)

    print(f"--- Refinamiento completado. Mejor Loss: {best_loss:.4f} ---")

if __name__ == "__main__":
    train_refine()