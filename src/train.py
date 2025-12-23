import torch
import torch.nn as nn 
import torch.optim as optim
from torch.utils.data import DataLoader
import os
import yaml
import time
from tqdm import tqdm
import pandas as pd 
import matplotlib.pyplot as plt

# Importaciones de tus módulos locales
from src.dataset import RNADataset, collate_fn
from src.model import RNABrain
from src.loss import BioseqLoss

def get_device():
    # Mantenemos CPU por estabilidad en Mac como venías trabajando
    print("ℹ️ Modo Estabilidad: Usando CPU (Más lento, pero sin errores matemáticos).")
    return torch.device("cpu")

def plot_history(history, save_path="loss_curve_nested.png"):
    plt.figure(figsize=(10, 6))
    plt.plot(history['epoch'], history['train_loss'], label='Train Loss (Total)', marker='o')
    
    val_epochs = [e for e, v in zip(history['epoch'], history['val_loss']) if v is not None]
    val_values = [v for v in history['val_loss'] if v is not None]
    
    if len(val_values) > 0:
        plt.plot(val_epochs, val_values, label='Val Loss', marker='x', linestyle='--', color='orange')
    
    plt.title('Dinámica de Aprendizaje: RNA 3D Nested Folding')
    plt.xlabel('Épocas')
    plt.ylabel('Loss')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend()
    plt.savefig(save_path)
    print(f"📈 Gráfico guardado en: {save_path}")
    plt.close()

def train_loop():
    # 1. Configuración inicial
    with open('config.yaml', 'r') as file:
        config = yaml.safe_load(file)

    device = get_device()
    NUM_WORKERS = 0 

    # Parámetros de batch y acumulación
    eff_batch_size = 32
    actual_batch_size = config['model_params']['batch_size']
    accumulation_steps = max(1, eff_batch_size // actual_batch_size)
    
    print(f"--- 🧠 Iniciando Entrenamiento NESTED (Multi-Task) ---")
    print(f"🔥 Batch efectivo: {actual_batch_size * accumulation_steps}")

    # 2. Rutas
    raw_path = config['paths']['raw_data']
    processed_path = config['paths']['processed_data']
    train_coords_file = os.path.join(processed_path, "train_coords.pkl")

    # 3. Datasets y Loaders
    train_ds = RNADataset(
        df_path=os.path.join(raw_path, "train_sequences.csv"),
        coords_path=train_coords_file,
        max_len=config['data_params']['max_len'],
        mode='train'
    )
    
    train_loader = DataLoader(
        train_ds, batch_size=actual_batch_size, shuffle=True,
        collate_fn=collate_fn, num_workers=NUM_WORKERS, drop_last=True 
    )

    val_loader = None
    val_seq_file = os.path.join(raw_path, "validation_sequences.csv")
    if os.path.exists(val_seq_file):
        try:
            val_ds = RNADataset(df_path=val_seq_file, coords_path=train_coords_file, max_len=config['data_params']['max_len'], mode='eval')
            if len(val_ds) > 0:
                val_loader = DataLoader(val_ds, batch_size=actual_batch_size, collate_fn=collate_fn, num_workers=NUM_WORKERS)
                print(f"✅ Validación cargada: {len(val_ds)} muestras.")
        except: pass

    # 4. Inicialización del Modelo y Pérdida
    model = RNABrain(d_model=256, num_layers=6, dropout=0.1).to(device)
    
    # Pesos balanceados para Nested Learning
    criterion = BioseqLoss(dist_weight=1.0, coord_weight=0.5, aux_weight=0.8).to(device)
    
    optimizer = optim.AdamW(model.parameters(), lr=config['model_params']['learning_rate'], weight_decay=1e-4)

    # 5. Scheduler
    epochs = config['model_params']['epochs']
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=config['model_params']['learning_rate'], 
        steps_per_epoch=len(train_loader) // accumulation_steps, 
        epochs=epochs, pct_start=0.1 
    )

    history = {'epoch': [], 'train_loss': [], 'val_loss': [], 'lr': []}
    best_loss = float('inf')
    
    # 6. Bucle de Entrenamiento
    for epoch in range(epochs):
        model.train()
        total_loss, batches_procesados = 0, 0
        optimizer.zero_grad()
        
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}", unit="batch")
        
        for i, batch in enumerate(progress_bar):
            inputs = batch['input_ids'].to(device)
            bp_matrix = batch['bp_matrix'].to(device)
            labels = batch['labels'].to(device)
            mask = batch['src_key_padding_mask'].to(device)

            # --- SALIDA MULTI-TAREA ---
            # El modelo ahora retorna coordenadas Y el mapa de distancias interno
            pred_coords, pred_dist_map = model(inputs, bp_matrix=bp_matrix, src_key_padding_mask=mask)
            
            # --- PÉRDIDA NESTED ---
            loss = criterion(pred_coords, pred_dist_map, labels, mask)
            
            if torch.isnan(loss): continue

            loss = loss / accumulation_steps
            loss.backward()

            if (i + 1) % accumulation_steps == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step() 
                optimizer.zero_grad()

            total_loss += loss.item() * accumulation_steps
            batches_procesados += 1
            current_lr = optimizer.param_groups[0]['lr']
            progress_bar.set_postfix(loss=f"{loss.item() * accumulation_steps:.4f}", lr=f"{current_lr:.1e}")

        avg_train_loss = total_loss / batches_procesados if batches_procesados > 0 else float('inf')
        
        # 7. Validación
        avg_val_loss = None
        if val_loader:
            model.eval()
            val_loss, val_count = 0, 0
            with torch.no_grad():
                for batch in val_loader:
                    v_inputs = batch['input_ids'].to(device)
                    v_bp = batch['bp_matrix'].to(device)
                    v_labels = batch['labels'].to(device)
                    v_mask = batch['src_key_padding_mask'].to(device)
                    
                    v_coords, v_dists = model(v_inputs, bp_matrix=v_bp, src_key_padding_mask=v_mask)
                    val_loss += criterion(v_coords, v_dists, v_labels, v_mask).item()
                    val_count += 1
            avg_val_loss = val_loss / val_count if val_count > 0 else None

        # 8. Guardado y Logging
        history['epoch'].append(epoch + 1); history['train_loss'].append(avg_train_loss)
        history['val_loss'].append(avg_val_loss); history['lr'].append(current_lr)
        pd.DataFrame(history).to_csv("training_log_nested.csv", index=False)
        
        metric = avg_val_loss if avg_val_loss is not None else avg_train_loss
        if metric < best_loss:
            best_loss = metric
            torch.save(model.state_dict(), os.path.join(config['paths']['models'], "rna_brain_nested.pt"))
            print(f"   ⭐ ¡Nuevo récord Nested Loss: {best_loss:.4f}!")

    plot_history(history)
    print(f"--- Fin. Mejor Loss Nested: {best_loss:.4f} ---")

if __name__ == "__main__":
    train_loop()