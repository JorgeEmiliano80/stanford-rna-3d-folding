import torch
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import numpy as np
import yaml
import os
from src.model import RNABrain

def get_base_pairing_matrix(sequence):
    """Genera la matriz bioquímica necesaria para el forward pass."""
    nt_map = {'A': 0, 'C': 1, 'G': 2, 'U': 3}
    tokens = [nt_map.get(base, 4) for base in sequence]
    L = len(tokens)
    matrix = torch.zeros((1, L, L), dtype=torch.float32)
    allowed_pairs = {(0, 3), (3, 0), (2, 1), (1, 2), (2, 3), (3, 2)}
    
    for i in range(L):
        for j in range(i + 4, L):
            pair = (tokens[i], tokens[j])
            if pair in allowed_pairs:
                matrix[0, i, j] = matrix[0, j, i] = 1.0
    return matrix

def visualize_nested_prediction():
    with open('config.yaml', 'r') as file:
        config = yaml.safe_load(file)

    device = torch.device("cpu")
    
    # 1. Cargar el modelo Nested
    model = RNABrain(d_model=256, num_layers=6).to(device)
    # Usamos el nombre del nuevo modelo guardado por train.py
    model_path = os.path.join(config['paths']['models'], "rna_brain_refined.pt")
    
    if not os.path.exists(model_path):
        print(f"⚠️ No se encontró {model_path}. Intentando con rna_brain_best.pt...")
        model_path = os.path.join(config['paths']['models'], "rna_brain_best.pt")

    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # 2. Secuencia de prueba (Hairpin Loop diseñado)
    test_seq = "GGGCUUUAAAAACCC" 
    nt_map = {'A': 0, 'C': 1, 'G': 2, 'U': 3}
    input_ids = torch.tensor([[nt_map.get(base, 4) for base in test_seq]], dtype=torch.long).to(device)
    bp_matrix = get_base_pairing_matrix(test_seq).to(device)

    # 3. Inferencia Multi-Tarea
    with torch.no_grad():
        # El modelo ahora retorna dos tensores
        pred_coords, pred_dist_map = model(input_ids, bp_matrix=bp_matrix)
        
        coords = pred_coords.squeeze(0).cpu().numpy()
        dist_map = pred_dist_map.squeeze(0).cpu().numpy()

    # 4. Graficar Resultados
    fig = plt.figure(figsize=(15, 6))

    # --- Subplot 1: Estructura 3D ---
    ax1 = fig.add_subplot(121, projection='3d')
    x, y, z = coords[:, 0], coords[:, 1], coords[:, 2]
    
    ax1.plot(x, y, z, color='blue', alpha=0.5, linewidth=2, label="Backbone")
    scatter = ax1.scatter(x, y, z, c=np.arange(len(x)), cmap='viridis', s=80)
    ax1.scatter(x[0], y[0], z[0], color='green', s=150, label="5' (Inicio)")
    ax1.scatter(x[-1], y[-1], z[-1], color='red', s=150, label="3' (Fin)")
    ax1.set_title(f"Predicción 3D (Nested)\n{test_seq}")
    ax1.legend()

    # --- Subplot 2: Mapa de Distancias Predicho (Distograma) ---
    ax2 = fig.add_subplot(122)
    im = ax2.imshow(dist_map, cmap='magma_r')
    plt.colorbar(im, ax=ax2, label="Distancia Predicha (Å)")
    ax2.set_title("Mapa de Distancias Interno (Task Auxiliar)")
    ax2.set_xlabel("Índice Nucleótido")
    ax2.set_ylabel("Índice Nucleótido")

    plt.tight_layout()
    plt.show()
    
    print("✅ Visualización Multi-Tarea completada.")

if __name__ == "__main__":
    visualize_nested_prediction()