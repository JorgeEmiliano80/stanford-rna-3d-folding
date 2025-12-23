import pandas as pd
import os
import yaml
from tqdm import tqdm
from src.parser import RNAStructureParser

def run_preprocessing():
    print("--- ⚙️ Iniciando Pipeline ETL (Versión Corregida) ---")
    try:
        with open('config.yaml', 'r') as file:
            config = yaml.safe_load(file)
    except FileNotFoundError:
        print("❌ Error: No se encuentra config.yaml")
        return

    # Rutas
    raw_dir = config['paths']['raw_data']
    cif_dir = os.path.join(raw_dir, "cif")
    out_dir = config['paths']['processed_data']
    os.makedirs(out_dir, exist_ok=True)
    
    # Cargar CSV
    csv_path = os.path.join(raw_dir, "train_sequences.csv")
    if not os.path.exists(csv_path):
        print(f"❌ Error: Falta {csv_path}")
        return

    df = pd.read_csv(csv_path)
    print(f"📂 CSV cargado: {len(df)} muestras.")

    # Inicializar Parser
    parser = RNAStructureParser()
    coords_dict = {}
    succes_count = 0
    missing_files = 0
    
    print(f"🔍 Procesando estructuras...")
    
    for idx, row in tqdm(df.iterrows(), total=len(df)):
        raw_id = row['target_id'] # Ej: "1SCL_A"
        
        # --- LÓGICA DE CORRECCIÓN ---
        # Separar PDB ID de Chain ID (ej: 1SCL_A -> pdb:1scl, chain:A)
        if '_' in raw_id:
            pdb_id, chain_id = raw_id.split('_')
        else:
            pdb_id, chain_id = raw_id, None # Caso raro sin cadena
            
        # Convertir a minúsculas para coincidir con el sistema de archivos (ej: 1scl.cif)
        filename = f"{pdb_id.lower()}.cif"
        cif_path = os.path.join(cif_dir, filename)
        
        # ----------------------------

        if not os.path.exists(cif_path):
            missing_files += 1
            # Debug solo para los primeros fallos
            if missing_files < 3:
                print(f"\n⚠️ Archivo no encontrado: {filename} (Buscado para ID: {raw_id})")
            continue
        
        # Pasamos el chain_id al parser para que extraiga solo la cadena correcta
        coords = parser.get_coordinates(cif_path, chain_id=chain_id)
        
        if coords is not None and len(coords) > 0:
            coords_dict[raw_id] = coords # Usamos el ID original del CSV como clave
            succes_count += 1
        
    # Guardar
    out_file = os.path.join(out_dir, "train_coords.pkl")
    print(f"\n📊 Resumen:")
    print(f"   ✅ Procesados correctamente: {succes_count}")
    print(f"   ❌ Archivos no encontrados: {missing_files}")
    
    if succes_count > 0:
        pd.to_pickle(coords_dict, out_file)
        print(f"💾 Archivo guardado en: {out_file}")
        print("🚀 ¡Listo para entrenar!")
    else:
        print("⚠️ Seguimos con 0 archivos. Verifica si los PDBs en la carpeta coinciden con el CSV.")

if __name__ == "__main__":
    run_preprocessing()