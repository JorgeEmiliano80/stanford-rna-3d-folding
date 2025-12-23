import numpy as np
from Bio.PDB.MMCIFParser import MMCIFParser
import warnings
import os

class RNAStructureParser:
    """
    Clase profesional para extraer coordenadas de backbone de archivos CIF/PDB.
    Utiliza BioPython para robustez y manejo de errores cristalográficos.
    """
    def __init__(self, quiet: bool = True):
        # QUIET=True silencia warnings irrelevantes de BioPython sobre headers
        self.parser = MMCIFParser(QUIET=quiet)
        
    def get_coordinates(self, cif_path: str, chain_id: str = None) -> np.ndarray:
        """
        Extrae las coordenadas (N, 3) de los átomos C1' (o P si C1' falta) de la cadena de ARN.
        
        Args:
            cif_path: Ruta al archivo .cif
            chain_id: (Opcional) ID de la cadena. Si es None, busca la primera válida.
            
        Returns:
            Numpy array (L, 3) con las coordenadas (x, y, z).
            Retorna None si el archivo está corrupto o vacío.
        """
        if not os.path.exists(cif_path):
            return None

        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                structure = self.parser.get_structure('RNA', cif_path)

            # Lógica de selección de cadena
            model = structure[0]
            target_chain = None
            
            if chain_id and chain_id in model:
                target_chain = model[chain_id]
            else:
                # Heurística: Tomar la primera cadena que sea suficientemente larga
                for chain in model:
                    if len(chain) > 0:
                        target_chain = chain
                        break
            
            if target_chain is None:
                return None

            coords = []
            
            # Extracción de átomos
            for residue in target_chain:
                # Ignorar HOH (agua) y residuos no estándar si es necesario
                if residue.id[0] != ' ':
                    continue
                
                # Prioridad: C1' (Backbone azúcar) -> P (Fosfato) -> NaN
                if "C1'" in residue:
                    vec = residue["C1'"].get_vector()
                    coords.append([vec[0], vec[1], vec[2]])
                elif "P" in residue:
                    vec = residue["P"].get_vector()
                    coords.append([vec[0], vec[1], vec[2]])
                else:
                    coords.append([np.nan, np.nan, np.nan])

            return np.array(coords, dtype=np.float32)

        except Exception as e:
            # En producción, usaríamos logging.error aquí
            print(f"⚠️ Error parsing {os.path.basename(cif_path)}: {e}")
            return None