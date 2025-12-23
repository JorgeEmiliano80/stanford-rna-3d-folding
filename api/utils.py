import torch 
import numpy as np 

def create_pdb_string(sequence, coordinates):
  """
  Convierte secuencia y coordenadas en un string formato PDB
  """
  pdb_lines = []
  for i, (res_name, coord) in enumerate(zip(sequence, coordinates)):
    # Formato estandar PDB para atomos (simplificado para C3')
    line = f"ATOM  {i+1:5d}  C3' {res_name:>3s} A{i+1:4d}    " \
               f"{coord[0]:8.3f}{coord[1]:8.3f}{coord[2]:8.3f}" \
               f"  1.00  0.00           C"
    pdb_lines.append(line)
  pdb_lines.append("END")
  return "\n".join(pdb_lines)

def get_base_pairing_matrix(sequence):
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