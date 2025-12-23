import torch
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence
import pandas as pd
import numpy as np
from typing import Dict, Tuple, List

# Constantes globales
PAD_TOKEN = 4 
UNK_TOKEN = 4 

class RNADataset(Dataset):
    def __init__(
        self, 
        df_path: str, 
        coords_path: str, 
        max_len: int = 512, 
        mode: str = 'train',
        normalize: bool = True
    ):
        self.max_len = max_len
        self.mode = mode
        self.normalize = normalize
        self.nt_map = {'A': 0, 'C': 1, 'G': 2, 'U': 3}
        
        try:
            raw_df = pd.read_csv(df_path)
            self.coords_dict = pd.read_pickle(coords_path)
        except Exception as e:
            raise RuntimeError(f"Error loading data files: {e}")

        available_keys = set(self.coords_dict.keys())
        self.df = raw_df[raw_df['target_id'].isin(available_keys)].reset_index(drop=True)
        
        print(f"--- [DATASET INFO] ---")
        print(f"Mode: {mode}")
        print(f"Samples: {len(self.df)}")
        
    def __len__(self) -> int:
        """Retorna el número total de muestras."""
        return len(self.df)

    def _get_base_pairing_matrix(self, tokens: torch.Tensor) -> torch.Tensor:
        """Calcula la matriz de afinidad (L, L) basada en Watson-Crick y Wobble."""
        L = len(tokens)
        matrix = torch.zeros((L, L), dtype=torch.float32)
        # A-U (0,3), G-C (2,1), G-U (2,3)
        allowed_pairs = {(0, 3), (3, 0), (2, 1), (1, 2), (2, 3), (3, 2)}
        
        for i in range(L):
            for j in range(i + 4, L):
                pair = (tokens[i].item(), tokens[j].item())
                if pair in allowed_pairs:
                    matrix[i, j] = matrix[j, i] = 1.0
        return matrix

    def _process_geometry(self, coords: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, float]:
        mask = ~torch.isnan(coords).any(dim=-1)
        if not mask.any(): return coords, torch.zeros(3), 1.0
        valid_coords = coords[mask]
        center = valid_coords.mean(dim=0)
        centered_coords = coords - center 
        scale = torch.sqrt((valid_coords - center).pow(2).sum(dim=-1).mean()) + 1e-8
        normalized_coords = centered_coords / scale if self.normalize else centered_coords
        return normalized_coords, center, scale

    def _tokenize(self, sequence: str) -> torch.Tensor:
        return torch.tensor([self.nt_map.get(nt, UNK_TOKEN) for nt in sequence], dtype=torch.long)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        try:
            row = self.df.iloc[idx]
            target_id = row['target_id']
            sequence = row['sequence']

            raw_coords = torch.tensor(self.coords_dict[target_id], dtype=torch.float32)
            raw_tokens = self._tokenize(sequence)

            common_len = min(len(raw_tokens), len(raw_coords))
            tokens = raw_tokens[:common_len]
            coords = raw_coords[:common_len]

            if common_len > self.max_len:
                start = np.random.randint(0, common_len - self.max_len) if self.mode == 'train' else 0
                tokens = tokens[start : start + self.max_len]
                coords = coords[start : start + self.max_len]

            normalized_coords, _, _ = self._process_geometry(coords)
            bp_matrix = self._get_base_pairing_matrix(tokens)

            return {
                'input_ids': tokens,
                'bp_matrix': bp_matrix,
                'labels': normalized_coords,
                'target_id': target_id
            }
        except Exception as e:
            print(f"⚠️ Error index {idx}: {e}")
            return None

def collate_fn(batch: List[Dict]) -> Dict[str, torch.Tensor]:
    batch = [item for item in batch if item is not None]
    if len(batch) == 0: return {}

    input_ids_list = [item['input_ids'] for item in batch]
    bp_matrix_list = [item['bp_matrix'] for item in batch]
    labels_list = [item['labels'] for item in batch]
    ids_list = [item['target_id'] for item in batch]

    padded_input_ids = pad_sequence(input_ids_list, batch_first=True, padding_value=PAD_TOKEN)
    padded_labels = pad_sequence(labels_list, batch_first=True, padding_value=0.0) 
    
    max_l = padded_input_ids.shape[1]
    padded_bp = torch.zeros((len(batch), max_l, max_l), dtype=torch.float32)
    for i, bp in enumerate(bp_matrix_list):
        l = bp.shape[0]
        padded_bp[i, :l, :l] = bp

    attention_mask = (padded_input_ids == PAD_TOKEN)

    return {
        'input_ids': padded_input_ids,
        'bp_matrix': padded_bp,
        'labels': padded_labels,
        'src_key_padding_mask': attention_mask,
        'target_ids': ids_list
    }