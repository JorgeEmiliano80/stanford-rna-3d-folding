import torch
import torch.nn as nn
import math
from typing import Optional, Tuple

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)

class RNABrain(nn.Module):
    def __init__(
        self, 
        vocab_size: int = 5, 
        d_model: int = 256, 
        nhead: int = 8, 
        num_layers: int = 6, 
        dim_feedforward: int = 1024,
        dropout: float = 0.1,
        activation: str = "gelu"
    ):
        super(RNABrain, self).__init__()
        self.d_model = d_model
        self.nhead = nhead
        
        # 1. Entrada: Embedding + Codificación Posicional
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoder = PositionalEncoding(d_model, dropout=dropout)

        # 2. Núcleo: Transformer Encoder con Pre-Norm
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation=activation,
            batch_first=True,
            norm_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # 3. Bio-Feature: Sesgo de atención aprendible para la bp_matrix
        self.bp_bias_scale = nn.Parameter(torch.ones(nhead))

        # 4. Normalización Global
        self.norm = nn.LayerNorm(d_model)

        # 5. COORDINATE HEAD: Predicción de coordenadas (x, y, z)
        self.coord_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 3)
        )

        # 6. DISTANCE HEAD: Predicción anidada del mapa de distancias (Distograma)
        # Toma pares de embeddings para predecir la distancia euclidiana entre ellos.
        self.dist_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
            nn.ReLU() # Garantiza distancias positivas
        )

        self._init_weights()

    def _init_weights(self):
        initrange = 0.1
        self.embedding.weight.data.uniform_(-initrange, initrange)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    m.bias.data.zero_()

    def forward(self, src: torch.Tensor, bp_matrix: torch.Tensor, src_key_padding_mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass con Multi-Tasking.
        Retorna:
            coords: Coordenadas 3D proyectadas (Batch, L, 3)
            dist_map: Mapa de distancias relativas predicho internamente (Batch, L, L)
        """
        B, L = src.size()
        
        # Procesamiento de Embeddings
        x = self.embedding(src) * math.sqrt(self.d_model)
        x = self.pos_encoder(x)

        # Aplicación del Attention Bias Bioquímico
        attn_bias = bp_matrix.unsqueeze(1).repeat(1, self.nhead, 1, 1) 
        attn_bias = attn_bias * self.bp_bias_scale.view(1, -1, 1, 1)
        attn_bias = attn_bias.view(-1, L, L)
        
        # Transformer con guía bioquímica
        latent = self.transformer(x, mask=attn_bias, src_key_padding_mask=src_key_padding_mask)
        latent = self.norm(latent)
        
        # Tarea 1: Proyección de Coordenadas Finales
        coords = self.coord_head(latent)
        
        # Tarea 2: Generación del Mapa de Distancias Anidado (Nested Representation)
        # Creamos representaciones de pares concatenando los embeddings de cada posición (i, j)
        latent_i = latent.unsqueeze(2).expand(-1, -1, L, -1) # (B, L, 1, D) -> (B, L, L, D)
        latent_j = latent.unsqueeze(1).expand(-1, L, -1, -1) # (B, 1, L, D) -> (B, L, L, D)
        pair_representation = torch.cat([latent_i, latent_j], dim=-1) # (B, L, L, 2D)
        
        dist_map = self.dist_head(pair_representation).squeeze(-1) # (B, L, L)
        
        return coords, dist_map