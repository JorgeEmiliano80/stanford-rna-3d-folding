import torch
import torch.nn as nn

class BioseqLoss(nn.Module):
    """
    Función de pérdida para Nested Learning.
    Calcula tres errores simultáneos para guiar el plegamiento:
    1. Geométrica (Diferencia de distancias calculadas desde las coords 3D).
    2. Coordenadas (Alineación directa suave).
    3. Auxiliar (Error de la predicción interna del Distance Head).
    """
    def __init__(self, dist_weight=1.0, coord_weight=0.1, aux_weight=0.5):
        super().__init__()
        self.dist_weight = dist_weight
        self.coord_weight = coord_weight
        self.aux_weight = aux_weight  
        self.mse = nn.MSELoss(reduction='none')

    def calc_distance_matrix(self, coords):
        """
        Calcula la matriz de distancias euclidianas (Batch, L, L) a partir de coordenadas.
        """
        # Expresión: ||x - y||^2 = ||x||^2 + ||y||^2 - 2<x, y>
        r = (coords ** 2).sum(dim=2, keepdim=True) # (B, L, 1)
        
        # Producto escalar cruzado
        inner = torch.matmul(coords, coords.transpose(1, 2))
        
        # Matriz de distancias cuadradas
        dist_sq = r + r.transpose(1, 2) - 2 * inner
        
        # Clamp para evitar gradientes infinitos en distancias de cero
        dist_sq = torch.clamp(dist_sq, min=1e-6)
        return torch.sqrt(dist_sq)

    def forward(self, pred_coords, pred_dist_map, true_coords, mask):
        """
        Args:
            pred_coords: (B, L, 3) - Salida del Coordinate Head.
            pred_dist_map: (B, L, L) - Salida del Distance Head (Nested).
            true_coords: (B, L, 3) - Etiquetas reales del dataset.
            mask: (B, L) - Máscara de padding (True donde es padding).
        """

        # valid_mask (B, L) y pair_mask (B, L, L)
        valid_mask = (~mask).float() 
        pair_mask = torch.matmul(valid_mask.unsqueeze(2), valid_mask.unsqueeze(1))
        
        # 2. Obtener matriz de distancias REAL de los datos objetivo
        true_dists = self.calc_distance_matrix(true_coords)

        # Se calcula sobre las distancias derivadas de las coordenadas predichas
        actual_pred_dists = self.calc_distance_matrix(pred_coords)
        geom_dist_err = self.mse(actual_pred_dists, true_dists)
        loss_geom = (geom_dist_err * pair_mask).sum() / (pair_mask.sum() + 1e-8)

        # Ayuda a estabilizar la orientación general
        coord_mask = valid_mask.unsqueeze(-1)
        coord_err = self.mse(pred_coords, true_coords)
        loss_coord = (coord_err * coord_mask).sum() / (coord_mask.sum() + 1e-8)

        # Evalúa directamente la capacidad del modelo para "imaginar" las distancias
        aux_err = self.mse(pred_dist_map, true_dists)
        loss_aux = (aux_err * pair_mask).sum() / (pair_mask.sum() + 1e-8)

        # El modelo optimiza las tres señales al mismo tiempo
        total_loss = (self.dist_weight * loss_geom) + \
                     (self.coord_weight * loss_coord) + \
                     (self.aux_weight * loss_aux)
        
        return total_loss