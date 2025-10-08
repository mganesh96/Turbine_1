import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional
import math

class PhysicsInformedEmbedding(nn.Module):
    """
    Physics-informed embedding layer that incorporates power curve constraints.
    """
    def __init__(self, wrf_dim: int, power_curve_dim: int, hidden_dim: int):
        super().__init__()
        
        self.wrf_embedding = nn.Sequential(
            nn.Linear(wrf_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
        
        self.power_curve_embedding = nn.Sequential(
            nn.Linear(power_curve_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.ReLU()
        )
        
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim + hidden_dim // 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU()
        )
    
    def forward(self, wrf_features: torch.Tensor, power_curve_features: torch.Tensor) -> torch.Tensor:
        """
        Combine WRF and power curve features with physics constraints.
        """
        wrf_emb = self.wrf_embedding(wrf_features)
        pc_emb = self.power_curve_embedding(power_curve_features)
        
        combined = torch.cat([wrf_emb, pc_emb], dim=-1)
        fused = self.fusion(combined)
        
        return fused


class TemporalEncoder(nn.Module):
    """
    LSTM-based temporal encoder for time series modeling.
    """
    def __init__(self, input_dim: int, hidden_dim: int, num_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=False
        )
        
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=4,
            dropout=dropout,
            batch_first=True
        )
        
        self.layer_norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [batch_size, sequence_length, input_dim]
        returns: [batch_size, hidden_dim]
        """
        lstm_out, (h_n, c_n) = self.lstm(x)
        
        attn_out, _ = self.attention(lstm_out, lstm_out, lstm_out)
        
        output = self.layer_norm(lstm_out + attn_out)
        
        final_output = output[:, -1, :]
        
        return final_output


class GraphAttentionLayer(nn.Module):
    """
    Graph Attention Layer for spatial modeling.
    """
    def __init__(self, in_features: int, out_features: int, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.num_heads = num_heads
        self.out_features = out_features
        self.head_dim = out_features // num_heads
        
        self.W = nn.Linear(in_features, out_features)
        self.a = nn.Parameter(torch.zeros(size=(2 * self.head_dim, 1)))
        
        self.leakyrelu = nn.LeakyReLU(0.2)
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(out_features)
        
        nn.init.xavier_uniform_(self.a.data, gain=1.414)
    
    def forward(self, x: torch.Tensor, adj_matrix: torch.Tensor) -> torch.Tensor:
        """
        x: [num_nodes, in_features]
        adj_matrix: [num_nodes, num_nodes]
        returns: [num_nodes, out_features]
        """
        h = self.W(x)
        num_nodes = h.size(0)
        
        h_repeated_in_chunks = h.repeat_interleave(num_nodes, dim=0)
        h_repeated_alternating = h.repeat(num_nodes, 1)
        
        all_combinations = torch.cat([h_repeated_in_chunks, h_repeated_alternating], dim=1)
        all_combinations = all_combinations.view(num_nodes, num_nodes, 2 * self.head_dim)
        
        e = self.leakyrelu(torch.matmul(all_combinations, self.a).squeeze(2))
        
        zero_vec = -9e15 * torch.ones_like(e)
        attention = torch.where(adj_matrix > 0, e, zero_vec)
        attention = F.softmax(attention, dim=1)
        attention = self.dropout(attention)
        
        h_prime = torch.matmul(attention, h)
        
        return self.layer_norm(h_prime + h)


class SpatialGraphNetwork(nn.Module):
    """
    Spatial Graph Neural Network with multiple GAT layers.
    """
    def __init__(self, input_dim: int, hidden_dim: int, num_layers: int = 3, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        
        self.gat_layers = nn.ModuleList()
        
        self.gat_layers.append(GraphAttentionLayer(input_dim, hidden_dim, num_heads, dropout))
        
        for _ in range(num_layers - 1):
            self.gat_layers.append(GraphAttentionLayer(hidden_dim, hidden_dim, num_heads, dropout))
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor, adj_matrix: torch.Tensor) -> torch.Tensor:
        """
        x: [num_nodes, input_dim]
        adj_matrix: [num_nodes, num_nodes]
        returns: [num_nodes, hidden_dim]
        """
        for gat_layer in self.gat_layers:
            x = gat_layer(x, adj_matrix)
            x = self.dropout(x)
        
        return x


class PhysicsInformedTurbineGNN(nn.Module):
    """
    Complete Physics-Informed GNN for Windfarm Power Forecasting.
    
    Architecture Flow:
    1. Physics-Informed Embedding (WRF + Power Curve)
    2. Temporal Encoder (LSTM with attention)
    3. Spatial Graph Network (GAT layers)
    4. Output Layer (with physics constraints)
    """
    def __init__(self, 
                 wrf_feature_dim: int,
                 turbine_feature_dim: int,
                 power_curve_feature_dim: int = 1,
                 scada_feature_dim: Optional[int] = None,
                 hidden_dim: int = 128,
                 lstm_hidden_dim: int = 64,
                 num_lstm_layers: int = 2,
                 num_gnn_layers: int = 3,
                 num_attention_heads: int = 4,
                 sequence_length: int = 6,
                 dropout: float = 0.1):
        super().__init__()
        
        self.wrf_feature_dim = wrf_feature_dim
        self.sequence_length = sequence_length
        self.scada_feature_dim = scada_feature_dim
        
        self.physics_embedding = PhysicsInformedEmbedding(
            wrf_dim=wrf_feature_dim,
            power_curve_dim=power_curve_feature_dim,
            hidden_dim=hidden_dim
        )
        
        self.temporal_encoder = TemporalEncoder(
            input_dim=hidden_dim,
            hidden_dim=lstm_hidden_dim,
            num_layers=num_lstm_layers,
            dropout=dropout
        )
        
        self.turbine_encoder = nn.Sequential(
            nn.Linear(turbine_feature_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        graph_input_dim = lstm_hidden_dim + hidden_dim // 2
        
        if scada_feature_dim is not None:
            self.scada_encoder = nn.Sequential(
                nn.Linear(scada_feature_dim, hidden_dim // 4),
                nn.LayerNorm(hidden_dim // 4),
                nn.ReLU()
            )
            graph_input_dim += hidden_dim // 4
        else:
            self.scada_encoder = None
        
        self.spatial_gnn = SpatialGraphNetwork(
            input_dim=graph_input_dim,
            hidden_dim=hidden_dim,
            num_layers=num_gnn_layers,
            num_heads=num_attention_heads,
            dropout=dropout
        )
        
        self.output_layer = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1)
        )
        
        self.power_curve_constraint = nn.Sequential(
            nn.Linear(1, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )
    
    def create_adjacency_matrix(self, edge_index: torch.Tensor, num_nodes: int) -> torch.Tensor:
        """
        Create adjacency matrix from edge index.
        """
        adj_matrix = torch.zeros(num_nodes, num_nodes, device=edge_index.device)
        
        if edge_index.numel() > 0:
            row, col = edge_index
            adj_matrix[row, col] = 1.0
        
        adj_matrix = adj_matrix + torch.eye(num_nodes, device=edge_index.device)
        
        return adj_matrix
    
    def forward(self, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.
        
        batch keys:
        - wrf_features: [batch_size, sequence_length, wrf_feature_dim]
        - power_curve_features: [batch_size, sequence_length, 1]
        - turbine_features: [num_turbines, turbine_feature_dim]
        - edge_index: [2, num_edges]
        - scada_features (optional): [batch_size, sequence_length, scada_feature_dim]
        """
        wrf_seq = batch['wrf_features']
        pc_seq = batch['power_curve_features']
        turbine_feat = batch['turbine_features']
        edge_index = batch['edge_index']
        
        batch_size, seq_len, _ = wrf_seq.shape
        num_turbines = turbine_feat.shape[0]
        
        physics_emb_list = []
        for t in range(seq_len):
            wrf_t = wrf_seq[:, t, :]
            pc_t = pc_seq[:, t, :]
            physics_emb = self.physics_embedding(wrf_t, pc_t)
            physics_emb_list.append(physics_emb.unsqueeze(1))
        
        physics_emb_seq = torch.cat(physics_emb_list, dim=1)
        
        temporal_feat = self.temporal_encoder(physics_emb_seq)
        
        turbine_emb = self.turbine_encoder(turbine_feat)
        
        temporal_feat_expanded = temporal_feat.unsqueeze(1).expand(-1, num_turbines, -1)
        turbine_emb_expanded = turbine_emb.unsqueeze(0).expand(batch_size, -1, -1)
        
        node_features = torch.cat([temporal_feat_expanded, turbine_emb_expanded], dim=-1)
        
        if self.scada_encoder is not None and 'scada_features' in batch:
            scada_seq = batch['scada_features']
            scada_avg = scada_seq.mean(dim=1)
            scada_emb = self.scada_encoder(scada_avg)
            scada_emb_expanded = scada_emb.unsqueeze(1).expand(-1, num_turbines, -1)
            node_features = torch.cat([node_features, scada_emb_expanded], dim=-1)
        
        adj_matrix = self.create_adjacency_matrix(edge_index, num_turbines)
        
        graph_outputs = []
        for b in range(batch_size):
            node_feat_b = node_features[b]
            graph_out_b = self.spatial_gnn(node_feat_b, adj_matrix)
            graph_outputs.append(graph_out_b)
        
        graph_output = torch.stack(graph_outputs, dim=0)
        
        turbine_power = self.output_layer(graph_output)
        
        windfarm_power = turbine_power.sum(dim=1)
        
        wind_speed = wrf_seq[:, -1, 0:1]
        power_constraint = self.power_curve_constraint(wind_speed)
        
        windfarm_power = F.relu(windfarm_power)
        
        return windfarm_power, power_constraint
    
    def compute_physics_loss(self, predicted_power: torch.Tensor, 
                            power_constraint: torch.Tensor,
                            wind_speed: torch.Tensor) -> torch.Tensor:
        """
        Compute physics-based regularization loss.
        """
        cut_in_speed = 3.0
        cut_out_speed = 25.0
        
        below_cut_in = (wind_speed < cut_in_speed).float()
        above_cut_out = (wind_speed > cut_out_speed).float()
        
        physics_loss = (
            F.mse_loss(predicted_power * below_cut_in, torch.zeros_like(predicted_power) * below_cut_in) +
            F.mse_loss(predicted_power * above_cut_out, torch.zeros_like(predicted_power) * above_cut_out) +
            0.1 * F.mse_loss(predicted_power, power_constraint.squeeze())
        )
        
        return physics_loss
