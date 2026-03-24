import os
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from collections import defaultdict
from torch_geometric.data import Data
from torch_geometric.nn import LGConv

class ScalableDataEngine:
    def __init__(self):
        self.num_users = 0
        self.num_items = 0
        self.total_nodes = 0
        self.user_decoder = {}
        self.item_decoder = {}
        self.train_interactions = defaultdict(list)
        self.val_interactions = defaultdict(list)
        self.test_interactions = defaultdict(list)
        self.global_interactions = defaultdict(list) 

    def generate_pyg_data(self, file_path: str, min_interactions: int = 5):
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"CRITICAL: Dataset not found at {file_path}. Halting execution.")

        print(f"Loading dataset from {file_path}...")
        df = pd.read_csv(file_path, usecols=['userId', 'movieId'], engine='c')

        user_counts = df['userId'].value_counts()
        item_counts = df['movieId'].value_counts()
        df = df[df['userId'].isin(user_counts[user_counts >= min_interactions].index)]
        df = df[df['movieId'].isin(item_counts[item_counts >= min_interactions].index)]

        df['userId'] = df['userId'].astype("category")
        df['movieId'] = df['movieId'].astype("category")
        self.user_decoder = dict(enumerate(df['userId'].cat.categories))
        self.item_decoder = dict(enumerate(df['movieId'].cat.categories))
        df['userId'] = df['userId'].cat.codes
        df['movieId'] = df['movieId'].cat.codes

        self.num_users = df['userId'].nunique()
        self.num_items = df['movieId'].nunique()
        self.total_nodes = self.num_users + self.num_items

        # 70/10/20 Stratified Per-User Split
        df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
        df['rank'] = df.groupby('userId').cumcount()
        df['total'] = df.groupby('userId')['movieId'].transform('count')
        df['ratio'] = df['rank'] / df['total']

        train_df = df[df['ratio'] < 0.70]
        val_df = df[(df['ratio'] >= 0.70) & (df['ratio'] < 0.80)]
        test_df = df[df['ratio'] >= 0.80]

        # Populate phase-specific interactions
        for _, row in train_df.iterrows(): self.train_interactions[int(row['userId'])].append(int(row['movieId']))
        for _, row in val_df.iterrows(): self.val_interactions[int(row['userId'])].append(int(row['movieId']))
        for _, row in test_df.iterrows(): self.test_interactions[int(row['userId'])].append(int(row['movieId']))

        # Populate global interactions for CSV masking
        for _, row in df.iterrows(): self.global_interactions[int(row['userId'])].append(int(row['movieId']))

        user_nodes = train_df['userId'].values
        item_nodes = train_df['movieId'].values + self.num_users
        src = np.concatenate([user_nodes, item_nodes])
        dst = np.concatenate([item_nodes, user_nodes])
        edge_index = torch.tensor(np.vstack([src, dst]), dtype=torch.long)
        x = torch.arange(self.total_nodes, dtype=torch.long)

        print(f"Split: {len(train_df)} Train | {len(val_df)} Val | {len(test_df)} Test edges")
        return Data(x=x, edge_index=edge_index)

class LightGCN_PyG(nn.Module):
    def __init__(self, num_nodes: int, embedding_dim: int = 64, n_layers: int = 3):
        super().__init__()
        self.num_nodes = num_nodes
        self.n_layers = n_layers
        self.embedding = nn.Embedding(num_nodes, embedding_dim)
        nn.init.normal_(self.embedding.weight, std=0.1)
        self.convs = nn.ModuleList([LGConv() for _ in range(n_layers)])

    def forward(self, edge_index: torch.Tensor, edge_weight: torch.Tensor = None) -> torch.Tensor:
        x = self.embedding.weight
        all_embeddings = [x]
        for conv in self.convs:
            x = conv(x, edge_index, edge_weight=edge_weight)
            all_embeddings.append(x)
        return torch.stack(all_embeddings, dim=1).mean(dim=1)

class PyG_CounterfactualGenerator(nn.Module):
    def __init__(self, emb_dim=64):
        super().__init__()
        # Deeper MLP to handle the complexity of discrete routing
        self.mlp = nn.Sequential(
            nn.Linear(emb_dim * 4, 128),
            nn.LayerNorm(128),
            nn.LeakyReLU(),
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.LeakyReLU(),
            nn.Linear(64, 2)  # Output: [Logit_Drop (0), Logit_Keep (1)]
        )

    def forward(self, u, i_t, i_c, history):
        u_exp = u.expand(history.size(0), -1)
        i_t_exp = i_t.expand(history.size(0), -1)
        i_c_exp = i_c.expand(history.size(0), -1)
        
        x = torch.cat([u_exp, i_t_exp, i_c_exp, history], dim=1)
        return self.mlp(x) # Returns raw logits [E, 2]
