import torch
from torch_geometric.utils import negative_sampling, train_test_split_edges
from torch_geometric.nn import GCNConv
import argparse
import random
import numpy as np
import torch
from torch_geometric.data import Data
from matplotlib import pyplot as plt
# from sklearn.manifold import TSNE
from torch_geometric.datasets import Planetoid
import torch_geometric.transforms as T
from torch_geometric.nn import GCNConv, GATConv, SAGEConv, ChebConv, TransformerConv
import torch.optim as optim
import torch.nn.functional as F
import pandas as pd
from ours import *
import pandas as pd
import torch
from torch_geometric.data import Data
from torch_geometric.utils import train_test_split_edges

import torch
import numpy as np
import random
import os

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # if multi-GPU
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)

# 设置种子
set_seed(42)
# 命令行参数

def parse_arguments():
    parser = argparse.ArgumentParser(description='Base-Graph Neural Network')
    parser.add_argument('--dataset', choices=['Cora', 'Citeseer', 'Pubmed'], default='Cora',
                        help="Dataset selection")
    parser.add_argument('--hidden_dim', type=int, default=32, help='Hidden layer dimension')
    parser.add_argument('--dropout_rate', type=float, default=0.3, help='Dropout rate')
    parser.add_argument('--model', choices=['GCN', 'GAT', 'SAGE', 'ChebNet', 'TransformerConv''VGAE'], default='GCN',
                        help="Model selection")
    parser.add_argument('--lr', default=0.01, help="Learning Rate selection")
    parser.add_argument('--wd', default=5e-4, help="weight_decay selection")
    parser.add_argument('--epochs', default=199 , help="train epochs selection")
    parser.add_argument('--tsne_drawing', choices=[True, False], default=False,
                        help="Whether to use tsne drawing")
    parser.add_argument('--tsne_colors', default=['#ffc0cb', '#bada55', '#008080', '#420420', '#7fe5f0', '#065535', '#ffd700'], help="colors")
    return parser.parse_args()
#定义模型
class GCNEncoder(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super(GCNEncoder, self).__init__()
        self.conv2= SAGEConv(in_channels, out_channels)


    def forward(self, x, edge_index):
        x = self.conv2(x, edge_index).relu()

        return x

#

def load_custom_dataset(edge_file, feature_file):
    edge_df = pd.read_csv(edge_file, sep=',', header=0)
    edge_df = edge_df.iloc[:, :2]
    edge_df.columns = ['Gene1', 'Gene2']

    edge_df = edge_df.dropna()
    edge_df['Gene1'] = edge_df['Gene1'].astype(str).str.strip()
    edge_df['Gene2'] = edge_df['Gene2'].astype(str).str.strip()
    edge_df = edge_df[(edge_df['Gene1'] != '') & (edge_df['Gene2'] != '')]

    all_genes = set(edge_df['Gene1']) | set(edge_df['Gene2'])

    feat_df = pd.read_csv(feature_file, sep=',', index_col=0)
    feat_df.index = feat_df.index.astype(str).str.strip()  # 确保基因名是字符串
    genes_in_graph = sorted(all_genes)
    gene_to_idx = {gene: idx for idx, gene in enumerate(genes_in_graph)}
    num_nodes = len(genes_in_graph)
    num_features = feat_df.shape[1]  # 自动获取特征维度（应为9）

    x = torch.zeros(num_nodes, num_features, dtype=torch.float)

    common_genes = set(feat_df.index) & all_genes
    for gene in common_genes:
        idx = gene_to_idx[gene]
        x[idx] = torch.tensor(feat_df.loc[gene].values, dtype=torch.float)

    edge_index = torch.tensor([
        [gene_to_idx[g] for g in edge_df['Gene1']],
        [gene_to_idx[g] for g in edge_df['Gene2']]
    ], dtype=torch.long)

    data = Data(x=x, edge_index=edge_index)
    return data, genes_in_graph


data, gene_names = load_custom_dataset('datasets/GSE174508_merged_WGCNA_STRING_network.csv','datasets/node.csv')
from sklearn.model_selection import train_test_split

def deterministic_split_edges(edge_index, val_ratio=0.1, test_ratio=0.2, seed=42):
    edges = edge_index.t().cpu().numpy()  # [E, 2]
    np.random.seed(seed)
    train_val_edges, test_edges = train_test_split(edges, test_size=test_ratio, random_state=seed)
    train_edges, val_edges = train_test_split(train_val_edges, test_size=val_ratio/(1-test_ratio), random_state=seed+1)

    data.train_pos_edge_index = torch.tensor(train_edges, dtype=torch.long).t()
    data.val_pos_edge_index = torch.tensor(val_edges, dtype=torch.long).t()
    data.test_pos_edge_index = torch.tensor(test_edges, dtype=torch.long).t()
    return data


data = train_test_split_edges(data)

args = parse_arguments()
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = GCNEncoder(data.num_features, args.hidden_dim, args.hidden_dim).to(device)

data = data.to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=float(args.lr), weight_decay=float(args.wd))
criterion = torch.nn.BCEWithLogitsLoss()


def get_link_labels(pos_edge_index, neg_edge_index):
    # 返回正样本和负样本的标签
    E = pos_edge_index.size(1) + neg_edge_index.size(1)
    link_labels = torch.zeros(E, dtype=torch.float)
    link_labels[:pos_edge_index.size(1)] = 1.
    return link_labels.to(device)


def train():
    model.train()
    optimizer.zero_grad()
    z = model(data.x, data.train_pos_edge_index)
    # 负采样
    neg_edge_index = negative_sampling(
        edge_index=data.train_pos_edge_index,
        num_nodes=z.size(0),
        num_neg_samples=data.train_pos_edge_index.size(1))

    # 预测链接
    link_logits = (z[data.train_pos_edge_index[0]] * z[data.train_pos_edge_index[1]]).sum(dim=-1)
    link_logits = torch.cat([link_logits, (z[neg_edge_index[0]] * z[neg_edge_index[1]]).sum(dim=-1)], dim=0)

    link_labels = get_link_labels(data.train_pos_edge_index, neg_edge_index)
    loss = criterion(link_logits, link_labels)
    loss.backward()
    optimizer.step()
    return loss.item()
import os
import pandas as pd
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    roc_curve,
    precision_recall_curve  # 👈 确保已导入
)

@torch.no_grad()
def test(save_roc_path='roc_data', save_pr_path='pr_data', n_points=200):
    model.eval()
    z = model(data.x, data.train_pos_edge_index)  # [N, dim]

    results = {}
    os.makedirs(save_roc_path, exist_ok=True)
    os.makedirs(save_pr_path, exist_ok=True)

    for prefix in ['val', 'test']:
        pos_edge_index = data[f'{prefix}_pos_edge_index']
        neg_edge_index = data[f'{prefix}_neg_edge_index']

        # 正边和负边得分
        pos_scores = (z[pos_edge_index[0]] * z[pos_edge_index[1]]).sum(dim=-1)
        neg_scores = (z[neg_edge_index[0]] * z[neg_edge_index[1]]).sum(dim=-1)

        scores = torch.cat([pos_scores, neg_scores], dim=0).cpu().numpy()
        labels = np.concatenate([
            np.ones(pos_scores.size(0)),
            np.zeros(neg_scores.size(0))
        ])

        preds = (scores > 0).astype(int)

        # 指标计算
        acc = accuracy_score(labels, preds)
        prec = precision_score(labels, preds, zero_division=0)
        rec = recall_score(labels, preds, zero_division=0)
        f1 = f1_score(labels, preds, zero_division=0)
        auc_val = roc_auc_score(labels, scores)
        ap_val = average_precision_score(labels, scores)

        results[prefix] = {'acc': acc, 'precision': prec, 'recall': rec, 'f1': f1, 'auc': auc_val, 'ap': ap_val}
        print(f"{prefix.upper()} | Acc: {acc:.4f}, Prec: {prec:.4f}, Rec: {rec:.4f}, "
              f"F1: {f1:.4f}, AUC: {auc_val:.4f}, AP: {ap_val:.4f}")

        # ==============================
        # ✅ 保存 PR 曲线（降采样到 ≤ n_points）
        # ==============================
        precision_vals, recall_vals, _ = precision_recall_curve(labels, scores)
        if len(recall_vals) > n_points:
            step = max(1, len(recall_vals) // n_points)
            indices = np.arange(0, len(recall_vals), step)
            if indices[-1] != len(recall_vals) - 1:
                indices = np.append(indices, len(recall_vals) - 1)
            recall_vals = recall_vals[indices]
            precision_vals = precision_vals[indices]

        pr_df = pd.DataFrame({
            'Recall': recall_vals,
            'Precision': precision_vals
        })
        pr_save_file = os.path.join(save_pr_path, f'{prefix}_pr_GraphSage.csv')  # 注意：你用的是 GCN 模型
        pr_df.to_csv(pr_save_file, index=False)
        print(f"✅ Saved {len(recall_vals)} PR points to: {pr_save_file}")

        # ==============================
        # ✅ 保存 ROC 曲线（已有逻辑，微调）
        # ==============================
        fpr, tpr, thresholds = roc_curve(labels, scores)
        if len(fpr) > n_points:
            step = max(1, len(fpr) // n_points)
            indices = np.arange(0, len(fpr), step)
            if indices[-1] != len(fpr) - 1:
                indices = np.append(indices, len(fpr) - 1)
            fpr, tpr = fpr[indices], tpr[indices]

        roc_df = pd.DataFrame({
            'FPR': fpr,
            'TPR': tpr,
        })
        roc_save_file = os.path.join(save_roc_path, f'{prefix}_roc_GraphSage.csv')
        roc_df.to_csv(roc_save_file, index=False)
        print(f"✅ Saved {len(fpr)} ROC points to: {roc_save_file}")

    return results


print(model)

for epoch in range(1, args.epochs + 1):
    loss = train()
    print(f'Epoch: [{epoch}/{args.epochs}], Loss: {loss:.4f}')

    test()  # 定期评估模型性能

# 训练结束
print("Training finished. Now computing top genes...")

# 获取嵌入
model.eval()
with torch.no_grad():
    z = model(data.x, data.train_pos_edge_index)

N = z.size(0)
device = z.device

sim = torch.mm(z, z.t())          # [N, N]
sim.fill_diagonal_(0)             # 移除自环
mean_link_score = sim.mean(dim=1) # [N]

l2_norm_score = torch.norm(z, dim=1)  # [N]






results = pd.DataFrame({
    'Gene': gene_names,
    'MeanLinkScore': mean_link_score.cpu().numpy(),
    'L2Norm': l2_norm_score.cpu().numpy(),
    # 'Degree': deg_score.cpu().numpy(),
    # 'PageRank': pr_score.cpu().numpy(),
    # 'Betweenness': betw_score.cpu().numpy() if 'betw_score' in locals() else np.nan
})

topk = 200
for col in ['MeanLinkScore', 'L2Norm']:
    top_df = results.nlargest(topk, col)
    top_df.to_csv(f'top50_by_{col}.csv', index=False)
    print(f"\nTop 5 by {col}:")
    print(top_df[['Gene', col]].head())