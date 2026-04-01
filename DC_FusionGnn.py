import torch
from torch_geometric.utils import negative_sampling, train_test_split_edges
from torch_geometric.nn import GCNConv
import argparse
import random
import numpy as np
import torch
from torch_geometric.data import Data
from matplotlib import pyplot as plt
from sklearn.manifold import TSNE
from torch_geometric.datasets import Planetoid
import torch_geometric.transforms as T
from torch_geometric.nn import GCNConv, GATConv, SAGEConv, ChebConv, TransformerConv
import torch.optim as optim
import torch.nn.functional as F
import pandas as pd
from ours import *
#from Adaptive_GNN import *
#from FastKAN import *
from GatedAttention import *
import torch
import numpy as np
import random
import os
import torch.nn.functional as F
# 固定种子（最顶部！）
seed=42
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
os.environ['PYTHONHASHSEED'] = '42'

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
    parser.add_argument('--epochs', default=200, help="train epochs selection")
    parser.add_argument('--tsne_drawing', choices=[True, False], default=False,
                        help="Whether to use tsne drawing")
    parser.add_argument('--tsne_colors', default=['#ffc0cb', '#bada55', '#008080', '#420420', '#7fe5f0', '#065535', '#ffd700'], help="colors")
    return parser.parse_args()

class GNN(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super(GNN, self).__init__()
        self.sgf=SGFormer(in_channels, hidden_channels,out_channels)
        self.conv1=SAGEConv(in_channels,out_channels)
        self.conv3=GCNConv(out_channels,9)
    def forward(self, x, edge_index):
        x1=self.sgf(x,edge_index).relu()
        x2=self.conv1(x,edge_index).relu()
        x2=self.conv3(x2,edge_index).relu()
        xcat=torch.cat([x1, x2], dim=1)
        # attention_weights = F.softmax(torch.randn(x1.size(0), 1), dim=0).to(device)
        # x = attention_weights * x1 + (1 - attention_weights) * x2
        return xcat








import pandas as pd
import torch
from torch_geometric.data import Data
from torch_geometric.utils import train_test_split_edges

def load_custom_dataset(edge_file, feature_file):

    # 1. 加载边（跳过表头）
    edge_df = pd.read_csv(edge_file, sep=',', header=0)
    # 如果列名不是 Gene1/Gene2，可以强制取前两列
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
    num_features = feat_df.shape[1]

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

import torch
from torch_geometric.utils import to_undirected, negative_sampling

edge_index = to_undirected(data.edge_index)
num_edges = edge_index.size(1)
num_nodes = data.x.size(0)

perm = torch.randperm(num_edges)
edge_index = edge_index[:, perm]

num_train = int(0.9 * num_edges)
num_val = int(0.05 * num_edges)

train_pos = edge_index[:, :num_train]
val_pos = edge_index[:, num_train:num_train + num_val]
test_pos = edge_index[:, num_train + num_val:]

def gen_neg(pos, N):
    return negative_sampling(pos, N, pos.size(1), method='sparse')

data.train_pos_edge_index = train_pos
data.val_pos_edge_index = val_pos
data.test_pos_edge_index = test_pos

data.train_neg_edge_index = gen_neg(train_pos, num_nodes)
data.val_neg_edge_index = gen_neg(val_pos, num_nodes)
data.test_neg_edge_index = gen_neg(test_pos, num_nodes)

args = parse_arguments()
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model=GNN(data.num_features,data.num_features,data.num_features).to(device)

data = data.to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=float(args.lr), weight_decay=float(args.wd))
criterion = torch.nn.BCEWithLogitsLoss()


def get_link_labels(pos_edge_index, neg_edge_index):

    E = pos_edge_index.size(1) + neg_edge_index.size(1)
    link_labels = torch.zeros(E, dtype=torch.float)
    link_labels[:pos_edge_index.size(1)] = 1.
    return link_labels.to(device)



def train():
    model.train()
    optimizer.zero_grad()
    z = model(data.x, data.train_pos_edge_index)

    neg_edge_index = data.train_neg_edge_index

    pos_logits = (z[data.train_pos_edge_index[0]] * z[data.train_pos_edge_index[1]]).sum(dim=-1)
    neg_logits = (z[neg_edge_index[0]] * z[neg_edge_index[1]]).sum(dim=-1)
    link_logits = torch.cat([pos_logits, neg_logits], dim=0)

    link_labels = get_link_labels(data.train_pos_edge_index, neg_edge_index)
    loss = criterion(link_logits, link_labels)

    loss.backward()
    optimizer.step()
    return loss.item()

import torch
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score
)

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
    precision_recall_curve
)

@torch.no_grad()
def test(model_name='OurModel',
         save_roc_path='roc_data',
         save_pr_path='pr_data',
         n_points=200):

    model.eval()
    z = model(data.x, data.train_pos_edge_index)

    results = {}

    os.makedirs(save_roc_path, exist_ok=True)
    os.makedirs(save_pr_path, exist_ok=True)

    for prefix in ['val', 'test']:

        pos_edge_index = data[f'{prefix}_pos_edge_index']
        neg_edge_index = data[f'{prefix}_neg_edge_index']

        # 正负边得分
        pos_scores = (z[pos_edge_index[0]] * z[pos_edge_index[1]]).sum(dim=-1)
        neg_scores = (z[neg_edge_index[0]] * z[neg_edge_index[1]]).sum(dim=-1)

        scores = torch.cat([pos_scores, neg_scores], dim=0).cpu().numpy()
        labels = np.concatenate([
            np.ones(pos_scores.size(0)),
            np.zeros(neg_scores.size(0))
        ])

        preds = (scores > 0).astype(int)

        acc = accuracy_score(labels, preds)
        prec = precision_score(labels, preds, zero_division=0)
        rec = recall_score(labels, preds, zero_division=0)
        f1 = f1_score(labels, preds, zero_division=0)
        auc_val = roc_auc_score(labels, scores)
        ap_val = average_precision_score(labels, scores)

        results[prefix] = {
            'acc': acc,
            'precision': prec,
            'recall': rec,
            'f1': f1,
            'auc': auc_val,
            'ap': ap_val
        }

        print(f"{model_name} | {prefix.upper()} | "
              f"Acc: {acc:.4f}, Prec: {prec:.4f}, Rec: {rec:.4f}, "
              f"F1: {f1:.4f}, AUC: {auc_val:.4f}, AP: {ap_val:.4f}")

        precision_vals, recall_vals, _ = precision_recall_curve(labels, scores)

        if len(recall_vals) > n_points:
            step = max(1, len(recall_vals) // n_points)
            idx = np.arange(0, len(recall_vals), step)
            if idx[-1] != len(recall_vals) - 1:
                idx = np.append(idx, len(recall_vals) - 1)

            recall_vals = recall_vals[idx]
            precision_vals = precision_vals[idx]

        pr_df = pd.DataFrame({
            'Recall': recall_vals,
            'Precision': precision_vals
        })

        pr_file = os.path.join(save_pr_path,
                               f'{prefix}_pr_{model_name}.csv')
        pr_df.to_csv(pr_file, index=False)


        fpr, tpr, _ = roc_curve(labels, scores)

        if len(fpr) > n_points:
            step = max(1, len(fpr) // n_points)
            idx = np.arange(0, len(fpr), step)
            if idx[-1] != len(fpr) - 1:
                idx = np.append(idx, len(fpr) - 1)

            fpr = fpr[idx]
            tpr = tpr[idx]

        roc_df = pd.DataFrame({
            'FPR': fpr,
            'TPR': tpr
        })

        roc_file = os.path.join(save_roc_path,
                                f'{prefix}_roc_{model_name}.csv')
        roc_df.to_csv(roc_file, index=False)

    return results

print(model)
best_val_ap = 0.0

@torch.no_grad()
def evaluate_node_importance():
    model.eval()
    z = model(data.x, data.train_pos_edge_index)
    importance_scores = torch.norm(z, dim=1).cpu().numpy()

    gene_importance = list(zip(gene_names, importance_scores))

    gene_importance.sort(key=lambda x: x[1], reverse=True)

    print("Top 200 most important genes:")
    for gene, score in gene_importance[:200]:
        print(f"{gene}")

    with open('datasets/gene_importance_scores.csv', 'w') as f:
        f.write('Gene,ImportanceScore\n')
        for gene, score in gene_importance:
            f.write(f'{gene},{score}\n')


val_metrics_history = []
test_metrics_history = []

best_val_ap = 0.0

model_name = "DualChannel"

for epoch in range(1, args.epochs + 1):

    loss = train()
    print(f'Epoch: [{epoch}/{args.epochs}], Loss: {loss:.4f}')

    metrics = test(model_name=model_name)

    val_row = {'epoch': epoch, 'loss': loss, **metrics['val']}
    test_row = {'epoch': epoch, 'loss': loss, **metrics['test']}

    val_metrics_history.append(val_row)
    test_metrics_history.append(test_row)

    if metrics['val']['ap'] > best_val_ap:
        best_val_ap = metrics['val']['ap']
        # torch.save(model.state_dict(), f'best_{model_name}.pth')

# 保存指标
val_df = pd.DataFrame(val_metrics_history)
test_df = pd.DataFrame(test_metrics_history)

val_df.to_csv(f'metrics_val_{model_name}.csv', index=False)
test_df.to_csv(f'metrics_test_{model_name}.csv', index=False)

print(f"✅ {model_name} finished training")

evaluate_node_importance()

