import torch
import random
import numpy as np
import os
import pandas as pd
from torch_geometric.data import Data
from torch_geometric.nn import SAGEConv, GCNConv
from torch_geometric.utils import to_undirected, negative_sampling
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    roc_curve
)
import matplotlib.pyplot as plt

# ========================
# 固定所有随机种子（seed=38）
# ========================
seed = 38
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
os.environ['PYTHONHASHSEED'] = '38'


def load_custom_dataset(edge_file, feature_file):
    edge_df = pd.read_csv(edge_file, sep=',', header=0)
    edge_df = edge_df.iloc[:, :2]  # 只取前两列
    edge_df.columns = ['Gene1', 'Gene2']

    edge_df = edge_df.dropna()
    edge_df['Gene1'] = edge_df['Gene1'].astype(str).str.strip()
    edge_df['Gene2'] = edge_df['Gene2'].astype(str).str.strip()
    edge_df = edge_df[(edge_df['Gene1'] != '') & (edge_df['Gene2'] != '')]

    all_genes = set(edge_df['Gene1']) | set(edge_df['Gene2'])

    feat_df = pd.read_csv(feature_file, sep=',', index_col=0)
    feat_df.index = feat_df.index.astype(str).str.strip()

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


class GNN(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super(GNN, self).__init__()
        self.conv1 = SAGEConv(in_channels, hidden_channels)
        self.conv3 = GCNConv(hidden_channels, out_channels)

    def forward(self, x, edge_index):
        x1 = self.conv1(x, edge_index).relu()
        x2 = self.conv3(x1, edge_index).relu()
        return x2

data, gene_names = load_custom_dataset(
    'datasets/GSE174508_merged_WGCNA_STRING_network.csv',
    'datasets/node.csv'
)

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


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = GNN(data.num_features, data.num_features, data.num_features).to(device)
data = data.to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
criterion = torch.nn.BCEWithLogitsLoss()


def get_link_labels(pos_edge_index, neg_edge_index):
    E = pos_edge_index.size(1) + neg_edge_index.size(1)
    link_labels = torch.zeros(E, dtype=torch.float, device=device)
    link_labels[:pos_edge_index.size(1)] = 1.
    return link_labels

def train():
    model.train()
    optimizer.zero_grad()
    z = model(data.x, data.train_pos_edge_index)

    neg_edge_index = negative_sampling(
        edge_index=data.train_pos_edge_index,
        num_nodes=z.size(0),
        num_neg_samples=data.train_pos_edge_index.size(1)
    )

    pos_logits = (z[data.train_pos_edge_index[0]] * z[data.train_pos_edge_index[1]]).sum(dim=-1)
    neg_logits = (z[neg_edge_index[0]] * z[neg_edge_index[1]]).sum(dim=-1)
    link_logits = torch.cat([pos_logits, neg_logits], dim=0)
    link_labels = get_link_labels(data.train_pos_edge_index, neg_edge_index)

    loss = criterion(link_logits, link_labels)
    loss.backward()
    optimizer.step()
    return loss.item()


from sklearn.metrics import precision_recall_curve, auc as auc_score

@torch.no_grad()
def test():
    model.eval()
    z = model(data.x, data.train_pos_edge_index)
    results = {}
    roc_data = {}
    pr_data = {}

    for prefix in ['val', 'test']:
        pos_edge = data[f'{prefix}_pos_edge_index']
        neg_edge = data[f'{prefix}_neg_edge_index']

        pos_scores = (z[pos_edge[0]] * z[pos_edge[1]]).sum(dim=-1)
        neg_scores = (z[neg_edge[0]] * z[neg_edge[1]]).sum(dim=-1)

        scores = torch.cat([pos_scores, neg_scores], dim=0).cpu().numpy()
        labels = np.concatenate([np.ones(pos_scores.size(0)), np.zeros(neg_scores.size(0))])
        preds = (scores > 0).astype(int)

        acc = accuracy_score(labels, preds)
        prec = precision_score(labels, preds, zero_division=0)
        rec = recall_score(labels, preds, zero_division=0)
        f1 = f1_score(labels, preds, zero_division=0)
        auc_val = roc_auc_score(labels, scores)
        ap = average_precision_score(labels, scores)

        results[prefix] = {
            'acc': acc,
            'precision': prec,
            'recall': rec,
            'f1': f1,
            'auc': auc_val,
            'ap': ap
        }


        print(f"{prefix.upper()} | Acc: {acc:.4f}, Prec: {prec:.4f}, Rec: {rec:.4f}, "
              f"F1: {f1:.4f}, AUC: {auc_val:.4f}, AP: {ap:.4f}")

        fpr, tpr, _ = roc_curve(labels, scores)
        roc_data[prefix] = {'fpr': fpr, 'tpr': tpr, 'auc': auc_val}

        # PR 曲线
        precision_vals, recall_vals, _ = precision_recall_curve(labels, scores)
        pr_auc = auc_score(recall_vals, precision_vals)
        pr_data[prefix] = {
            'recall': recall_vals,
            'precision': precision_vals,
            'ap': ap
        }

    return results, roc_data, pr_data

@torch.no_grad()
def evaluate_node_importance():
    model.eval()
    z = model(data.x, data.train_pos_edge_index)
    importance_scores = torch.norm(z, dim=1).cpu().numpy()
    gene_importance = list(zip(gene_names, importance_scores))
    gene_importance.sort(key=lambda x: x[1], reverse=True)

    print("\nTop 50 most important genes:")
    for gene, score in gene_importance[:50]:
        print(f"{gene}: {score:.6f}")

    with open('datasets/gene_importance_scores.csv', 'w') as f:
        f.write('Gene,ImportanceScore\n')
        for gene, score in gene_importance:
            f.write(f'{gene},{score}\n')


print("Model architecture:")
print(model)

best_val_ap = 0.0
best_test_roc = None
best_test_pr = None

for epoch in range(1, 201):
    loss = train()
    print(f'Epoch: [{epoch}/200], Loss: {loss:.4f}')

    metrics, roc_data, pr_data = test()
    val_ap = metrics['val']['ap']
    if val_ap > best_val_ap:
        best_val_ap = val_ap
        best_test_roc = roc_data['test']
        best_test_pr = pr_data['test']

if best_test_roc is not None and best_test_pr is not None:

    fpr_orig = best_test_roc['fpr']
    tpr_orig = best_test_roc['tpr']
    if len(fpr_orig) > 200:
        indices = np.linspace(0, len(fpr_orig) - 1, 200, dtype=int)
        fpr_save = fpr_orig[indices]
        tpr_save = tpr_orig[indices]
    else:
        fpr_save = fpr_orig
        tpr_save = tpr_orig

    df_roc = pd.DataFrame({'FPR': fpr_save, 'TPR': tpr_save})
    df_roc.to_csv('right_roc_curve.csv', index=False)
    print("💾 已保存 ROC 曲线（最多200点）到 'right_roc_curve.csv'")

    recall_orig = best_test_pr['recall']
    precision_orig = best_test_pr['precision']
    if len(recall_orig) > 200:
        indices = np.linspace(0, len(recall_orig) - 1, 200, dtype=int)
        recall_save = recall_orig[indices]
        precision_save = precision_orig[indices]
    else:
        recall_save = recall_orig
        precision_save = precision_orig

    df_pr = pd.DataFrame({'Recall': recall_save, 'Precision': precision_save})
    df_pr.to_csv('pr_curve_right.csv', index=False)
    print("💾 已保存 PR 曲线（最多200点）到 'pr_curve_right.csv'")

evaluate_node_importance()
