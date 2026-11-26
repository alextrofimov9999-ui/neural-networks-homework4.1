import os
import torch
import torch.nn.functional as F
import networkx as nx
import matplotlib.pyplot as plt
import seaborn as sns
from torch_geometric.nn import GCNConv
from torch_geometric.data import Data
from torch_geometric.utils import to_undirected

torch.manual_seed(42)
CLASSES = ["ACB", "ASW", "ESN", "GWD", "LWK", "MSL", "YRI"]
cls2id = {c: i for i, c in enumerate(CLASSES)}

FOLDER = r"C:\Users\user\PycharmProjects\homework4"
TRAIN_PATH = os.path.join(FOLDER, "train.txt")
TEST_PATH = os.path.join(FOLDER, "test_features.txt")
OUT_DIR = os.path.join(FOLDER, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)   # папка для результатов

#чтение файлов
def read_file(path, has_label):
    ids, labels, rows = [], [], []
    with open(path) as f:
        for line in f:
            p = line.split()
            if not p:
                continue
            ids.append(p[0])                 # sample_id
            if has_label:
                labels.append(cls2id[p[2]])  # популяция
                rows.append(p[3:])           # нуклеотиды
            else:
                rows.append(p[2:])
    return ids, labels, rows

train_ids, train_y, train_rows = read_file(TRAIN_PATH, True)
test_ids, _, test_rows = read_file(TEST_PATH, False)
n_train, n_test = len(train_ids), len(test_ids)
all_rows = train_rows + test_rows   # граф строим по всем людям, метки теста не используются
n_feat = len(all_rows[0])
print("train:", n_train, "test:", n_test, "признаков:", n_feat)
#кодирование нуклеотидов
#yа каждой позиции самый частый вариант = 0, остальные = 1
X = torch.zeros(len(all_rows), n_feat)
for j in range(n_feat):
    col = [r[j] for r in all_rows]
    major = max(set(col), key=col.count)
    X[:, j] = torch.tensor([float(v != major) for v in col])
#PCA сжимаем 10101 признак до 50
X = X - X.mean(0)                              # центрируем признаки
_, _, V = torch.pca_lowrank(X, q=50, center=False)
Z = X @ V                                      # координаты людей в 50-мерном пространстве
Z = Z / Z.std()                                # общий масштаб
n_feat = Z.shape[1]                            # теперь 50 признаков
print("после PCA признаков:", n_feat)
#граф k ближайших соседей (k=5)
k = 5
dist = torch.cdist(Z, Z)                                # расстояния между людьми
nbrs = dist.topk(k + 1, largest=False).indices[:, 1:]   # 5 ближайших, без самого себя
src = torch.arange(Z.shape[0]).repeat_interleave(k)
edge_index = to_undirected(torch.stack([src, nbrs.reshape(-1)]))
#метки и стратифицированные маски
y = torch.full((Z.shape[0],), -1, dtype=torch.long)
y[:n_train] = torch.tensor(train_y)
train_mask = torch.zeros(Z.shape[0], dtype=torch.bool)
val_mask = torch.zeros_like(train_mask)
test_mask = torch.zeros_like(train_mask)   # внутренний тест на размеченных узлах
for c in range(len(CLASSES)):              # делим 70/15/15 отдельно по каждому классу
    idx = (y[:n_train] == c).nonzero().flatten()
    idx = idx[torch.randperm(len(idx))]
    a, b = int(0.7 * len(idx)), int(0.85 * len(idx))
    train_mask[idx[:a]] = True
    val_mask[idx[a:b]] = True
    test_mask[idx[b:]] = True
data = Data(x=Z, edge_index=edge_index, y=y)
#модель GCN
class GCN(torch.nn.Module):
    def __init__(self, n_in, n_hid, n_out):
        super().__init__()
        self.c1 = GCNConv(n_in, n_hid)
        self.c2 = GCNConv(n_hid, n_out)
    def forward(self, x, ei):
        x = F.relu(self.c1(x, ei))
        x = F.dropout(x, 0.5, self.training)
        return self.c2(x, ei)

model = GCN(n_feat, 64, len(CLASSES))
opt = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
#дисбаланс веса классов обратно пропорциональны частоте в train
counts = torch.bincount(y[train_mask], minlength=len(CLASSES)).float()
weights = counts.sum() / (len(CLASSES) * counts)
#метрики вручную
def conf_matrix(true, pred):
    cm = torch.zeros(len(CLASSES), len(CLASSES), dtype=torch.long)
    for t, p in zip(true.tolist(), pred.tolist()):
        cm[t, p] += 1
    return cm

def macro_f1(true, pred):
    cm = conf_matrix(true, pred).float()
    tp = cm.diag()
    prec = tp / cm.sum(0).clamp(min=1)
    rec = tp / cm.sum(1).clamp(min=1)
    f1 = 2 * prec * rec / (prec + rec).clamp(min=1e-9)
    return f1.mean().item()

#обучение с ранней остановкой по val macro F1
best_val, best_state, wait, patience = -1, None, 0, 50
tr_hist, val_hist = [], []
for epoch in range(500):
    model.train()
    opt.zero_grad()
    out = model(data.x, data.edge_index)
    loss = F.cross_entropy(out[train_mask], y[train_mask], weight=weights)
    loss.backward()
    opt.step()

    model.eval()
    with torch.no_grad():
        pred = model(data.x, data.edge_index).argmax(1)
    tr_hist.append(macro_f1(y[train_mask], pred[train_mask]))
    val_f1 = macro_f1(y[val_mask], pred[val_mask])
    val_hist.append(val_f1)

    if val_f1 > best_val:      #лучшая модель
        best_val, wait = val_f1, 0
        best_state = {k_: v.clone() for k_, v in model.state_dict().items()}
    else:
        wait += 1
        if wait >= patience:
            print("Ранняя остановка на эпохе", epoch)
            break

model.load_state_dict(best_state)
model.eval()
with torch.no_grad():
    pred = model(data.x, data.edge_index).argmax(1)

#оценка на тестовой маске
yt, pt = y[test_mask], pred[test_mask]
print(f"Accuracy: {(yt == pt).float().mean().item():.3f}  Macro F1: {macro_f1(yt, pt):.3f}")
cm = conf_matrix(yt, pt)
print("class  precision recall  f1    support")
for i, c in enumerate(CLASSES):
    tp = cm[i, i].item()
    p = tp / max(cm[:, i].sum().item(), 1)
    r = tp / max(cm[i].sum().item(), 1)
    f = 2 * p * r / max(p + r, 1e-9)
    print(f"{c:5s}  {p:.3f}     {r:.3f}   {f:.3f} {cm[i].sum().item()}")

#визуализации
#подграф из 100 узлов, цвет это популяция
sub = torch.randperm(n_train)[:100].tolist()
sub_set = set(sub)
G = nx.Graph()
G.add_nodes_from(sub)
for a, b in edge_index.t().tolist():
    if a in sub_set and b in sub_set:
        G.add_edge(a, b)
palette = sns.color_palette("tab10", len(CLASSES))
plt.figure(figsize=(8, 8))
nx.draw(G, node_color=[palette[y[i].item()] for i in G.nodes],
        node_size=60, edge_color="gray", width=0.5)
for i, c in enumerate(CLASSES):
    plt.scatter([], [], color=palette[i], label=c)
plt.legend()
plt.title("Graph of genetic similarity (100 nodes)")
plt.savefig(os.path.join(OUT_DIR, "graph_subgraph.png"), dpi=150)
plt.close()

#кривые macro F1
plt.figure()
plt.plot(tr_hist, label="train")
plt.plot(val_hist, label="val")
plt.xlabel("Epoch")
plt.ylabel("Macro F1")
plt.legend()
plt.savefig(os.path.join(OUT_DIR, "f1_curves.png"), dpi=150)
plt.close()

#матрица ошибок
plt.figure(figsize=(6, 5))
sns.heatmap(cm.numpy(), annot=True, fmt="d", xticklabels=CLASSES,
            yticklabels=CLASSES, cmap="Blues")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.savefig(os.path.join(OUT_DIR, "confusion_matrix.png"), dpi=150)
plt.close()

#предсказания для отложенных людей
test_pred = pred[n_train:]
out_csv = os.path.join(OUT_DIR, "task4_1_predictions.csv")
with open(out_csv, "w") as f:
    f.write("sample_id,prediction\n")
    for sid, p in zip(test_ids, test_pred.tolist()):
        f.write(f"{sid},{CLASSES[p]}\n")
print("Сохранено строк:", len(test_ids), "->", out_csv)