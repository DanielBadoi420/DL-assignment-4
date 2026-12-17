import torch
from torch import nn

try:
    from torch_scatter import scatter
except (ImportError, OSError):
    from torch_geometric.utils import scatter

from q8_gcn_model import GCN
from q11_proteins_dataset import load_proteins
from q12_dataset_splits import split_dataset
from q14_graphs_batch import prepare_graphs_batch


class GraphClassifier(nn.Module):
    """Pool the node representations into one prediction per graph."""

    def __init__(self, in_features, hidden_features, num_classes):
        super().__init__()
        self.gcn = GCN(in_features, hidden_features, hidden_features)
        out_features = 1 if num_classes == 2 else num_classes
        self.linear = nn.Linear(hidden_features, out_features)

    def forward(self, x, a_norm, batch):
        z = torch.relu(self.gcn(x, a_norm))
        pooled = scatter(z, batch, dim=0, reduce="max")
        return self.linear(pooled).squeeze(-1)


if __name__ == "__main__":
    torch.set_num_threads(2)
    dataset = load_proteins()
    train_dataset, _, _ = split_dataset(dataset)
    a_norm, x, batch, y = prepare_graphs_batch(train_dataset)

    torch.manual_seed(0)
    model = GraphClassifier(dataset.num_node_features, 32, dataset.num_classes)
    model.eval()
    with torch.no_grad():
        logits = model(x, a_norm, batch)
        for i in range(3):
            a_i, x_i, batch_i, _ = prepare_graphs_batch([train_dataset[i]])
            single = model(x_i, a_i, batch_i)
            assert single.shape == (1,)
            torch.testing.assert_close(single, logits[i:i+1], rtol=1e-4, atol=1e-5)

    assert logits.shape == y.shape and torch.isfinite(logits).all()
    print("Pooling implementation:", scatter.__module__)
    print("Node features:", x.shape)
    print("Graph logits:", logits.shape)
    print("Graph labels:", y.shape)
    print("Trainable parameters:", sum(p.numel() for p in model.parameters()))
    print("Individual and batched predictions agree for the first 3 graphs.")
