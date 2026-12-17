import scipy.sparse as sp
import torch

from q6_sparse_conversion import scipy_to_torch
from q11_proteins_dataset import load_proteins
from q12_dataset_splits import split_dataset
from q13_normalized_adjacency import get_a_norm


def prepare_graphs_batch(dataset):
    """Return block adjacency, node features, graph indices and labels."""
    adj_matrices = []
    feature_matrices = []
    batch_indices = []
    labels = []

    for i, graph in enumerate(dataset):
        adj_matrices.append(get_a_norm(graph))
        feature_matrices.append(graph.x.float())
        batch_indices.append(
            torch.full((graph.num_nodes,), i, dtype=torch.long)
        )
        labels.append(graph.y.reshape(1).float())

    if not adj_matrices:
        raise ValueError("A graph batch must contain at least one graph.")

    a_batch = sp.block_diag(adj_matrices, format="coo")
    with torch.sparse.check_sparse_tensor_invariants():
        a_norm = scipy_to_torch(a_batch)
    x = torch.cat(feature_matrices, dim=0)
    batch = torch.cat(batch_indices, dim=0)
    y = torch.cat(labels, dim=0)
    return a_norm, x, batch, y


if __name__ == "__main__":
    torch.set_num_threads(2)
    splits = split_dataset(load_proteins())

    for name, dataset in zip(("Training", "Validation", "Test"), splits):
        a_norm, x, batch, y = prepare_graphs_batch(dataset)
        print(f"\n{name} graphs: {len(dataset)}")
        print("Normalized adjacency:", a_norm.shape, a_norm.layout)
        print("Non-zero entries:", a_norm._nnz())
        print("Node features:", x.shape, x.dtype)
        print("Batch indices:", batch.shape, batch.dtype)
        print("Graph labels:", y.shape, y.dtype)


        row, col = a_norm.indices()
        assert torch.equal(batch[row], batch[col])
        assert a_norm.shape == (x.size(0), x.size(0))
        assert x.size(0) == batch.numel()
        assert y.shape == (len(dataset),)
        assert y.dtype == torch.float32 and batch.dtype == torch.long
        sizes = torch.tensor([g.num_nodes for g in dataset])
        assert torch.equal(torch.bincount(batch), sizes)
        print("Batch checks passed.")
