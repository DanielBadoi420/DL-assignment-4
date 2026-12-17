import numpy as np
import scipy.sparse as sp

from q5_normalization import get_a_norm as normalize_graph
from q11_proteins_dataset import load_proteins
from q12_dataset_splits import split_dataset


def get_a_norm(data):
    """Apply the Q3 and Q5 normalization to a single protein graph."""
    return normalize_graph(data)


if __name__ == "__main__":
    train_dataset, _, _ = split_dataset(load_proteins())
    graph = train_dataset[0]
    a_norm = get_a_norm(graph)

    print("Original graph index:", train_dataset.indices()[0])
    print("Number of nodes:", graph.num_nodes)
    print("Number of stored edges:", graph.num_edges)
    print("Normalized adjacency shape:", a_norm.shape)
    print("Format and data type:", a_norm.format, a_norm.dtype)
    print("Non-zero entries:", a_norm.nnz)

    #check
    assert sp.isspmatrix_coo(a_norm)
    assert a_norm.shape == (graph.num_nodes, graph.num_nodes)
    assert a_norm.dtype == np.float32
    assert np.isfinite(a_norm.data).all()
    assert np.allclose((a_norm - a_norm.T).data, 0, atol=1e-6)
    assert (a_norm.diagonal() > 0).all()
    print("Sparse matrix checks passed.")
