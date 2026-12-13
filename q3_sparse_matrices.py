import numpy as np
import scipy.sparse as sp

from q1_dataset import load_cora


def build_matrices(data):


    n = data.num_nodes
    row, col = data.edge_index.cpu().numpy()
    values = np.ones(len(row), dtype=np.float32)

    #construct the adjacency matrix in COO format
    a = sp.coo_matrix(
        (values, (row, col)),
        shape=(n, n),
        dtype=np.float32
    )

    #compute the degree of each node
    degrees = np.asarray(a.sum(axis=1)).ravel()

    #construct the diagonal degree matrix
    d = sp.diags(
        degrees,
        format="coo",
        dtype=np.float32
    )

    return a, d


if __name__ == "__main__":

    dataset, data = load_cora()

    a, d = build_matrices(data)

    #inspect the adjacency matrix
    print("Adjacency matrix A:")
    print("Shape:", a.shape)
    print("Data type:", a.dtype)
    print("Format:", a.format)
    print("Is sparse:", sp.issparse(a))
    print("Non-zero entries:", a.nnz)

    #inspect the degree matrix
    print("\nDegree matrix D:")
    print("Shape:", d.shape)
    print("Data type:", d.dtype)
    print("Format:", d.format)
    print("Is sparse:", sp.issparse(d))
    print("Non-zero entries:", d.nnz)

    #display small slices of both matrices
    print("\nFirst 5x5 slice of A:")
    print(a.tocsr()[:5, :5].toarray())

    print("\nFirst 5x5 slice of D:")
    print(d.tocsr()[:5, :5].toarray())

    #check whether the adjacency matrix is symmetric
    print("\nAdjacency matrix is symmetric:",
          (a != a.T).nnz == 0)

    #verify the sum of degrees
    print("Sum of degrees:", d.diagonal().sum())