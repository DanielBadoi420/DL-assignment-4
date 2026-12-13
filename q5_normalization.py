import numpy as np
import scipy.sparse as sp

from q1_dataset import load_cora
from q3_sparse_matrices import build_matrices


def get_a_norm(data):


    a, d = build_matrices(data)

    #create the identity matrix
    identity = sp.eye(
        data.num_nodes,
        dtype=np.float32,
        format="csr"
    )

    a_tilde = a + identity

    #update degrees
    degrees = d.diagonal() + 1.0

    #compute the inverse square root degree matrix
    d_inv_sqrt = sp.diags(
        1.0 / np.sqrt(degrees),
        dtype=np.float32,
        format="csr"
    )

    #compute the normalized adjacency matrix
    a_norm = d_inv_sqrt @ a_tilde @ d_inv_sqrt

    return a_norm.tocoo()


if __name__ == "__main__":

    dataset, data = load_cora()

    a_norm = get_a_norm(data)

    #inspect the normalized adjacency matrix
    print("Normalized adjacency matrix:")
    print("Shape:", a_norm.shape)
    print("Data type:", a_norm.dtype)
    print("Format:", a_norm.format)
    print("Is sparse:", sp.issparse(a_norm))
    print("Non-zero entries:", a_norm.nnz)

    #display a small slice
    print("\nFirst 5x5 slice:")
    print(a_norm.tocsr()[:5, :5].toarray())

    #display the first five diagonal entries
    print("\nFirst 5 diagonal entries:")
    print(a_norm.diagonal()[:5])

    difference = a_norm - a_norm.T

    print("\nMatrix is symmetric:",
          np.allclose(difference.data, 0, atol=1e-6))
    print("All values are finite:",
          np.isfinite(a_norm.data).all())