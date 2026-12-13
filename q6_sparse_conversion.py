import numpy as np
import torch

from q1_dataset import load_cora
from q5_normalization import get_a_norm


def scipy_to_torch(matrix):


    #convert the matrix to COO format
    coo = matrix.tocoo()

    #extract the row and column indices
    indices = torch.tensor(
        np.stack((coo.row, coo.col)),
        dtype=torch.long
    )

    #convert the non-zero values to float32
    values = torch.as_tensor(
        coo.data,
        dtype=torch.float
    )

    #construct the sparse PyTorch tensor
    sparse_tensor = torch.sparse_coo_tensor(
        indices=indices,
        values=values,
        size=coo.shape,
        dtype=torch.float
    )

    return sparse_tensor.coalesce()


if __name__ == "__main__":

    dataset, data = load_cora()
    a_norm = get_a_norm(data)
    a_norm_torch = scipy_to_torch(a_norm)

    #inspect the tensor
    print("Tensor information:")
    print("Python type:", type(a_norm_torch))
    print("Tensor type:", a_norm_torch.type())
    print("Data type:", a_norm_torch.dtype)
    print("Layout:", a_norm_torch.layout)
    print("Shape:", a_norm_torch.shape)
    print("Is sparse:", a_norm_torch.is_sparse)
    print("Number of non-zero entries:", a_norm_torch._nnz())

    print("\nFirst 10 indices:")
    print(a_norm_torch.indices()[:, :10])

    print("\nFirst 10 values:")
    print(a_norm_torch.values()[:10])

    #direct sparse slicing
    print("\nDirect sparse slicing:")

    try:
        print(a_norm_torch[:5, :5])
    except (NotImplementedError, RuntimeError) as error:
        print("Direct slicing is not supported.")
        print("Error type:", type(error).__name__)

    dense_matrix = a_norm_torch.to_dense()

    print("\nFirst 5x5 slice:")
    print(dense_matrix[:5, :5])

    print("\nSecond 5x5 slice:")
    print(dense_matrix[5:10, 5:10])