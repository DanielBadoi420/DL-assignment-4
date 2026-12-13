import torch
from torch import nn

from q1_dataset import load_cora
from q5_normalization import get_a_norm
from q6_sparse_conversion import scipy_to_torch


class GCNLayer(nn.Module):
    """
    Graph convolutional layer implementing Z = A_norm X W.
    """

    def __init__(self, in_features, out_features):
        super().__init__()

        #learnable weight matrix
        self.W = nn.Parameter(
            torch.empty(in_features, out_features)
        )

        #initialize weights using Kaiming uniform initialization
        nn.init.kaiming_uniform_(
            self.W.T,
            nonlinearity="relu"
        )

    def forward(self, x, a_norm):

        #apply the linear transformation
        support = x @ self.W

        #aggregate features using the normalized adjacency matrix
        z = torch.spmm(a_norm, support)

        return z


if __name__ == "__main__":

    #seed
    torch.manual_seed(0)

    dataset, data = load_cora()

    a_norm = get_a_norm(data)
    a_norm_torch = scipy_to_torch(a_norm)
    x = data.x

    #fefine input and output dimensions
    in_features = data.num_node_features
    out_features = 16

    #instantiate the GCN layer
    layer = GCNLayer(in_features, out_features)

    #perform a forward pass
    z = layer(x, a_norm_torch)

    print("GCN layer information:")
    print("Input features:", in_features)
    print("Output features:", out_features)

    print("\nTensor shapes:")
    print("Feature matrix X:", x.shape)
    print("Normalized adjacency matrix:", a_norm_torch.shape)
    print("Weight matrix W:", layer.W.shape)
    print("Output matrix Z:", z.shape)

    print("\nFirst 5 nodes and first 5 output features:")
    print(z[:5, :5])

    #verify the output
    assert z.shape == (data.num_nodes, out_features)
    assert torch.isfinite(z).all()

    print("\nOutput shape verified successfully.")
    print("All output values are finite.")