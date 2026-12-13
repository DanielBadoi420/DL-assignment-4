import torch
from torch import nn

from q1_dataset import load_cora
from q5_normalization import get_a_norm
from q6_sparse_conversion import scipy_to_torch
from q7_gcn_layer import GCNLayer


class GCN(nn.Module):


    def __init__(self, in_features, hidden_features, out_features):
        super().__init__()

        #first graph convolutional layer
        self.gcn1 = GCNLayer(in_features, hidden_features)

        #second graph convolutional layer
        self.gcn2 = GCNLayer(hidden_features, out_features)

    def forward(self, x, a_norm):

        #first graph convolution followed by ReLU
        hidden = torch.relu(self.gcn1(x, a_norm))

        #second graph convolution
        output = self.gcn2(hidden, a_norm)

        return output


if __name__ == "__main__":

    #seed
    torch.manual_seed(0)
    dataset, data = load_cora()

    #normalized adjacency matrix
    a_norm = get_a_norm(data)

    #sparse PyTorch tensor
    a_norm_torch = scipy_to_torch(a_norm)

    #model dimensions
    in_features = data.num_node_features
    hidden_features = 32
    out_features = dataset.num_classes

    #GCN model
    model = GCN(
        in_features,
        hidden_features,
        out_features
    )

    #forward pass
    with torch.no_grad():
        output = model(data.x, a_norm_torch)

    #display model architecture
    print("GCN architecture:")
    print(model)

    #display model dimensions
    print("\nModel dimensions:")
    print("Input features:", in_features)
    print("Hidden features:", hidden_features)
    print("Output features:", out_features)

    #display tensor shapes
    print("\nTensor shapes:")
    print("Input matrix X:", data.x.shape)
    print("Normalized adjacency matrix:", a_norm_torch.shape)
    print("First weight matrix:", model.gcn1.W.shape)
    print("Second weight matrix:", model.gcn2.W.shape)
    print("Output matrix Z:", output.shape)

    #count trainable parameters
    total_parameters = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )

    print("\nTrainable parameters:", total_parameters)

    print("\nOutput logits for the first 5 nodes:")
    print(output[:5])

    assert output.shape == (data.num_nodes, dataset.num_classes)
    assert torch.isfinite(output).all()

    print("\nOutput shape verified successfully.")
    print("All output values are finite.")