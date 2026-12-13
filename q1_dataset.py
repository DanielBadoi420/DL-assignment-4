from torch_geometric.datasets import Planetoid


def load_cora():
    """
    Load the Cora citation network.
    """

    dataset = Planetoid(
        root="data/Planetoid",
        name="Cora"
    )

    data = dataset[0]

    return dataset, data


if __name__ == "__main__":

    dataset, data = load_cora()

    #display the complete data object
    print("Cora dataset:")
    print(data)

    #graph properties
    print("\nGraph properties:")
    print("Number of nodes:", data.num_nodes)
    print("Number of edges:", data.num_edges)
    print("Number of node features:", data.num_node_features)
    print("Number of classes:", dataset.num_classes)

    #inspect the tensor dimensions
    print("\nTensor shapes:")
    print("Feature matrix:", data.x.shape)
    print("Edge index:", data.edge_index.shape)
    print("Labels:", data.y.shape)