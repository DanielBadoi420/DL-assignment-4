from torch_geometric.datasets import TUDataset


def load_proteins():
    """
    Load the PROTEINS graph classification dataset.
    """

    dataset = TUDataset(
        root="data/TU",
        name="PROTEINS",
        use_node_attr=True
    )

    return dataset


if __name__ == "__main__":

    dataset = load_proteins()
    #eneral dataset information
    print("PROTEINS dataset:")
    print("Number of graphs:", len(dataset))
    print("Number of classes:", dataset.num_classes)
    print("Number of node features:", dataset.num_node_features)

    protein = dataset[0]

    print("\nFirst protein graph:")
    print(protein)

    #inspect the selected graph
    print("\nGraph properties:")
    print("Number of nodes:", protein.num_nodes)
    print("Number of edges:", protein.num_edges)
    print("Label:", protein.y.item())
    print("Features per node:", protein.num_node_features)

    #inspect tensor dimensions
    print("\nTensor shapes:")
    print("Feature matrix:", protein.x.shape)
    print("Edge index:", protein.edge_index.shape)
    print("Label tensor:", protein.y.shape)

    #check graph
    print("\nAdditional graph information:")
    print("Is undirected:", protein.is_undirected())
    print("Has self-loops:", protein.has_self_loops())

    #inspect the first five node feature vectors
    print("\nFirst 5 node feature vectors:")
    print(protein.x[:5])

    #inspect the first ten edges
    print("\nFirst 10 edges:")
    print(protein.edge_index[:, :10])

    #interpret the graph label
    if protein.y.item() == 0:
        print("\nThe selected protein is an enzyme.")
    else:
        print("\nThe selected protein is not an enzyme.")