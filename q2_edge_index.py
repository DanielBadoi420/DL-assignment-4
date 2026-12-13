from q1_dataset import load_cora


def check_reverse_edges(edge_index):


    #convert the edge index into a set of tuples
    edges = set(map(tuple, edge_index.t().tolist()))

    #find edges without a reverse edge
    missing_reverse_edges = []

    for i, j in edges:
        if (j, i) not in edges:
            missing_reverse_edges.append((i, j))

    #count unique undirected edges
    undirected_edges = {
        (min(i, j), max(i, j)) for i, j in edges
    }

    return missing_reverse_edges, len(undirected_edges)


if __name__ == "__main__":

    dataset, data = load_cora()

    edge_index = data.edge_index

    #inspect the edge index
    print("Edge index shape:", edge_index.shape)

    print("\nFirst 10 edges:")
    print(edge_index[:, :10])

    #check reverse edges
    missing_edges, unique_edges = check_reverse_edges(edge_index)

    print("\nEdge information:")
    print("Total stored edges:", data.num_edges)
    print("Missing reverse edges:", len(missing_edges))
    print("Unique undirected edges:", unique_edges)

    print("\nAll edges have a reverse edge:",
          len(missing_edges) == 0)

    #gerify using PyTorch Geometric
    print("Graph is undirected:", data.is_undirected())