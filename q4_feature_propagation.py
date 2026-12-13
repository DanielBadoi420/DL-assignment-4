import numpy as np

from q1_dataset import load_cora
from q3_sparse_matrices import build_matrices


def propagate_features(data, node=0):


    a, d = build_matrices(data)

    neighbours = a.tocsr().getrow(node).indices
    nodes = np.append(node, neighbours)

    #update degrees
    degrees = d.diagonal() + 1.0

    #normalized contribution of each node
    weights = 1.0 / np.sqrt(
        degrees[node] * degrees[nodes]
    )

    x = data.x.cpu().numpy()
    aggregated_features = weights @ x[nodes]

    return neighbours, nodes, weights, aggregated_features


if __name__ == "__main__":

    dataset, data = load_cora()

    node = 0

    neighbours, nodes, weights, features = propagate_features(
        data, node
    )

    print("Selected node:", node)
    print("Neighbours:", neighbours)
    print("Number of neighbours:", len(neighbours))

    print("\nNodes including the self-loop:")
    print(nodes)

    print("\nNormalized contributions:")

    for node_id, weight in zip(nodes, weights):
        print(f"Node {node_id}: {weight:.6f}")

    print("\nAggregated feature vector shape:", features.shape)

    print("\nFirst 10 aggregated features:")
    print(features[:10])