from q1_dataset import load_cora


def calculate_split_statistics(data):


    total_nodes = data.num_nodes

    #count the nodes in each split
    train_nodes = data.train_mask.sum().item()
    val_nodes = data.val_mask.sum().item()
    test_nodes = data.test_mask.sum().item()

    assigned_mask = (
        data.train_mask |
        data.val_mask |
        data.test_mask
    )

    unassigned_nodes = (~assigned_mask).sum().item()

    #total number of nodes in three splits
    total_split_nodes = train_nodes + val_nodes + test_nodes

    #calculate percentages
    train_percentage = 100 * train_nodes / total_nodes
    val_percentage = 100 * val_nodes / total_nodes
    test_percentage = 100 * test_nodes / total_nodes

    unassigned_percentage = (
        100 * unassigned_nodes / total_nodes
    )

    #training labels relative to all three splits
    train_split_percentage = (
        100 * train_nodes / total_split_nodes
    )

    #training labels relative to validation and test labels
    train_to_eval_percentage = (
        100 * train_nodes / (val_nodes + test_nodes)
    )

    #training labels
    train_to_val_percentage = (
        100 * train_nodes / val_nodes
    )

    train_to_test_percentage = (
        100 * train_nodes / test_nodes
    )

    #display the results
    print("Cora dataset statistics:")
    print("Total number of nodes:", total_nodes)

    print("\nDataset splits:")

    print(
        f"Training nodes: {train_nodes} "
        f"({train_percentage:.2f}%)"
    )

    print(
        f"Validation nodes: {val_nodes} "
        f"({val_percentage:.2f}%)"
    )

    print(
        f"Test nodes: {test_nodes} "
        f"({test_percentage:.2f}%)"
    )

    print(
        f"Nodes outside the masks: {unassigned_nodes} "
        f"({unassigned_percentage:.2f}%)"
    )

    print("\nLabel proportions:")

    print(
        "Total nodes in the three splits:",
        total_split_nodes
    )

    print(
        f"Training / all split nodes: "
        f"{train_split_percentage:.2f}%"
    )

    print(
        f"Training / validation and test: "
        f"{train_to_eval_percentage:.2f}%"
    )

    print(
        f"Training / validation: "
        f"{train_to_val_percentage:.2f}%"
    )

    print(
        f"Training / test: "
        f"{train_to_test_percentage:.2f}%"
    )

    #verify that the masks do not overlap
    assert not (data.train_mask & data.val_mask).any()
    assert not (data.train_mask & data.test_mask).any()
    assert not (data.val_mask & data.test_mask).any()
    assert total_split_nodes + unassigned_nodes == total_nodes

    print("\nAll split checks passed successfully.")


if __name__ == "__main__":

    dataset, data = load_cora()

    calculate_split_statistics(data)