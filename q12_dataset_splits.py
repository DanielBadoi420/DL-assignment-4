import torch

from q11_proteins_dataset import load_proteins


def split_dataset(dataset):
    """
    Split the dataset into training, validation and test sets
    using an 80/10/10 split.
    """

    #seed
    torch.random.manual_seed(0)
    indices = torch.randperm(len(dataset))

    #calculate the split boundaries
    train_end = int(0.8 * len(dataset))
    valid_end = int(0.9 * len(dataset))

    #extract indices for each split
    train_indices = indices[:train_end]
    valid_indices = indices[train_end:valid_end]
    test_indices = indices[valid_end:]

    #create datasets
    train_dataset = dataset[train_indices]
    valid_dataset = dataset[valid_indices]
    test_dataset = dataset[test_indices]

    return train_dataset, valid_dataset, test_dataset


if __name__ == "__main__":

    dataset = load_proteins()
    train_dataset, valid_dataset, test_dataset = split_dataset(
        dataset
    )

    #display dataset sizes
    print("Dataset splits:")
    print("Total number of graphs:", len(dataset))
    print("Training graphs:", len(train_dataset))
    print("Validation graphs:", len(valid_dataset))
    print("Test graphs:", len(test_dataset))

    #calculate percentages
    train_percentage = 100 * len(train_dataset) / len(dataset)
    valid_percentage = 100 * len(valid_dataset) / len(dataset)
    test_percentage = 100 * len(test_dataset) / len(dataset)

    print("\nSplit percentages:")
    print(f"Training: {train_percentage:.2f}%")
    print(f"Validation: {valid_percentage:.2f}%")
    print(f"Testing: {test_percentage:.2f}%")

    #display first five original indices of each split
    print("\nFirst 5 indices of each split:")

    print("Training:", train_dataset.indices()[:5])
    print("Validation:", valid_dataset.indices()[:5])
    print("Testing:", test_dataset.indices()[:5])

    #convert original indices to sets
    train_indices = set(train_dataset.indices())
    valid_indices = set(valid_dataset.indices())
    test_indices = set(test_dataset.indices())

    #checkthe splits do not overlap
    assert train_indices.isdisjoint(valid_indices)
    assert train_indices.isdisjoint(test_indices)
    assert valid_indices.isdisjoint(test_indices)

    #checkevery graph is included
    all_indices = train_indices | valid_indices | test_indices

    assert all_indices == set(range(len(dataset)))

    print("\nAll dataset splits are mutually exclusive.")
    print("All graphs are included in the splits.")