import csv
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch import nn

from q1_dataset import load_cora
from q5_normalization import get_a_norm
from q6_sparse_conversion import scipy_to_torch
from q8_gcn_model import GCN


@torch.no_grad()
def accuracy(model, data, a_norm, mask):
    """
    Compute classification accuracy for a given node mask.
    """

    model.eval()
    logits = model(data.x, a_norm)
    predictions = logits[mask].argmax(dim=1)
    correct = predictions == data.y[mask]

    return correct.float().mean().item()


def train_model(dataset, data, a_norm, lr, epochs=100):
    """
    Train a two-layer GCN using a given learning rate.
    """

    #seed
    torch.manual_seed(0)

    #initialize the model
    model = GCN(
        in_features=data.num_node_features,
        hidden_features=32,
        out_features=dataset.num_classes
    )

    #optimizer
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=lr,
        weight_decay=5e-4
    )

    #loss function
    criterion = nn.CrossEntropyLoss()
    history = []

    for epoch in range(1, epochs + 1):

        model.train()

        #reset gradients
        optimizer.zero_grad()
        #forward pass on the entire graph
        logits = model(data.x, a_norm)

        #xompute mean loss
        loss = criterion(
            logits[data.train_mask],
            data.y[data.train_mask]
        )

        #backproagation
        loss.backward()

        #update model parameters
        optimizer.step()

        #evaluate validation accuracy
        val_acc = accuracy(
            model,
            data,
            a_norm,
            data.val_mask
        )

        #save results for this epoch
        history.append(
            (epoch, loss.item(), val_acc)
        )

        #display progress
        if epoch == 1 or epoch % 10 == 0:
            print(
                f"Epoch {epoch:03d} | "
                f"Training loss: {loss.item():.4f} | "
                f"Validation accuracy: {val_acc:.2%}"
            )

    return model, history


def save_history(history, filename):
    """
    Save the training history to a CSV file.
    """

    with open(filename, "w", newline="") as file:

        writer = csv.writer(file)

        writer.writerow([
            "epoch",
            "training_loss",
            "validation_accuracy"
        ])

        writer.writerows(history)


def plot_results(history, output_dir):
    """
    Generate monochrome training and validation plots.
    """

    epochs = [row[0] for row in history]
    losses = [row[1] for row in history]
    accuracies = [row[2] * 100 for row in history]

    #training loss
    plt.figure(figsize=(7, 4))

    plt.plot(
        epochs,
        losses,
        color="black",
        linewidth=1.5
    )

    plt.xlabel("Epoch")
    plt.ylabel("Training loss")
    plt.xlim(1, 100)
    plt.grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()

    plt.savefig(
        output_dir / "training_loss.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    #validation accuracy
    plt.figure(figsize=(7, 4))

    plt.plot(
        epochs,
        accuracies,
        color="black",
        linewidth=1.5
    )

    plt.xlabel("Epoch")
    plt.ylabel("Validation accuracy (%)")
    plt.xlim(1, 100)
    plt.grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()

    plt.savefig(
        output_dir / "validation_accuracy.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


if __name__ == "__main__":

    torch.set_num_threads(2)
    output_dir = Path("results_q9")
    output_dir.mkdir(exist_ok=True)
    dataset, data = load_cora()
    a_norm = get_a_norm(data)
    a_norm = scipy_to_torch(a_norm)

    #display the dataset splits
    print("Dataset splits:")
    print("Training nodes:", data.train_mask.sum().item())
    print("Validation nodes:", data.val_mask.sum().item())
    print("Test nodes:", data.test_mask.sum().item())

    #learning rates
    learning_rates = [0.001, 0.005, 0.01, 0.02]

    results = []

    best_val_acc = -1.0
    best_lr = None
    best_model = None
    best_history = None

    #run the learning rate experiments
    for lr in learning_rates:

        print("\n" + "=" * 50)
        print(f"Learning rate: {lr}")
        print("=" * 50)

        model, history = train_model(
            dataset,
            data,
            a_norm,
            lr,
            epochs=100
        )

        final_loss = history[-1][1]
        final_val_acc = history[-1][2]

        results.append(
            (lr, final_loss, final_val_acc)
        )

        #save the history of the current experiment
        save_history(
            history,
            output_dir / f"history_lr_{lr}.csv"
        )

        #select the best model
        if final_val_acc > best_val_acc:

            best_val_acc = final_val_acc
            best_lr = lr
            best_model = model
            best_history = history

    #display the learning rate comparison
    print("\n" + "=" * 50)
    print("Learning rate comparison")
    print("=" * 50)

    for lr, loss, val_acc in results:

        print(
            f"LR: {lr:<6} | "
            f"Loss: {loss:.4f} | "
            f"Validation accuracy: {val_acc:.2%}"
        )

    #evaluate the selected model on the test set
    test_acc = accuracy(
        best_model,
        data,
        a_norm,
        data.test_mask
    )

    #display the final results
    print("\n" + "=" * 50)
    print("Final results")
    print("=" * 50)

    print("Best learning rate:", best_lr)
    print(f"Final training loss: {best_history[-1][1]:.4f}")
    print(f"Validation accuracy: {best_val_acc:.2%}")
    print(f"Test accuracy: {test_acc:.2%}")

    #save the learning rate comparison
    with open(
        output_dir / "learning_rate_comparison.csv",
        "w",
        newline=""
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "learning_rate",
            "final_training_loss",
            "validation_accuracy"
        ])

        writer.writerows(results)

    #save the final results
    with open(
        output_dir / "final_results.csv",
        "w",
        newline=""
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "best_learning_rate",
            "training_loss",
            "validation_accuracy",
            "test_accuracy"
        ])

        writer.writerow([
            best_lr,
            best_history[-1][1],
            best_val_acc,
            test_acc
        ])

    #generate plots
    plot_results(best_history, output_dir)

    print("\nResults and plots saved in results_q9.")