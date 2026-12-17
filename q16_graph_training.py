import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch import nn

from q11_proteins_dataset import load_proteins
from q12_dataset_splits import split_dataset
from q14_graphs_batch import prepare_graphs_batch
from q15_graph_classifier import GraphClassifier, scatter


def make_batch(dataset, device):
    return tuple(t.to(device) for t in prepare_graphs_batch(dataset))


@torch.no_grad()
def accuracy(model, data):
    model.eval()
    a_norm, x, batch, y = data
    logits = model(x, a_norm, batch)
    predictions = torch.sigmoid(logits) > 0.5
    return (predictions == y).sum().item() / y.numel()


def train_model(model, train_data, valid_data, epochs):
    a_norm, x, batch, y = train_data
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.BCEWithLogitsLoss()
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        logits = model(x, a_norm, batch)
        loss = criterion(logits, y)
        if not torch.isfinite(loss):
            raise ValueError(f"Non-finite training loss at epoch {epoch}.")
        loss.backward()
        optimizer.step()

        val_acc = accuracy(model, valid_data)
        history.append((epoch, loss.item(), val_acc))

        if epoch in (1, 10, 100, epochs) or epoch % 250 == 0:
            print(f"Epoch {epoch:04d} | Training loss: {loss.item():.4f} | "
                  f"Validation accuracy: {val_acc:.2%}", flush=True)

    return history


def save_latex_table(history, test_acc, filename):
    last_epoch = history[-1][0]
    best_epoch = max(history, key=lambda row: row[2])[0]
    milestones = {1, min(500, last_epoch), best_epoch, last_epoch}
    with filename.open("w", encoding="utf-8") as file:
        print(r"\begin{tabular}{rccc}", file=file)
        print(r"\toprule", file=file)
        print(r"Epoch & Training loss & Validation & Test \\", file=file)
        print(r"\midrule", file=file)
        for epoch, loss, val_acc in history:
            if epoch not in milestones:
                continue
            mark = r"$^{*}$" if epoch == best_epoch else ""
            test = rf"{100 * test_acc:.2f}\%" if epoch == last_epoch else "--"
            print(rf"{epoch}{mark} & {loss:.4f} & {100 * val_acc:.2f}\% & {test} \\",
                  file=file)
        print(r"\bottomrule", file=file)
        print(r"\end{tabular}", file=file)


def save_results(history, test_acc, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    epochs, losses, accuracies = zip(*history)
    best_epoch, _, best_acc = max(history, key=lambda row: row[2])
    with (output_dir / "history.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["epoch", "training_loss", "validation_accuracy"])
        writer.writerows(history)

    with (output_dir / "final_results.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["epochs", "training_loss", "validation_accuracy",
                         "test_accuracy", "best_epoch", "best_validation_accuracy"])
        writer.writerow([epochs[-1], losses[-1], accuracies[-1], test_acc,
                         best_epoch, best_acc])

    save_latex_table(history, test_acc, output_dir / "q16_metrics.tex")

    curves = [
        ("training_loss", losses, "Training loss"),
        ("validation_accuracy", [100 * a for a in accuracies],
         "Validation accuracy (%)"),
    ]
    for name, values, ylabel in curves:
        fig, ax = plt.subplots(figsize=(6, 3.8))
        ax.plot(epochs, values, color="black", linewidth=1.1)
        ax.set(xlabel="Epoch", ylabel=ylabel, xlim=(1, max(2, epochs[-1])))
        ax.tick_params(labelsize=11)
        ax.xaxis.label.set_size(13)
        ax.yaxis.label.set_size(13)
        ax.grid(True, linestyle="--", alpha=0.35)
        fig.tight_layout()
        fig.savefig(output_dir / f"q16_{name}.png", dpi=300)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Graph classification on PROTEINS")
    parser.add_argument("--epochs", type=int, default=5000)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--output-dir", type=Path, default=Path("results_q16"))
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device cpu.")

    torch.set_num_threads(2)
    device = torch.device(args.device)
    dataset = load_proteins()
    train_dataset, valid_dataset, test_dataset = split_dataset(dataset)
    print("Device:", device)
    print("Pooling implementation:", scatter.__module__)
    print("Graphs (train, validation, test):",
          len(train_dataset), len(valid_dataset), len(test_dataset))

    train_data = make_batch(train_dataset, device)
    valid_data = make_batch(valid_dataset, device)

    torch.manual_seed(0)
    model = GraphClassifier(dataset.num_node_features, 32, dataset.num_classes)
    model = model.to(device)
    history = train_model(model, train_data, valid_data, args.epochs)

    test_data = make_batch(test_dataset, device)
    test_acc = accuracy(model, test_data)
    best_epoch, _, best_acc = max(history, key=lambda row: row[2])
    print(f"Peak validation accuracy: {best_acc:.2%} (first at epoch {best_epoch})")
    print(f"Final training loss: {history[-1][1]:.4f}")
    print(f"Final validation accuracy: {history[-1][2]:.2%}")
    print(f"Final test accuracy: {test_acc:.2%}")
    save_results(history, test_acc, args.output_dir)
    print("Results saved in:", args.output_dir)


if __name__ == "__main__":
    main()
