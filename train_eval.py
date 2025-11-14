
import time
import numpy as np
from tqdm import tqdm
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
import matplotlib.pyplot as plt

from utils import format_time


def build_classifiers():
    return {
        "SVC": SVC(kernel="rbf", probability=True, C=1.0, gamma="scale", random_state=42),
        "KNN": KNeighborsClassifier(n_neighbors=3, n_jobs=-1),
        "RF": RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
        "GNB": GaussianNB(),
        "GB":  GradientBoostingClassifier(random_state=42),
        "DT":  DecisionTreeClassifier(random_state=42),
        "MLP": MLPClassifier(hidden_layer_sizes=(100,), max_iter=300, random_state=42),
    }


def _write_log(log_file, line):
    if log_file is None:
        return
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(line.rstrip() + "\n")


def train_cnn_for_fold(
    X_tr,
    y_tr,
    n_classes,
    device,
    epochs,
    batch_size,
    lr,
    weight_decay,
    dropout,
    verbose_every=0,
    log_file=None,
):

    from model import CNNBonn

    model = CNNBonn(n_classes=n_classes, dropout=dropout).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.CrossEntropyLoss()

    ds = TensorDataset(
        torch.from_numpy(X_tr).float().unsqueeze(1),  # (N,1,4097)
        torch.from_numpy(y_tr).long(),
    )
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False)

    losses = []
    accuracies = []

    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        steps = 0
        correct = 0
        total = 0

        for step, (xb, yb) in enumerate(dl, start=1):
            xb = xb.to(device)
            yb = yb.to(device)

            opt.zero_grad()
            logits, _ = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()

            epoch_loss += loss.item()
            steps += 1

            # training accuracy
            preds = torch.argmax(logits, dim=1)
            correct += (preds == yb).sum().item()
            total += yb.size(0)

            if verbose_every and (step % verbose_every == 0):
                line = f"  batch {step}: loss={loss.item():.4f}"
                print(line)
                _write_log(log_file, line)

        epoch_loss /= max(1, steps)
        epoch_acc = 100.0 * correct / max(1, total)

        elapsed = time.time() - t0
        line = (
            f"Epoch {epoch}/{epochs} — loss={epoch_loss:.4f} — "
            f"acc={epoch_acc:.2f}% — steps={steps} — elapsed={elapsed:.1f}s — lr={lr:.2e}"
        )
        print(line)
        _write_log(log_file, line)

        losses.append(epoch_loss)
        accuracies.append(epoch_acc)

    return model, losses, accuracies


def plot_training_curve(losses, out_png):


    plt.figure()
    plt.plot(range(1, len(losses) + 1), losses)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training Loss")
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close()
