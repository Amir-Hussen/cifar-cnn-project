
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

@torch.no_grad()
def accuracy(pred_logits: torch.Tensor, targets: torch.Tensor) -> float:
    """Vectorized top-1 accuracy (0..100)."""
    preds = pred_logits.argmax(dim=1)
    return (preds == targets).float().mean().item() * 100.0

def plot_curves(losses, acc_tr, acc_ts, out_dir: str):
    import os
    out_dir = "assets/figures"
    os.makedirs(out_dir, exist_ok=True)
    epochs = range(len(losses))
    fig = plt.figure(figsize=(10, 8))
    ax1 = plt.subplot(2, 1, 1)
    ax1.plot(epochs, losses)
    ax1.set(xlabel='Epoch', ylabel='Loss', title='Loss over Epochs')
    ax2 = plt.subplot(2, 1, 2)
    ax2.plot(epochs, acc_tr, label='Train Acc')
    ax2.plot(epochs, acc_ts, label='Test Acc')
    ax2.set(xlabel='Epoch', ylabel='Accuracy (%)', title='Accuracy over Epochs')
    ax2.legend(loc='lower right')
    fig.tight_layout(pad=2.0)
    fig.savefig(f"{out_dir}/loss_acc.png", dpi=150)
    plt.close(fig)

@torch.no_grad()
def confusion_matrix_fig(pred_logits: torch.Tensor, targets: torch.Tensor, num_classes: int, out_path: str):
    preds = pred_logits.argmax(dim=1).cpu().numpy()
    targs = targets.cpu().numpy()
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(targs, preds):
        cm[t, p] += 1
    cm_norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    fig = plt.figure(figsize=(10, 8))
    sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Blues')
    plt.title('Confusion Matrix (row-normalized)')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
