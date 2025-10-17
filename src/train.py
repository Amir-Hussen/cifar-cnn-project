
import argparse
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .dataset import NPYImageDataset
from .model import SimpleCNN
from .metrics import accuracy, plot_curves, confusion_matrix_fig

def get_args():
    p = argparse.ArgumentParser()
    p.add_argument('--data-dir', type=str, required=True, help='Directory containing *.npy files')
    p.add_argument('--epochs', type=int, default=50)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--lr', type=float, default=0.05)
    p.add_argument('--weight-decay', type=float, default=1e-4)
    p.add_argument('--num-workers', type=int, default=2)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--save-dir', type=str, default='outputs')
    return p.parse_args()

def main():
    args = get_args()
    torch.manual_seed(args.seed)

    train_images = os.path.join(args.data_dir, 'training_data.npy')
    train_labels = os.path.join(args.data_dir, 'training_label.npy')
    test_images  = os.path.join(args.data_dir, 'test_data.npy')
    test_labels  = os.path.join(args.data_dir, 'test_label.npy')

    train_set = NPYImageDataset(train_images, train_labels, normalize=True)
    test_set  = NPYImageDataset(test_images, test_labels, normalize=True)

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    full_train_loader = DataLoader(train_set, batch_size=len(train_set), shuffle=False, num_workers=0)
    test_loader  = DataLoader(test_set, batch_size=len(test_set), shuffle=False, num_workers=0)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = SimpleCNN(num_classes=10).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, momentum=0.9)
    scheduler = torch.optim.lr_scheduler.PolynomialLR(optimizer, total_iters=args.epochs, power=1.0)

    os.makedirs(args.save_dir, exist_ok=True)

    losses, acc_tr, acc_ts = [], [], []

    for epoch in range(args.epochs):
        model.train()
        running_loss = 0.0
        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)                # y is int64 targets
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        scheduler.step()
        epoch_loss = running_loss / max(1, len(train_loader))
        losses.append(epoch_loss)

        # Full-batch eval for train/test accuracy
        model.eval()
        with torch.no_grad():
            x_tr, y_tr = next(iter(full_train_loader))
            x_ts, y_ts = next(iter(test_loader))
            x_tr, y_tr = x_tr.to(device), y_tr.to(device)
            x_ts, y_ts = x_ts.to(device), y_ts.to(device)
            logits_tr = model(x_tr)
            logits_ts = model(x_ts)
            acc_tr.append(accuracy(logits_tr, y_tr))
            acc_ts.append(accuracy(logits_ts, y_ts))

        print(f"Epoch {epoch:03d} | Loss {epoch_loss:.4f} | Train Acc {acc_tr[-1]:.2f}% | Test Acc {acc_ts[-1]:.2f}%")
    confusion_path = os.path.join(args.save_dir, 'confusion_matrix.png')
    confusion_matrix_fig(logits_ts, y_ts, num_classes=10, out_path=confusion_path)
    # Save artifacts
    ckpt_path = os.path.join(args.save_dir, 'CIFAR_classifier.pth')
    torch.save(model.state_dict(), ckpt_path)
    plot_curves(losses, acc_tr, acc_ts, args.save_dir)
    confusion_path = os.path.join(args.save_dir, 'confusion_matrix.png')
    confusion_matrix_fig(logits_ts, y_ts, num_classes=10, out_path=confusion_path)
    print('Training complete. Artifacts saved under', args.save_dir)

if __name__ == '__main__':
    main()
