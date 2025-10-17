# CIFAR-like CNN Classifier (PyTorch)
**Author:** [Amir-Hussen](https://github.com/Amir-Hussen)  
A compact, clean PyTorch project for image classification on CIFAR-style `.npy` datasets.  

---

## ✨ Highlights
- **SimpleCNN** with 3 conv blocks + dropout → 500-dim MLP → 10-way logits
- **Correct training setup**: `CrossEntropyLoss` on logits (no softmax in `forward`)
- **NPY dataset** loader that accepts `(N, H, W, 3)` images and integer labels
- **Metrics & plots**: accuracy, loss curves, normalized confusion matrix
- **No clutter**: tidy structure, `.gitignore`, and basic `requirements.txt`

---

## 📦 Project layout
```
cifar_cnn_project/
  ├─ src/
  │   ├─ dataset.py      # NPYImageDataset
  │   ├─ model.py        # SimpleCNN
  │   ├─ metrics.py      # accuracy + plots
  │   └─ train.py        # CLI training script
  ├─ scripts/
  │   └─ run.sh          # example Linux/macOS runner
  ├─ requirements.txt
  ├─ README.md
  └─ .gitignore
```
Artifacts (checkpoints/plots) are saved under `outputs/`.

---

## 📊 Expected data (NPY files)
Place these in a local `data/` folder (ignored by git). Shapes shown are typical for CIFAR-10 size images (32×32).

| File | Shape | Dtype | Notes |
|---|---|---|---|
| `training_data.npy` | `(N_train, H, W, 3)` | `uint8` or `float32` | Channel-last images. Scaled to `[0,1]` if `uint8` |
| `training_label.npy` | `(N_train,)` | `int` in `[0..9]` | Class IDs |
| `test_data.npy` | `(N_test, H, W, 3)` | `uint8` or `float32` | — |
| `test_label.npy` | `(N_test,)` | `int` in `[0..9]` | — |

> If your images are already `float32` in `[0,1]`, the loader keeps them as-is. Otherwise it divides by 255.  
> If your images are **channel-first** `(N, 3, H, W)`, convert once: `np.moveaxis(imgs, 1, -1)`.

---
## Results

![Loss & Accuracy](assets/figures/loss_acc.png)
![Confusion Matrix](assets/figures/confusion_matrix.png)

