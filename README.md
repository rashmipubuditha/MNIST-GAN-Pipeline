# MNIST-GAN-Pipeline

End-to-end deliverable : Train a GAN on MNIST, use the generator to build a curated fake digit dataset, train a CNN classifier, and evaluate classification error on real vs. fake samples.

---

## 1. Repository layout

```
GAN_MNIST/
├── README.md                  # this file
├── work.ipynb                 # main Colab notebook (run end-to-end on GPU)
├── answers.md                 # written quiz responses (Q2, Q5, Q10, Q11)
│
├── G.pkl                      # trained Generator      (produced by notebook)
├── D.pkl                      # trained Discriminator  (produced by notebook)
├── C.pkl                      # trained Classifier     (produced by notebook)
├── grid_100.png               # 10x10 grid of generator samples (Q4)
│
└── Fake_Digits/               # curated S1 dataset
    ├── 0/
    │   ├── 057.png            # <index>.png  (index = candidate-pool position)
    │   ├── 057.txt            # matching latent z, same index
    │   ├── 132.png
    │   ├── 132.txt
    │   └── ... (10 image+latent pairs per class)
    ├── 1/  ...
    ...
    └── 9/  ...
```

Files marked _(produced by notebook)_ are emitted when `work.ipynb` is run top-to-bottom in Colab. The repo as checked in only contains source files; trained artifacts arrive after a Colab run.

---

## 2. How to run

The notebook is intended for **Google Colab with a GPU runtime** (Runtime -> Change runtime type -> T4 GPU).

1. Open `work.ipynb` in Colab.
2. Run the install cell (installs `torch`, `torchvision`, `matplotlib` if missing -- normally pre-installed in Colab).
3. Run all cells in order. End-to-end runtime is roughly 25-40 minutes on a free T4.

A CPU run is technically supported but will be very slow (multiple hours for GAN training).

---

## 3. Plan summary

### Part 1 -- GAN on MNIST

- **Generator G**: latent `z` in R^100 -> Linear -> reshape -> 3x ConvTranspose2d (BatchNorm + ReLU) -> Tanh -> 1x28x28 image.
- **Discriminator D**: 1x28x28 -> 3x Conv2d (LeakyReLU 0.2, Dropout) -> Linear -> Sigmoid.
- Loss: BCE. Optimizer: Adam (lr=2e-4, beta1=0.5, beta2=0.999). Batch 128. ~30 epochs.
- Per-epoch logging of D real-accuracy, D fake-accuracy, and G loss (for quiz Q3).
- Saved as `G.pkl` and `D.pkl` via `pickle.dump`.

### Part 2 -- Fake_Digits (S1)

- Sample ~1000 candidates from G.
- Run candidates through trained classifier C; keep the top 10 per predicted class by softmax confidence (100 total, class-balanced).
- Each kept sample saves (named `<index>.ext`, where `<index>` is the sample's zero-padded position in the candidate pool, e.g. `057`):
  - `<index>.png` -- 28x28 grayscale image
  - `<index>.txt` -- the 100-d z vector that produced it (one float per line), same index as its image
- Files placed in class subfolders so `torchvision.datasets.ImageFolder` can load it directly.

### Part 3 -- Classifier C + evaluation

- Simple CNN: 2x (Conv -> ReLU -> MaxPool) -> Flatten -> FC -> FC(10) -> log_softmax.
- Trained with CE loss, Adam, ~10 epochs on MNIST train; per-epoch train accuracy logged (Q6).
- Reported metrics:
  - Full MNIST test-set accuracy (Q7)
  - Error % on **S0**: 100 random real MNIST test images (Q8)
  - Error % on **S1**: the 100 curated fakes (Q9)
- Saved as `C.pkl`.

---

## 4. Design choices at a glance

| Decision        | Choice                          | Reason                                                                |
| --------------- | ------------------------------- | --------------------------------------------------------------------- |
| GAN family      | DCGAN                           | Strong baseline for MNIST, stable training, well-understood           |
| Latent dim      | 100 (spec)                      | Required by assignment                                                |
| Image range     | [-1, 1] via Tanh                | Standard for DCGAN; matches input normalization                       |
| Optimizer       | Adam, lr=2e-4, beta1=0.5        | Original DCGAN recipe; converges reliably                             |
| Batch size      | 128                             | Good throughput on T4 without VRAM pressure                           |
| Epochs (GAN)    | 30                              | Enough for crisp digits without diminishing returns                   |
| Curation method | Top-k per class by C confidence | Reproducible, no manual labeling; trade-off accepted vs. hand-picking |
| Classifier      | 2-conv CNN                      | Light, fast, well above 99% on MNIST -- avoids confounding evaluation |

---

### Zip contents checklist

After the zip is built it should contain:

- [ ] `work.ipynb`
- [ ] `README.md`
- [ ] `answers.md` (with all `<fill in after running>` placeholders replaced)
- [ ] `G.pkl`, `D.pkl`, `C.pkl`
- [ ] `grid_100.png`
- [ ] `gan_training_log.csv`, `classifier_training_log.csv`
- [ ] `Fake_Digits/0/` … `Fake_Digits/9/`, each with 10 `<index>.png` + 10 `<index>.txt` pairs (200 files in total under `Fake_Digits/`)
