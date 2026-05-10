# Image Captioning — VGG16 + LSTM on Flickr8k

Automatic image captioning system using a **VGG16 encoder** and **LSTM decoder**, trained and evaluated on the [Flickr8k dataset](https://www.kaggle.com/datasets/adityajn105/flickr8k). A Flask web application serves real-time captions for any uploaded image.

The model follows a **merge-based encoder–decoder** design: VGG16 extracts a 4,096-dimensional feature vector from each image, which is projected into a shared 256-dimensional space and fused (via element-wise addition) with the LSTM's partial-caption encoding at every decoding step. This clean separation of the visual and language branches makes the architecture easy to analyse and extend.

---

## Architecture

```
Image (224×224×3)
       │
   VGG16 (frozen, ImageNet weights)
       │  fc2 layer → 4096-dim vector
       │
   BatchNorm → Dense(256, relu) → BatchNorm
       │                                     ← Image Branch
     Add
       │                                     ← Sequence Branch
   Embedding(8779, 256) ← Token IDs
       │
   LSTM(256)
       │
    Dense(256, relu)
       │
    Dense(8779, softmax)
       │
   Next word probability
```

| Component | Detail |
|---|---|
| Visual encoder | VGG16 fc2 (4096-dim, frozen ImageNet weights) |
| Language decoder | LSTM (256 units) |
| Fusion method | Element-wise Add |
| Vocabulary size | 8,779 tokens |
| Total parameters | ~6.16 million trainable |
| Best validation loss | **3.2649** (epoch 5 of 8) |

VGG16 weights are kept **frozen** throughout training. Features are extracted once offline for all 8,091 images and cached in `vgg16_features.pkl`, reducing per-epoch training time by an order of magnitude. At inference time, the web app runs VGG16 live on the uploaded image.

---

## Results

Evaluated on the 122-image Flickr8k test set with all 5 reference captions per image using NLTK's `corpus_bleu`.

| Decoding Method | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 |
|---|---|---|---|---|
| Greedy (argmax) | 0.5585 | 0.3801 | 0.2519 | 0.1599 |
| Beam Search k=3 | 0.5641 | 0.3850 | 0.2587 | 0.1676 |
| Beam Search k=5 | **0.5680** | **0.3865** | **0.2602** | **0.1696** |

Beam search with k=5 gives a **+6% relative improvement** in BLEU-4 over greedy decoding. The gain grows with n-gram order, confirming that beam search is most useful for preserving longer, multi-word phrase coherence rather than just improving individual word selection.

### Comparison with Published Baselines

| Model | Architecture | BLEU-4 |
|---|---|---|
| **This work (Beam-5)** | VGG16 + LSTM merge | **0.1696** |
| Show and Tell (Vinyals et al., 2015) | GoogLeNet + LSTM | ~0.210 |
| Show, Attend and Tell (Xu et al., 2015) | VGG16 + LSTM + Soft Attention | 0.212 |
| Adaptive Attention (Lu et al., 2017) | ResNet + LSTM + Sentinel | ~0.220 |

This model sits at the LSTM-baseline tier, competitive with 2015-era published results. The gap to attention-based systems (~0.04 BLEU-4) is expected — spatial attention lets the decoder focus on different image regions per word, which this architecture cannot do.

### Sample Captions

| Scene | Generated Caption |
|---|---|
| Brown dog runs through grass | `a brown dog is running through the grass` |
| Two dogs in snow | `two dogs are playing in the snow` |
| Child on a swing | `a young boy is swinging on a swing` |
| Cyclist on a road | `a man in a red shirt is riding a bicycle` |
| Two people on a trail | `two people are walking through the woods` |
| Horse near a fence | `a horse is jumping over a hurdle` |

---

## Project Structure

```
.
├── try3_clone.ipynb          # Data pipeline, training, and BLEU evaluation
├── try3_inference.ipynb      # Qualitative inference and caption checks
├── app.py                    # Flask web application (port 9090)
├── vgg16_features.pkl        # Pre-extracted VGG16 features (generated, ~130 MB)
├── output/
│   └── try3_best_model.keras # Saved model checkpoint (best val loss)
├── static/                   # CSS, JS, and frontend assets
└── templates/
    └── index.html            # Web UI
```

---

## Dataset

Download the **Flickr8k** dataset from Kaggle:

**[Flickr8k on Kaggle](https://www.kaggle.com/datasets/adityajn105/flickr8k)**

Flickr8k contains **8,091 images** with **5 human-written captions each** (40,455 total), sourced from Flickr and annotated via Amazon Mechanical Turk. Images depict people and animals engaged in outdoor activities.

| Split | Images | Captions |
|---|---|---|
| Train | 6,877 | 34,385 |
| Validation | 1,092 | 5,460 |
| Test | 122 | 610 |

After downloading, place the files as:
```
data/
├── Images/        # 8,091 JPEG images
└── captions.txt   # Image–caption pairs
```

---

## Setup

### Requirements

- Python 3.11
- TensorFlow 2.16 / Keras 3
- Apple Silicon with `tf-metal` recommended — NVIDIA CUDA also works

```bash
pip install tensorflow tensorflow-metal flask pillow nltk scikit-learn matplotlib
```

For CUDA machines, replace `tensorflow-metal` with the appropriate CUDA-enabled TensorFlow build.

### 1. Extract VGG16 Features (one-time)

Run the feature extraction cells in `try3_clone.ipynb`. This passes all 8,091 images through VGG16 once and saves `vgg16_features.pkl` (~130 MB). Takes 5–10 minutes on Apple Silicon.

Every image is:
1. Resized to **224 × 224**
2. Preprocessed with `vgg16.preprocess_input` (ImageNet mean subtraction)
3. Passed through VGG16 up to the `fc2` layer → **4096-dim vector**
4. Stored in a `{filename: np.ndarray}` dict and pickled

### 2. Train the Model

Run the training cells in `try3_clone.ipynb`. Training uses:
- **EarlyStopping** (patience=3, restores best weights automatically)
- **ModelCheckpoint** saving to `output/try3_best_model.keras`
- **Exponential LR decay** — lr × exp(−0.6) after each epoch

Typical convergence is **~8 epochs** on Apple Silicon. The training loop will stop automatically.

### 3. Evaluate (BLEU)

Run the evaluation cells in `try3_clone.ipynb` to compute BLEU-1 through BLEU-4 on the 122-image test set. For greedy vs. beam search comparison, use `try3_inference.ipynb`.

---

## Running the Web App

```bash
python app.py
```

Open **[http://localhost:9090](http://localhost:9090)** in your browser.

> Port 9090 is used because port 5000 is reserved by macOS AirPlay Receiver.

### Features

- **Drag-and-drop upload** — drop any image directly onto the page, or click to browse
- **Instant preview** — the image is displayed before the server call is made
- **Caption display** — generated caption appears alongside the image in a result card
- **Copy to clipboard** — one-click copy via the Clipboard API
- **Text-to-speech** — hear the caption read aloud via the Web Speech API
- **Applications showcase** — nine real-world use case cards at the bottom of the page

### Latency (Apple Silicon)

| Stage | Time |
|---|---|
| Image preprocessing (PIL + resize) | ~5 ms |
| VGG16 fc2 forward pass | 800–1,200 ms |
| LSTM greedy decode loop | 100–300 ms |
| **Total end-to-end** | **~1–2 seconds** |

On an NVIDIA GPU, VGG16 inference drops to ~20–50 ms, bringing total latency under 400 ms.

---

## Training Details

| Hyperparameter | Value |
|---|---|
| Optimizer | Adam (β₁=0.9, β₂=0.999, ε=1e-7) |
| Initial learning rate | 0.01 |
| LR decay | exp(−0.6) ≈ ×0.549 per epoch |
| Gradient clip norm | 1.0 |
| Loss function | Categorical cross-entropy |
| Batch size (captions) | 270 train / 150 val |
| Approx. sequence pairs per batch | ~3,300 train / ~1,800 val |
| Steps per epoch | 127 train / 36 val |
| Early stopping patience | 3 epochs |
| Max epochs | 15 |
| Actual epochs trained | **8** |
| Best epoch | **5** (val loss = 3.2649) |

### Training Curve

| Epoch | Train Loss | Val Loss |
|---|---|---|
| 1 | 5.124 | 5.018 |
| 2 | 3.735 | 3.991 |
| 3 | 3.148 | 3.616 |
| 4 | ~2.96 | 3.285 |
| **5** | **2.586** | **3.265** ← best |
| 6 | ~2.45 | ~3.29 |
| 7 | ~2.38 | ~3.31 |
| 8 | ~2.33 | ~3.33 ← early stop |

### Text Preprocessing

All captions go through a deterministic four-step pipeline before tokenisation:

1. **Lowercase** — `"Dog"` → `"dog"`
2. **Remove punctuation** — regex `[^\w\s]`
3. **Remove digits** — regex `\d+`
4. **Normalise whitespace** — collapse multiple spaces

Each cleaned caption is then wrapped: `start a brown dog leaps into the water end`

Sequences are **left-zero-padded** to a fixed length of 36 tokens (the maximum caption length in the training set). The Keras tokeniser is fitted on all 40,455 captions, producing a vocabulary of **8,779 unique tokens**.

---

## Environment

| Component | Version |
|---|---|
| Python | 3.11.15 |
| TensorFlow / Keras | 2.16 / 3 |
| GPU backend | Apple Metal (`tf-metal`) |
| NumPy | 1.26.x |
| Flask | 3.x |
| Pillow | 10.x |
| NLTK | 3.8.x |
| OS | macOS Darwin 25.3.0 (Apple Silicon) |

---

## Author

**Tarun Vaka** — May 2026
