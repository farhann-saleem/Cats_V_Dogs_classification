# Cats vs Dogs

Professional, reproducible documentation for the Cats vs Dogs image classification dataset and example workflows.

Dataset source
---------------

Original dataset (Kaggle): https://www.kaggle.com/datasets/salader/dogsvscats

Summary
-------

This repository contains materials and example code for working with the popular "Dogs vs Cats" image classification dataset. The README explains how to download the dataset from Kaggle, the expected folder layout, quick start instructions for training (both TensorFlow and PyTorch examples), and useful visualization snippets to inspect the data.

Why this repository
-------------------

- Clear, reproducible steps to fetch and prepare the dataset
- Small, copy-paste training examples to get you started
- Visualization utilities to sanity-check data and class balance

Quick start (Windows PowerShell)
--------------------------------

1. Install Python 3.8 or newer and create a virtual environment:

```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install --upgrade pip
```

2. Install recommended packages (minimal):

```powershell
pip install numpy pandas matplotlib scikit-learn pillow opencv-python kaggle
# Optional: for deep learning
pip install tensorflow   # or: pip install torch torchvision
```

3. Download the dataset from Kaggle (recommended) using the Kaggle CLI.

   - Follow Kaggle's instructions to create an API token (Account -> Create API Token). Save the downloaded `kaggle.json`.
   - Place `kaggle.json` in `%USERPROFILE%\.kaggle\kaggle.json` (Windows) or configure as described on Kaggle.

```powershell
# create data folder and download (PowerShell)
mkdir data; cd data
kaggle datasets download -d salader/dogsvscats -p . --unzip
cd ..
```

If you prefer, download manually from the dataset page and extract into the `data/` folder.

Expected folder layout
----------------------

After extracting or preparing the dataset, the repository expects a layout like:

```
.
├─ README.md
├─ Cats_vs_Dogs.ipynb          # example notebook (optional)
├─ data/
│  ├─ train/                  # training images or subfolders
│  │  ├─ cat.0.jpg
│  │  ├─ dog.0.jpg
│  │  └─ ...
│  ├─ validation/             # optional validation split
│  └─ test/                   # optional test split
└─ src/                       # optional scripts for preprocessing and training
```

Note: raw Kaggle pack may contain all images in a single folder. You should split into train/validation/test or use on-the-fly splitting with your dataloader.

File naming
-----------

Files are typically named like `cat.123.jpg` and `dog.456.jpg`. Use the filename prefix to determine the class label when building a dataset programmatically.

Data preparation tips
---------------------

- Shuffle before splitting.
- Use stratified splits to keep class balance across splits.
- For small experiments, resize to 128x128 or 224x224 depending on model.
- Apply standard augmentation during training (random flip, rotation, color jitter).

Quick visualization examples
----------------------------

Below are short examples to inspect a few images and plot class balance. Run from the repository root.

Python: show a grid of sample images

```python
import os
import random
from PIL import Image
import matplotlib.pyplot as plt

data_dir = 'data/train'
files = [f for f in os.listdir(data_dir) if f.lower().endswith(('.jpg','.png'))]
sample = random.sample(files, min(9, len(files)))

plt.figure(figsize=(8,8))
for i, fname in enumerate(sample, 1):
    img = Image.open(os.path.join(data_dir, fname)).convert('RGB')
    plt.subplot(3,3,i)
    plt.imshow(img)
    plt.title(fname.split('.')[0])
    plt.axis('off')
plt.tight_layout()
plt.show()
```

Plot class distribution

```python
from collections import Counter
labels = [f.split('.')[0] for f in os.listdir('data/train') if f.endswith('.jpg')]
count = Counter(labels)
plt.bar(count.keys(), count.values())
plt.title('Class distribution (train)')
plt.show()
```

TensorFlow (Keras) example
---------------------------

This minimal example uses image filenames in a single folder and the filename prefix to create labels.

```python
import os
import tensorflow as tf
from tensorflow.keras import layers, models

IMG_SIZE = (128,128)
BATCH = 32

def label_from_filename(fn):
    return tf.cast(tf.strings.regex_full_match(fn, '.*cat.*'), tf.int32)

list_ds = tf.data.Dataset.list_files('data/train/*.jpg')
def process_path(path):
    label = label_from_filename(path)
    img = tf.io.read_file(path)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, IMG_SIZE) / 255.0
    return img, label

ds = list_ds.map(process_path).shuffle(1000).batch(BATCH).prefetch(tf.data.AUTOTUNE)

model = models.Sequential([
    layers.Input(shape=(*IMG_SIZE,3)),
    layers.Conv2D(32,3,activation='relu'), layers.MaxPool2D(),
    layers.Conv2D(64,3,activation='relu'), layers.MaxPool2D(),
    layers.Flatten(), layers.Dense(128,activation='relu'), layers.Dense(1,activation='sigmoid')
])
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
model.fit(ds, epochs=5)
```

PyTorch example (very small)
----------------------------

```python
import os
from PIL import Image
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
import torch

class FilenameDataset(Dataset):
    def __init__(self, root, transform=None):
        self.root = root
        self.files = [f for f in os.listdir(root) if f.endswith('.jpg')]
        self.transform = transform
    def __len__(self):
        return len(self.files)
    def __getitem__(self, idx):
        fn = self.files[idx]
        img = Image.open(os.path.join(self.root, fn)).convert('RGB')
        label = 0 if fn.startswith('cat') else 1
        if self.transform: img = self.transform(img)
        return img, label

transform = transforms.Compose([transforms.Resize((128,128)), transforms.ToTensor()])
ds = FilenameDataset('data/train', transform=transform)
dl = DataLoader(ds, batch_size=32, shuffle=True)

for imgs, labels in dl:
    print(imgs.shape, labels.shape)
    break
```

Reproducibility and tips
------------------------

- Fix random seeds (numpy, tf, torch, python's random) for reproducible runs.
- Use mixed precision and data loaders with multiple workers for faster training on GPU.
- Monitor training with TensorBoard or Weights & Biases for experiments.

Visual assets and examples
--------------------------

Include a small `docs/` or `notebooks/` folder in the repository to store visualization images and example notebooks. Example files to add:

- `notebooks/Exploratory_Data_Analysis.ipynb` — show sample images, class distribution, image sizes.
- `docs/images/sample_grid.png` — generated sample grid of images.

License and attribution
-----------------------

The dataset is hosted on Kaggle. Please review the dataset page for license and usage terms before distributing any derived artifacts. If you publish models or results trained on this dataset, include proper attribution to the dataset and Kaggle. For citation, use the citation information on the Kaggle dataset page.

Contributing
------------

Contributions are welcome. Open an issue to discuss major changes, and submit pull requests for smaller improvements (examples, notebooks, preprocessing scripts). Keep changes focused and include tests where appropriate.

Contact
-------

If you'd like help adapting these examples to your project (different model architecture, data pipeline, or evaluation metrics), open an issue or contact the repository owner.

Acknowledgements
----------------

This README references the Kaggle dataset maintained at https://www.kaggle.com/datasets/salader/dogsvscats. The dataset and example usage are intended for educational and research purposes.
