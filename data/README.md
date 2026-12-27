# Dataset layout

Place your local cervical cytology dataset here (Herlev, SIPaKMeD or similar):

```text
data/
├── images/
│   ├── 00001.png
│   ├── 00002.png
│   └── ...
└── labels.csv
```

`labels.csv` maps each image file name (relative to `data/images/`) to a category.
A header row is recommended; the filename and label columns are detected by name
(`file`/`image`/`name` and `label`/`class`/`category`/`dx`):

```csv
filename,label
00001.png,Normal
00002.png,LSIL
00003.png,HSIL
```

A headerless two-column CSV (`filename,label`) is also accepted. Class names are
discovered automatically from the labels, so any number of categories works.
Images are resized to 224x224 RGB; PNG, JPEG, BMP and TIFF files are supported.

Class balance matters: the split is stratified when every class has at least two
images, otherwise it falls back to a plain random split.

Dataset files are git-ignored so patient images are never committed.

To populate this folder with the public SIPaKMeD dataset (966 single-cell images),
run `python scripts/prepare_sipakmed.py` from the repository root; it downloads the
images, resizes them and writes `data/labels.csv` with Normal / LSIL / HSIL labels.
