[← Back to README](../README.md)

# 2. Download the dataset

## 2.1 CREMA-D (required)
CREMA-D contains 7,442 clips from 91 actors, labeled with 6 emotions (Anger, Disgust, Fear, Happy, Neutral, Sad) and gender. Download it into `datasets/datasets/CREMA-D`:

```bash
cd datasets
mkdir -p datasets && cd datasets
pip install gdown
gdown --id 1MPiFfSiEanCNu5HSon5Y2dGHsnpsUtRm
unzip datasets_paper.zip   # produces CREMA-D/{AudioWAV, VideoFlash, VideoDemographics.csv, summaryTable.csv, ...}
cd ../..
```

You should end up with:
```
MultimodalMultitask/
└── datasets/datasets/CREMA-D/
    ├── AudioWAV/
    ├── VideoFlash/
    ├── VideoDemographics.csv
    └── summaryTable.csv
```

## 2.2 MIT Indoor (optional)
Only needed if you enable green-screen background replacement (`green_screen_train/val/test: true` in a sub configuration file — **all configuration files shipped in `conf/` have this disabled by default**, so you can safely skip this dataset unless you plan to experiment with it yourself).

```bash
mkdir -p datasets/datasets/MIT_indoor/indoorCVPR_09
cd datasets/datasets/MIT_indoor/indoorCVPR_09
wget http://groups.csail.mit.edu/vision/LabelMe/NewImages/indoorCVPR_09.tar
tar -xvf indoorCVPR_09.tar   # produces an Images/ subfolder with one folder per scene category
cd ../../../..
```

---
Previous: [1. Environment setup](01-environment-setup.md) · Next: [3. Prepare the data](03-prepare-data.md)
