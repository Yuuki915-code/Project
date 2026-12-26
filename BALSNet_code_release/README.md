# BALSNet: Boundary-Aware Task-Aligned Segmentation Network for Infrared Power Equipment

Core implementation of **BALSNet**, which combines a boundary loss (BL) with a task-aligned mask head (TAM-Seg Head) for infrared component instance segmentation.

This repository is a code release containing the main module implementations, model configuration, and training entry point of BALSNet. Pretrained weights and experiment logs are not included. The TIR-SEP dataset is available from the corresponding author upon reasonable request.

## Repository layout

```text
.
├── configs/
│   └── yolo11m-seg-tam.yaml   # YOLO11m-seg model configuration (20 classes)
├── train.py                   # Training entry point for BALSNet
├── tam_head.py                # TAM-Seg Head implementation
├── dysample.py                # DySample-based resampling module
├── bl_loss.py                 # Boundary-loss implementation for segmentation
├── requirements.txt
└── README.md
```

## Method overview

- **Boundary loss (BL):** adds a boundary-distance supervision term to the mask branch. The distance map is normalized by the equivalent mask radius, clipped to a ±2-pixel band, and normalized per instance before aggregation.
- **TAM-Seg Head:** applies local context, a lightweight DySample-based geometric resampling, and a semantic gate to the mask-coefficient branch. The box and classification branches remain unchanged, and the added alignment module is identity-initialized.

## Training

Prepare the dataset in Ultralytics segmentation format with 20 classes and a dataset YAML file, then run:

```bash
python train.py \
  --data /path/to/data.yaml \
  --weights /path/to/yolo11m-seg.pt \
  --epochs 100 \
  --batch 8 \
  --name balsnet
```

`--weights` can also be a model name resolved by Ultralytics (for example, `yolo11m-seg.pt`). Pretrained weights are not redistributed in this repository.

## Dataset

The **TIR-SEP** dataset used in this study was constructed and annotated by the authors. Researchers who need access to TIR-SEP for academic purposes can contact the corresponding author.

## Integration notes

- `train.py` calls `tam_head.patch()` to map `Segment` in the Ultralytics model parser to `TAMSegment`, and `bl_loss.patch()` to replace the Ultralytics segmentation loss with `BLsegLoss`.
- Use `ultralytics==8.3.100` to keep module interfaces aligned with the implementation.

## Environment

- Python 3.10+
- PyTorch 2.x
- Ultralytics 8.3.100
- NumPy, SciPy, OpenCV

## Acknowledgement

The authors thank the project team for data collection, annotation, and experimental support, and for valuable discussions that helped improve this work. We also thank the authors of DySample (CVPR 2023) for their open-source research, which inspired the lightweight resampling module used in TAM-Seg Head.