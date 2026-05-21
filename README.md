# Standalone YOLO 5-Fold Training

This repository is a standalone YOLO training project for helmet detection. It does not depend on the old training repository, any Windows drive letter, or any fixed cloud path.

The current default setup is a single-class dataset:

```yaml
names:
  0: hat
```

If you later add `no_hat`, update `configs/classes.yaml`, refresh `data/incoming`, and run `python scripts/Kfenge.py` again before retraining.

## Repository Layout

```text
xunlian/
  configs/
    classes.yaml
  data/
    incoming/
      images/
      labels/
    folds/
  scripts/
    Kfenge.py
    Ktrain.py
  tests/
  runs/
```

## Prepare Data

Copy your YOLO images into:

```text
data/incoming/images/
```

Copy the matching YOLO label files into:

```text
data/incoming/labels/
```

The file stems must match, for example:

```text
data/incoming/images/000001.jpg
data/incoming/labels/000001.txt
```

## Generate 5 Folds

Run from the repository root:

```bash
python scripts/Kfenge.py
```

This creates fold directories and per-fold dataset YAML files under `data/folds/`.

## Train All Folds

Run from the repository root:

```bash
python scripts/Ktrain.py
```

If you want a one-command server flow, use:

```bash
bash run_train.sh
```

Useful overrides:

```bash
python scripts/Ktrain.py --model yolov8s.pt --epochs 100 --batch 8 --imgsz 800 --device 0
```

## Notes

- All paths are relative to the repository root by default.
- The same commands work on Windows or Linux as long as Python dependencies are installed.
- If stratified 5-fold splitting is not possible because a class has too few samples, the fold script falls back to plain 5-fold splitting and prints a warning.
