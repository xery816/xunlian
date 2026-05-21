from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

try:
    from ultralytics import YOLO
except ImportError:  # pragma: no cover - exercised through monkeypatch in tests
    YOLO = None


def resolve_project_root(project_root: Optional[Path] = None) -> Path:
    return Path(project_root).resolve() if project_root else Path(__file__).resolve().parents[1]


def load_manifest_paths(project_root: Path) -> list[Path]:
    manifest = project_root / "data" / "folds" / "file_paths.txt"
    if not manifest.exists():
        raise FileNotFoundError("Fold manifest not found. Run scripts/Kfenge.py first.")

    yaml_paths: list[Path] = []
    for line in manifest.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        candidate = Path(stripped)
        yaml_paths.append(candidate if candidate.is_absolute() else project_root / candidate)

    if not yaml_paths:
        raise ValueError("Fold manifest is empty. Run scripts/Kfenge.py again.")
    return yaml_paths


def train_all_folds(
    project_root: Optional[Path] = None,
    model_name: str = "yolov8n.pt",
    epochs: int = 500,
    batch: int = 8,
    imgsz: int = 800,
    workers: int = 2,
    device: str = "0",
    optimizer: str = "SGD",
) -> dict[str, object]:
    root = resolve_project_root(project_root)
    yaml_paths = load_manifest_paths(root)
    if YOLO is None:
        raise ImportError("ultralytics is not installed. Install requirements.txt before training.")

    run_root = root / "runs" / "kfold_train"
    run_root.mkdir(parents=True, exist_ok=True)

    results: dict[str, object] = {}
    for index, yaml_path in enumerate(yaml_paths, start=1):
        model = YOLO(model_name)
        result = model.train(
            data=str(yaml_path),
            epochs=epochs,
            batch=batch,
            imgsz=imgsz,
            workers=workers,
            device=device,
            optimizer=optimizer,
            project=str(run_root),
            name=f"split_{index}",
            exist_ok=True,
        )
        results[f"split_{index}"] = result
    return results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train all generated YOLO folds.")
    parser.add_argument("--project-root", type=Path, default=None, help="Repository root. Defaults to this script's parent.")
    parser.add_argument("--model", default="yolov8n.pt", help="Model or weights to train with.")
    parser.add_argument("--epochs", type=int, default=500, help="Epoch count per fold.")
    parser.add_argument("--batch", type=int, default=8, help="Batch size.")
    parser.add_argument("--imgsz", type=int, default=800, help="Training image size.")
    parser.add_argument("--workers", type=int, default=2, help="Data loader workers.")
    parser.add_argument("--device", default="0", help="Training device, for example 0 or cpu.")
    parser.add_argument("--optimizer", default="SGD", help="Optimizer name passed to Ultralytics.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    results = train_all_folds(
        project_root=args.project_root,
        model_name=args.model,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        workers=args.workers,
        device=args.device,
        optimizer=args.optimizer,
    )
    print(f"Completed training for {len(results)} folds.")


if __name__ == "__main__":
    main()
