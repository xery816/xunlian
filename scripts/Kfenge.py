from __future__ import annotations

import argparse
import shutil
from collections import Counter
from pathlib import Path
from typing import Optional

import yaml
from sklearn.model_selection import KFold, StratifiedKFold


IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
BACKGROUND_CLASS_ID = -1


def resolve_project_root(project_root: Optional[Path] = None) -> Path:
    return Path(project_root).resolve() if project_root else Path(__file__).resolve().parents[1]


def load_classes(project_root: Path) -> dict[int, str]:
    config_path = project_root / "configs" / "classes.yaml"
    with config_path.open("r", encoding="utf-8") as handle:
        raw_names = yaml.safe_load(handle)["names"]
    classes = {int(key): value for key, value in raw_names.items()}
    expected = list(range(len(classes)))
    if sorted(classes) != expected:
        raise ValueError(f"Class ids must be continuous starting at 0, got {sorted(classes)}")
    return classes


def collect_pairs(project_root: Path) -> list[tuple[Path, Path]]:
    images_dir = project_root / "data" / "incoming" / "images"
    labels_dir = project_root / "data" / "incoming" / "labels"
    label_map = {label.stem: label for label in labels_dir.glob("*.txt")}
    pairs: list[tuple[Path, Path]] = []

    for image in sorted(images_dir.iterdir()):
        if not image.is_file() or image.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        label = label_map.get(image.stem)
        if label:
            pairs.append((image, label))
    return pairs


def read_label_counts(label_path: Path, valid_ids: set[int]) -> Counter[int]:
    counts: Counter[int] = Counter()
    for line in label_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        parts = stripped.split()
        cls_id = int(parts[0])
        if cls_id in valid_ids:
            counts[cls_id] += 1
    return counts


def choose_splitter(main_classes: list[int], ksplit: int, random_state: int):
    class_counts = Counter(main_classes)
    min_count = min(class_counts.values()) if class_counts else 0
    if min_count >= ksplit:
        return StratifiedKFold(n_splits=ksplit, shuffle=True, random_state=random_state), True
    return KFold(n_splits=ksplit, shuffle=True, random_state=random_state), False


def recreate_directory(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def safe_link_or_copy(source: Path, destination: Path, use_symlinks: bool) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        destination.unlink()
    if use_symlinks:
        try:
            destination.symlink_to(source.resolve())
            return
        except OSError:
            pass
    shutil.copy2(source, destination)


def generate_folds(
    project_root: Optional[Path] = None,
    ksplit: int = 5,
    random_state: int = 20,
    use_symlinks: bool = True,
) -> list[Path]:
    root = resolve_project_root(project_root)
    classes = load_classes(root)
    valid_ids = set(classes)
    pairs = collect_pairs(root)

    if len(pairs) < 2:
        raise ValueError("At least two matched image/label pairs are required.")

    filtered_pairs: list[tuple[Path, Path]] = []
    sample_names: list[str] = []
    main_classes: list[int] = []
    for image, label in pairs:
        counts = read_label_counts(label, valid_ids)
        if not counts:
            print(f"Warning: treating empty or background-only label as a negative sample: {label}")
            filtered_pairs.append((image, label))
            sample_names.append(image.stem)
            main_classes.append(BACKGROUND_CLASS_ID)
            continue
        filtered_pairs.append((image, label))
        sample_names.append(image.stem)
        main_classes.append(counts.most_common(1)[0][0])

    if len(filtered_pairs) < 2:
        raise ValueError("At least two valid image/label pairs are required after filtering invalid labels.")

    effective_splits = min(ksplit, len(filtered_pairs))
    if effective_splits < 2:
        raise ValueError("Unable to create folds with fewer than two valid samples.")

    splitter, is_stratified = choose_splitter(main_classes, effective_splits, random_state)
    if not is_stratified:
        print(
            f"Warning: stratified {effective_splits}-fold split is not possible with the current class counts. "
            "Falling back to plain KFold."
        )

    folds_root = root / "data" / "folds"
    recreate_directory(folds_root)

    yaml_paths: list[Path] = []
    split_input = main_classes if is_stratified else None
    for fold_index, (train_idx, val_idx) in enumerate(splitter.split(sample_names, split_input), start=1):
        split_dir = folds_root / f"split_{fold_index}"
        for relative in ("train/images", "train/labels", "val/images", "val/labels"):
            (split_dir / relative).mkdir(parents=True, exist_ok=True)

        for subset_name, indices in (("train", train_idx), ("val", val_idx)):
            for index in indices:
                image, label = filtered_pairs[index]
                safe_link_or_copy(image, split_dir / subset_name / "images" / image.name, use_symlinks)
                safe_link_or_copy(label, split_dir / subset_name / "labels" / label.name, use_symlinks)

        dataset_yaml = split_dir / f"split_{fold_index}_dataset.yaml"
        dataset_yaml.write_text(
            yaml.safe_dump(
                {
                    "path": str(split_dir.resolve()),
                    "train": "train/images",
                    "val": "val/images",
                    "names": classes,
                },
                allow_unicode=True,
                sort_keys=False,
            ),
            encoding="utf-8",
        )
        yaml_paths.append(dataset_yaml)

    manifest = folds_root / "file_paths.txt"
    manifest.write_text(
        "\n".join(path.relative_to(root).as_posix() for path in yaml_paths) + "\n",
        encoding="utf-8",
    )
    return yaml_paths


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate K-fold YOLO datasets from incoming image/label pairs.")
    parser.add_argument("--project-root", type=Path, default=None, help="Repository root. Defaults to this script's parent.")
    parser.add_argument("--ksplit", type=int, default=5, help="Number of folds to generate.")
    parser.add_argument("--random-state", type=int, default=20, help="Random seed used for fold shuffling.")
    parser.add_argument(
        "--copy",
        action="store_true",
        help="Copy files instead of using symlinks when possible.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    yaml_paths = generate_folds(
        project_root=args.project_root,
        ksplit=args.ksplit,
        random_state=args.random_state,
        use_symlinks=not args.copy,
    )
    print(f"Generated {len(yaml_paths)} fold dataset manifests.")
    for path in yaml_paths:
        print(path)


if __name__ == "__main__":
    main()
