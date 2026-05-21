# Standalone Helmet Training Project Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a standalone, path-portable YOLO training project that keeps the old project's 5-fold split and training workflow while removing all dependencies on the old repository, Windows drive letters, and desktop input paths.

**Architecture:** The project will expose a clean root-level structure with `data/incoming` for manually copied YOLO data, `configs/classes.yaml` for category definitions, and `scripts/` for fold generation and training. `Kfenge.py` will scan raw YOLO image/label pairs, generate 5-fold datasets under `data/folds`, and write fold YAML manifests. `Ktrain.py` will read those manifests and launch one training run per fold using Ultralytics with CLI-configurable options.

**Tech Stack:** Python 3.10+, Ultralytics YOLO, PyYAML, scikit-learn, pytest

---

### Task 1: Scaffold the standalone repository

**Files:**
- Create: `F:\xunlian\README.md`
- Create: `F:\xunlian\requirements.txt`
- Create: `F:\xunlian\configs\classes.yaml`
- Create: `F:\xunlian\data\incoming\images\.gitkeep`
- Create: `F:\xunlian\data\incoming\labels\.gitkeep`
- Create: `F:\xunlian\data\folds\.gitkeep`
- Create: `F:\xunlian\runs\.gitkeep`

- [ ] **Step 1: Create the repository directories**

Run: `New-Item -ItemType Directory -Force F:\xunlian\configs, F:\xunlian\data\incoming\images, F:\xunlian\data\incoming\labels, F:\xunlian\data\folds, F:\xunlian\runs`
Expected: directories exist with no dependency on the old repository.

- [ ] **Step 2: Add the baseline config files**

Write `classes.yaml` with:

```yaml
names:
  0: hat
  1: no_hat
```

Write `requirements.txt` with:

```txt
ultralytics>=8.3.196
PyYAML>=6.0
scikit-learn>=1.3
pytest>=8.0
```

- [ ] **Step 3: Add usage documentation**

Write `README.md` covering:

```text
1. Copy images into data/incoming/images/
2. Copy YOLO txt labels into data/incoming/labels/
3. Run python scripts/Kfenge.py
4. Run python scripts/Ktrain.py --model yolov8n.pt
```

Include notes that all paths are relative to the repository root and work on either Windows or Linux.

### Task 2: Implement fold-generation logic

**Files:**
- Create: `F:\xunlian\scripts\Kfenge.py`
- Test: `F:\xunlian\tests\test_kfenge.py`

- [ ] **Step 1: Write the failing test**

Create a test that builds a temporary dataset with `data/incoming/images` and `data/incoming/labels`, runs the fold generator entrypoint, and asserts that:

```python
def test_kfenge_generates_fold_yamls_and_split_dirs(tmp_path):
    project_root = tmp_path / "xunlian"
    (project_root / "data" / "incoming" / "images").mkdir(parents=True)
    (project_root / "data" / "incoming" / "labels").mkdir(parents=True)
    (project_root / "configs").mkdir(parents=True)
    (project_root / "configs" / "classes.yaml").write_text(
        "names:\n  0: hat\n  1: no_hat\n",
        encoding="utf-8",
    )

    for idx in range(5):
        (project_root / "data" / "incoming" / "images" / f"sample_{idx}.jpg").write_bytes(b"jpg")
        label = "0 0.5 0.5 0.4 0.4\n" if idx < 3 else "1 0.5 0.5 0.4 0.4\n"
        (project_root / "data" / "incoming" / "labels" / f"sample_{idx}.txt").write_text(label, encoding="utf-8")

    from scripts.Kfenge import generate_folds

    yaml_paths = generate_folds(project_root=project_root, ksplit=5, random_state=20, use_symlinks=False)

    assert len(yaml_paths) == 5
    assert all(path.exists() for path in yaml_paths)
    assert (project_root / "data" / "folds" / "split_1" / "train" / "images").exists()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest F:\xunlian\tests\test_kfenge.py -v`
Expected: FAIL because `scripts/Kfenge.py` does not exist yet.

- [ ] **Step 3: Write minimal implementation**

Implement `generate_folds()` plus a CLI that:
- discovers matched image/label pairs from `data/incoming`
- reads class IDs from `configs/classes.yaml`
- computes a main class per image for stratified splitting
- writes per-fold YAML files into `data/folds/split_n`
- writes `data/folds/file_paths.txt`

Use `Path(__file__).resolve().parents[1]` as the default project root and allow `--project-root` override for tests and servers.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest F:\xunlian\tests\test_kfenge.py -v`
Expected: PASS

### Task 3: Implement training entrypoint

**Files:**
- Create: `F:\xunlian\scripts\Ktrain.py`
- Test: `F:\xunlian\tests\test_ktrain.py`

- [ ] **Step 1: Write the failing test**

Create a test that stubs the trainer dependency and verifies the script reads `data/folds/file_paths.txt` and calls one training run per fold:

```python
def test_ktrain_reads_fold_manifests_and_dispatches_runs(tmp_path, monkeypatch):
    project_root = tmp_path / "xunlian"
    folds_dir = project_root / "data" / "folds"
    folds_dir.mkdir(parents=True)
    manifest = folds_dir / "file_paths.txt"
    yaml_a = folds_dir / "split_1.yaml"
    yaml_b = folds_dir / "split_2.yaml"
    yaml_a.write_text("path: split_1\n", encoding="utf-8")
    yaml_b.write_text("path: split_2\n", encoding="utf-8")
    manifest.write_text(f"{yaml_a}\n{yaml_b}\n", encoding="utf-8")

    calls = []

    class DummyYOLO:
        def __init__(self, model_name):
            self.model_name = model_name

        def train(self, **kwargs):
            calls.append(kwargs)
            return {"save_dir": kwargs["name"]}

    from scripts import Ktrain

    monkeypatch.setattr(Ktrain, "YOLO", DummyYOLO)
    results = Ktrain.train_all_folds(project_root=project_root, model_name="yolov8n.pt", epochs=1, batch=2, imgsz=320)

    assert len(results) == 2
    assert [call["data"] for call in calls] == [str(yaml_a), str(yaml_b)]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest F:\xunlian\tests\test_ktrain.py -v`
Expected: FAIL because `scripts/Ktrain.py` does not exist yet.

- [ ] **Step 3: Write minimal implementation**

Implement `train_all_folds()` plus a CLI that:
- reads `data/folds/file_paths.txt`
- accepts CLI overrides for `--model`, `--epochs`, `--batch`, `--imgsz`, `--device`, `--workers`, and `--project-root`
- launches one Ultralytics run per fold
- writes outputs under `runs/kfold_train`

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest F:\xunlian\tests\test_ktrain.py -v`
Expected: PASS

### Task 4: Verify portability and usage

**Files:**
- Modify: `F:\xunlian\README.md`

- [ ] **Step 1: Add local/server usage examples**

Document both Windows and Linux-neutral commands from the repo root:

```bash
python scripts/Kfenge.py
python scripts/Ktrain.py --model yolov8n.pt --epochs 50
```

Document that users manually copy data into:

```text
data/incoming/images/
data/incoming/labels/
```

- [ ] **Step 2: Run the full verification suite**

Run: `pytest F:\xunlian\tests -v`
Expected: all tests pass.

- [ ] **Step 3: Smoke-check the generated repository structure**

Run: `Get-ChildItem -Recurse F:\xunlian`
Expected: the standalone repository contains `configs`, `data`, `scripts`, `tests`, `runs`, `README.md`, and `requirements.txt`.
