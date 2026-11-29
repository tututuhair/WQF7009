import hashlib
import json
import shutil
from collections import Counter
from datetime import datetime
from pathlib import Path
from zipfile import ZipFile

from PIL import Image

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "downloads" / "Brain-Tumor-Classification-DataSet-master.zip"
DATA = ROOT / "xai-series" / "data" / "brain_mri"
RESULTS = ROOT / "results"
SPLITS = {"Training": "training", "Testing": "testing"}
SOURCE = "https://github.com/SartajBhuvaji/Brain-Tumor-Classification-DataSet"


def prepare():
    records = {name: [] for name in SPLITS.values()}
    with ZipFile(ARCHIVE) as archive:
        assert archive.testzip() is None
        for member in archive.namelist():
            if member.endswith("/"):
                continue
            _, source_split, category, filename = member.split("/")
            split = SPLITS[source_split]
            destination = DATA / split / category / filename
            destination.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member) as source, destination.open("wb") as output:
                shutil.copyfileobj(source, output)
            with Image.open(destination) as image:
                pixels = image.convert("RGB")
                pixel_hash = hashlib.sha256(
                    repr(pixels.size).encode() + pixels.tobytes()
                ).hexdigest()
            records[split].append({"path": destination.relative_to(DATA).as_posix(), "class": category, "pixel_sha256": pixel_hash})
        commit = archive.comment.decode("ascii")
    test_hashes = {row["pixel_sha256"] for row in records["testing"]}
    shared = [row["path"] for row in records["training"] if row["pixel_sha256"] in test_hashes]
    counts = {split: dict(sorted(Counter(row["class"] for row in rows).items())) for split, rows in records.items()}
    inventory = {
        "source": SOURCE,
        "download_method": "GitHub codeload ZIP for refs/heads/master",
        "recorded_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "archive_path": str(ARCHIVE),
        "archive_sha256": hashlib.file_digest(ARCHIVE.open("rb"), "sha256").hexdigest(),
        "commit": commit,
        "data_root": str(DATA),
        "source_to_local_split": SPLITS,
        "counts": counts,
        "split_totals": {split: len(rows) for split, rows in records.items()},
        "cross_split_exact_rgb_pixel_matches_in_training": shared,
    }
    (RESULTS / "dataset_inventory.json").write_text(json.dumps(inventory, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(inventory, indent=2))


if __name__ == "__main__":
    prepare()
