"""The CT-RATE validation manifest, v1 (3,039) vs v2 (3,002) — one definition for every scorer.

CT-RATE's public validation split contains 37 volumes that are not chest CTs (predominantly head
CTs). They carry chest-report-derived labels, so every metric computed over them is measuring the
model against labels its input cannot support. The official release ships the list as
``metadata/no_chest_valid.txt``, and NV-Reason-CT reports on the resulting 3,002-case manifest
(their Table 2), so v2 is also what a published-number comparison requires.

**v2 is the default for all CT-RATE scoring in this repo.** The exclusion is applied at SCORING
time, not when manifests are built, because predictions already generated over 3,039 volumes then
rescore as v2 with no re-inference — which is the whole reason the switch is cheap.

Filtering is by volume stem against the 37-name list, so calling this on a non-CT-RATE run (Merlin,
INSPECT, AMOS) removes nothing rather than erroring: the names cannot collide.

    from cube.data.ctrate_splits import filter_v2, add_version_arg

    keep = filter_v2(records, key=lambda r: r["volume"])     # prints what it removed
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

#: Searched in order. The first two are this cluster's CT-RATE checkouts; the third lets a copy
#: travel with the repo if the dataset mount is ever absent.
_CANDIDATES = (
    Path("/home/jovyan/data-1/woohyeon/CT-RATE/dataset/metadata/no_chest_valid.txt"),
    REPO / "datasets/CT-RATE/metadata/no_chest_valid.txt",
    REPO / "finetune/data/no_chest_valid.txt",
)

_SUFFIXES = (".nii.gz", ".npy.zst", ".npy", ".nii", ".zst")


def stem(path: str | Path) -> str:
    """Bare volume name: 'valid_1_a_1'. The drop list says .nii.gz, manifests may say .npy."""
    n = Path(path).name
    for suf in _SUFFIXES:
        if n.endswith(suf):
            return n[: -len(suf)]
    return n


def no_chest_list_path() -> Path:
    for p in _CANDIDATES:
        if p.is_file():
            return p
    raise FileNotFoundError(
        "no_chest_valid.txt not found — CT-RATE v2 scoring needs the official non-chest list. "
        "Looked in:\n  " + "\n  ".join(str(p) for p in _CANDIDATES) +
        "\nIt ships in the CT-RATE release under metadata/. Pass --ctrate-version v1 to score the "
        "uncorrected 3,039-case manifest instead."
    )


@lru_cache(maxsize=1)
def no_chest_valid() -> frozenset[str]:
    """The 37 non-chest validation volumes, as stems."""
    names = frozenset(stem(l) for l in no_chest_list_path().read_text().split() if l.strip())
    if len(names) != 37:
        # Not fatal: a future release could revise the list. Say so rather than assume 37.
        print(f"  [ctrate] warning: no_chest_valid.txt holds {len(names)} names, expected 37")
    return names


def is_excluded(volume: str | Path) -> bool:
    return stem(volume) in no_chest_valid()


def filter_v2(items, key=None, version: str = "v2", quiet: bool = False):
    """Drop the non-chest volumes. ``version='v1'`` returns *items* untouched.

    *items* is any iterable of records; *key* extracts the volume name (default: the item itself).
    Returns a list. Prints one line naming the cohort so no result is silently mis-attributed.
    """
    if version not in ("v1", "v2"):
        raise ValueError(f"version must be 'v1' or 'v2', got {version!r}")
    items = list(items)
    if version == "v1":
        if not quiet:
            print(f"  [ctrate] v1 manifest — {len(items)} volumes, non-chest NOT removed")
        return items
    getk = key or (lambda x: x)
    kept = [x for x in items if not is_excluded(getk(x))]
    if not quiet:
        n = len(items) - len(kept)
        print(f"  [ctrate] v2 manifest — {len(items)} -> {len(kept)} ({n} non-chest removed)")
    return kept


def add_version_arg(ap) -> None:
    """``--ctrate-version {v2,v1}``, defaulting to v2."""
    ap.add_argument("--ctrate-version", choices=("v2", "v1"), default="v2",
                    help="v2 (default) drops the 37 non-chest CT-RATE validation volumes, matching "
                         "the 3,002-case manifest published results are reported on; v1 keeps all "
                         "3,039")
