"""Resolve *which* Dataset V5 file this run reads. The path is the only selector.

There is exactly one way to choose the data in V3: a filesystem path.

1. ``--dataset-path <path>`` if the CLI supplied one. It may be either the extracted
   ``KR810_Frozen630_MPDIK_Dataset_v5.0.0`` directory or the ``frozen_trials_630.npz`` file
   inside it. A directory is resolved to ``<directory>/frozen_trials_630.npz``.
2. Otherwise the packaged default, taken from ``configs/dataset_path.json`` and resolved against
   ``PACKAGE_ROOT``::

       <PACKAGE_ROOT>/data_trajectory/KR810_Frozen630_MPDIK_Dataset_v5.0.0/frozen_trials_630.npz

``PACKAGE_ROOT`` is derived from this file's own location (``kr810_mpdik/`` -> package root), so
every command works identically from any current working directory, on Windows and on Kaggle.
No drive letter and no absolute path is hardcoded anywhere in this module.

What this module deliberately never does: search the filesystem, accept a "close enough"
filename, read a seed or an environment variable, or open a ``.zip``. Dataset V5 is accepted in
extracted form only. A path that does not exist produces an error that says exactly where the
dataset was expected and how to put it there -- it never falls back to another candidate.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

from srpdik.exceptions import DatasetError
from srpdik.utils.json_io import load_json

#: kr810_mpdik/dataset_path_resolver.py -> kr810_mpdik/ -> package root.
PACKAGE_ROOT = Path(__file__).resolve().parent.parent

DATASET_PATH_CONFIG_FILENAME = "dataset_path.json"
NPZ_FILENAME = "frozen_trials_630.npz"
DATASET_DIRECTORY_NAME = "KR810_Frozen630_MPDIK_Dataset_v5.0.0"

_DEFAULT_NPZ_RELATIVE_PATH = f"data_trajectory/{DATASET_DIRECTORY_NAME}/{NPZ_FILENAME}"
_DEFAULT_DIRECTORY_RELATIVE_PATH = f"data_trajectory/{DATASET_DIRECTORY_NAME}"


def package_root() -> Path:
    """Absolute path to the package root, derived from this file's location."""
    return PACKAGE_ROOT


def dataset_path_config(path: Optional[Union[str, Path]] = None) -> dict:
    """Load ``configs/dataset_path.json``. Falls back to the built-in defaults if absent."""
    source = Path(path) if path is not None else PACKAGE_ROOT / "configs" / DATASET_PATH_CONFIG_FILENAME
    if not source.is_file():
        return {
            "dataset_name": DATASET_DIRECTORY_NAME,
            "default_npz_relative_path": _DEFAULT_NPZ_RELATIVE_PATH,
            "default_dataset_directory_relative_path": _DEFAULT_DIRECTORY_RELATIVE_PATH,
        }
    return load_json(source)


def default_dataset_directory() -> Path:
    """``<PACKAGE_ROOT>/data_trajectory/KR810_Frozen630_MPDIK_Dataset_v5.0.0``."""
    config = dataset_path_config()
    relative = str(
        config.get("default_dataset_directory_relative_path", _DEFAULT_DIRECTORY_RELATIVE_PATH)
    )
    return (PACKAGE_ROOT / relative).resolve()


def default_dataset_npz() -> Path:
    """The default ``frozen_trials_630.npz`` path, resolved from ``PACKAGE_ROOT``."""
    config = dataset_path_config()
    relative = str(config.get("default_npz_relative_path", _DEFAULT_NPZ_RELATIVE_PATH))
    return (PACKAGE_ROOT / relative).resolve()


@dataclass(frozen=True)
class ResolvedDatasetPath:
    """The outcome of dataset selection: which npz, chosen how."""

    npz_path: Path
    dataset_directory: Path
    source: str  # "cli_dataset_path" | "package_default"
    requested: str

    def as_dict(self) -> dict:
        return {
            "dataset_npz_path": str(self.npz_path),
            "dataset_directory": str(self.dataset_directory),
            "dataset_path_source": self.source,
            "dataset_path_requested": self.requested,
            "package_root": str(PACKAGE_ROOT),
        }


def _missing_default_message(npz_path: Path) -> str:
    directory = npz_path.parent
    return (
        "Dataset V5 not found.\n"
        f"  expected npz          : {npz_path}\n"
        f"  expected directory    : {directory}\n"
        f"  package root          : {PACKAGE_ROOT}\n"
        f"  dataset directory name: {DATASET_DIRECTORY_NAME}\n"
        f"  npz filename          : {NPZ_FILENAME}\n"
        "  cause                 : the package ships data_trajectory/ as an empty placeholder; "
        "Dataset V5 is not bundled.\n"
        "\n"
        "  To fix this, copy the extracted dataset directory into the placeholder:\n"
        f"      {PACKAGE_ROOT / 'data_trajectory' / DATASET_DIRECTORY_NAME}\n"
        f"  so that this file exists:\n"
        f"      {npz_path}\n"
        "\n"
        "  Or point the run at the dataset explicitly:\n"
        f"      --dataset-path \"<...>/{DATASET_DIRECTORY_NAME}\"\n"
        f"      --dataset-path \"<...>/{DATASET_DIRECTORY_NAME}/{NPZ_FILENAME}\"\n"
        "\n"
        f"  See {PACKAGE_ROOT / 'data_trajectory' / 'README_PLACE_DATASET_HERE.txt'}"
    )


def _missing_explicit_message(requested: Path, npz_path: Path) -> str:
    return (
        "Dataset V5 not found at the path given by --dataset-path.\n"
        f"  --dataset-path        : {requested}\n"
        f"  resolved npz          : {npz_path}\n"
        f"  npz filename required : {NPZ_FILENAME}\n"
        "  cause                 : the resolved file does not exist.\n"
        "\n"
        "  --dataset-path accepts either form:\n"
        f"      the extracted dataset directory   <...>/{DATASET_DIRECTORY_NAME}\n"
        f"      the npz file itself               <...>/{DATASET_DIRECTORY_NAME}/{NPZ_FILENAME}\n"
        "  A .zip archive is not accepted -- extract it first. The runtime never searches the\n"
        "  filesystem for a similarly named dataset."
    )


def resolve_dataset_path(dataset_path: Optional[Union[str, Path]] = None) -> ResolvedDatasetPath:
    """Resolve the Dataset V5 npz to read. ``None`` means "use the packaged default".

    Raises:
        DatasetError: if the resolved npz does not exist, if a ``.zip`` was supplied, or if a
            supplied file is not named ``frozen_trials_630.npz``.
    """
    if dataset_path is None:
        npz_path = default_dataset_npz()
        if not npz_path.is_file():
            raise DatasetError(_missing_default_message(npz_path))
        return ResolvedDatasetPath(
            npz_path=npz_path,
            dataset_directory=npz_path.parent,
            source="package_default",
            requested=str(npz_path),
        )

    requested = Path(str(dataset_path)).expanduser()
    if requested.suffix.lower() == ".zip":
        raise DatasetError(
            "Dataset V5 must be supplied in extracted form; a .zip archive is not accepted.\n"
            f"  --dataset-path : {requested}\n"
            f"  cause          : this package reads {NPZ_FILENAME} from a directory on disk, "
            "never from inside an archive.\n"
            f"  fix            : extract the archive, then pass the extracted directory\n"
            f"                   <...>/{DATASET_DIRECTORY_NAME}"
        )

    if requested.is_dir():
        npz_path = (requested / NPZ_FILENAME).resolve()
        if not npz_path.is_file():
            raise DatasetError(
                "Dataset V5 directory does not contain the expected npz.\n"
                f"  --dataset-path : {requested}\n"
                f"  expected file  : {npz_path}\n"
                f"  npz filename   : {NPZ_FILENAME} (never renamed, never substituted)\n"
                "  cause          : the directory exists but the npz is missing.\n"
                f"  fix            : make sure the extracted {DATASET_DIRECTORY_NAME} directory "
                f"contains {NPZ_FILENAME}."
            )
        return ResolvedDatasetPath(
            npz_path=npz_path,
            dataset_directory=npz_path.parent,
            source="cli_dataset_path",
            requested=str(requested),
        )

    npz_path = requested.resolve()
    if npz_path.name != NPZ_FILENAME:
        raise DatasetError(
            "Unrecognized --dataset-path.\n"
            f"  --dataset-path : {requested}\n"
            f"  cause          : it is neither an existing dataset directory nor a file named "
            f"{NPZ_FILENAME}.\n"
            "  accepted forms :\n"
            f"      <...>/{DATASET_DIRECTORY_NAME}\n"
            f"      <...>/{DATASET_DIRECTORY_NAME}/{NPZ_FILENAME}"
        )
    if not npz_path.is_file():
        raise DatasetError(_missing_explicit_message(requested, npz_path))

    return ResolvedDatasetPath(
        npz_path=npz_path,
        dataset_directory=npz_path.parent,
        source="cli_dataset_path",
        requested=str(requested),
    )
