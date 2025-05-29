from pathlib import Path

OXFORD_PETS_DATASET_PATH: Path = Path("data/databases/oxford_iiit_pet")
CITYSCAPES_DATASET_PATH: Path = Path("data/databases/cityscapes_assg2")

# check given dataset paths exist
if not OXFORD_PETS_DATASET_PATH.is_dir():
    raise ValueError(
        f"Provided Path `{OXFORD_PETS_DATASET_PATH}` is not a valid directory."
    )
if not CITYSCAPES_DATASET_PATH.is_dir():
    raise ValueError(
        f"Provided Path `{CITYSCAPES_DATASET_PATH}` is not a valid directory."
    )
