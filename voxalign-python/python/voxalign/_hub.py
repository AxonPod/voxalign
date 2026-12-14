import re
from pathlib import Path

from ._voxalign import FORMAT_VERSION


def find_model(model: Path) -> Path:
    """The directory of a model: `model` itself, or the one with this name on Hugging Face.

    A model from Hugging Face is taken from the local cache, and downloaded if it is not there.
    `Aligner` calls this.
    """
    if model.is_dir():
        return model
    name = model.as_posix()
    if not re.fullmatch(r"[A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*", name):
        raise FileNotFoundError(f"{name!r} is not a directory or a Hugging Face name (owner/name)")

    # Imported here, because it is slow and a model on disk does not need it.
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import (
        EntryNotFoundError,
        LocalEntryNotFoundError,
        RepositoryNotFoundError,
        RevisionNotFoundError,
    )

    # Models carry this tag; a new format gets a new tag.
    revision = f"v{FORMAT_VERSION}"

    def path(file: str) -> Path:
        try:
            return Path(hf_hub_download(name, file, revision=revision, local_files_only=True))
        except LocalEntryNotFoundError:
            return Path(hf_hub_download(name, file, revision=revision))

    try:
        path("voxalign.json")
        return path("model.bpk").parent
    except LocalEntryNotFoundError as e:
        message = f"{name!r} is not a directory, and Hugging Face cannot be reached to download it"
        raise FileNotFoundError(message) from e
    except RepositoryNotFoundError as e:
        message = f"{name!r} is not a directory, and there is no such model on Hugging Face"
        raise FileNotFoundError(message) from e
    except (RevisionNotFoundError, EntryNotFoundError) as e:
        message = f"{name!r} on Hugging Face is not a voxalign model (nothing tagged {revision})"
        raise FileNotFoundError(message) from e
