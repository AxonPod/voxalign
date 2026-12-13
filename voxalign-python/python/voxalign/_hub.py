from pathlib import Path

from ._voxalign import FORMAT_VERSION


def download_model(repo_id: str) -> Path:
    """Returns the directory of a voxalign model from Hugging Face, for `Aligner`.

    The model, e.g. "AxonPod/voxalign-xlsr-53-english", is downloaded on first use. Later it is
    taken from the Hugging Face cache, without the network. Needs huggingface_hub:
    `pip install "voxalign[hub]"`.
    """
    try:
        from huggingface_hub import hf_hub_download
        from huggingface_hub.errors import LocalEntryNotFoundError
    except ImportError as e:
        message = 'download_model needs huggingface_hub: pip install "voxalign[hub]"'
        raise ImportError(message) from e

    # Models carry this tag; a new format gets a new tag.
    revision = f"v{FORMAT_VERSION}"

    def path(file: str) -> Path:
        try:
            local = hf_hub_download(repo_id, file, revision=revision, local_files_only=True)
        except LocalEntryNotFoundError:
            local = hf_hub_download(repo_id, file, revision=revision)
        return Path(local)

    path("voxalign.json")
    return path("model.bpk").parent
