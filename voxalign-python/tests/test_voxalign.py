"""The installed package on a tiny model with random weights, made by Cargo: no downloads.

The comments `type: ignore` also test the type stubs: mypy fails if one is not needed.
"""

import array
import asyncio
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import MagicMock

import huggingface_hub
import numpy as np
import pytest
from huggingface_hub.errors import LocalEntryNotFoundError, RepositoryNotFoundError

import voxalign

RATE = 16_000
NOISE = np.random.default_rng(1).uniform(-0.5, 0.5, 3 * RATE).astype(np.float32)


@pytest.fixture(scope="session")
def model_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("model")
    command = ["cargo", "run", "-q", "-p", "voxalign", "--example", "tiny_model", "--", str(path)]
    subprocess.run(command, check=True, cwd=Path(__file__).parent)
    return path


@pytest.fixture(scope="session")
def aligner(model_dir: Path) -> voxalign.Aligner:
    return voxalign.Aligner(model_dir)


def aligned(result: voxalign.AlignResult) -> list[voxalign.Aligned]:
    return [e for e in result.elements if isinstance(e, voxalign.Aligned)]


def test_result_has_everything(aligner: voxalign.Aligner) -> None:
    text = "Zażółć gęślą\njaźń, 7 razy!"
    result = aligner.align(NOISE, RATE, text, language="pl")
    assert result.source == text
    assert "".join(e.text for e in result.elements) == text
    words = aligned(result)
    assert [w.text for w in words] == ["Zażółć", "gęślą", "jaźń,", "razy!"]
    assert all(0 <= w.start <= w.end <= 3 and w.score <= 0 for w in words)
    assert [e.text for e in result.elements if isinstance(e, voxalign.Unaligned)] == [
        " ",
        "\n",
        " 7 ",
    ]
    assert result.romanized
    assert result.dropped == []
    first = words[0]
    assert repr(first) == (
        f"Aligned(text='Zażółć', start={first.start}, end={first.end}, score={first.score})"
    )
    assert repr(result.elements[1]) == "Unaligned(text=' ')"


def test_model_from_separate_files(model_dir: Path, tmp_path: Path) -> None:
    config = shutil.copy(model_dir / "voxalign.json", tmp_path / "my config")
    weights = shutil.copy(model_dir / "model.bpk", tmp_path / "my weights")
    aligner = voxalign.Aligner.load_files(config, weights)
    assert len(aligned(aligner.align(NOISE, RATE, "ala ma kota"))) == 3
    with pytest.raises(RuntimeError, match="missing"):
        voxalign.Aligner.load_files(config, tmp_path / "missing")


def test_samples_from_any_buffer(aligner: voxalign.Aligner) -> None:
    def times(samples: "np.ndarray | array.array[float]") -> list[float]:
        return [w.start for w in aligned(aligner.align(samples, RATE, "ala ma kota"))]

    expected = times(NOISE)
    assert times(array.array("f", NOISE)) == expected
    stereo = np.stack([NOISE, np.zeros_like(NOISE)], axis=1)
    assert times(stereo[:, 0]) == expected

    with pytest.raises(TypeError, match="one dimension"):
        aligner.align(stereo, RATE, "ala")
    with pytest.raises(TypeError, match="float32"):
        aligner.align(NOISE.astype(np.float64), RATE, "ala")
    with pytest.raises(TypeError, match="float32"):
        aligner.align([0.0], RATE, "ala")  # type: ignore[arg-type]


def test_errors(aligner: voxalign.Aligner, tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="voxalign.json"):
        voxalign.Aligner(tmp_path)
    with pytest.raises(ValueError, match="device must be one of"):
        voxalign.Aligner(tmp_path, device="tpu")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="transcript is empty"):
        aligner.align(NOISE, RATE, " ")
    with pytest.raises(ValueError, match="audio too short"):
        aligner.align(NOISE[:1600], RATE, "zdecydowanie za długi tekst")
    with pytest.raises(ValueError, match="window"):
        aligner.align(NOISE, RATE, "ala", window_size=0)


def test_threads_share_a_model(aligner: voxalign.Aligner) -> None:
    def align(text: str) -> int:
        return len(aligned(aligner.align(NOISE, RATE, text)))

    with ThreadPoolExecutor() as pool:
        assert list(pool.map(align, ["ala", "ala ma", "ala ma kota"])) == [1, 2, 3]


def test_other_threads_run_in_the_meantime(aligner: voxalign.Aligner) -> None:
    async def main() -> int:
        long = np.tile(NOISE, 40)
        task = asyncio.create_task(asyncio.to_thread(aligner.align, long, RATE, "ala"))
        ticks = 0
        while not task.done():
            await asyncio.sleep(0.001)
            ticks += 1
        assert len(aligned(task.result())) == 1
        return ticks

    assert asyncio.run(main()) > 5


class FakeHub:
    """Replaces the download function of huggingface_hub. `cache` and `online` are file names."""

    def __init__(self, model_dir: Path, cache: set[str], online: set[str]) -> None:
        self.model_dir, self.cache, self.online = model_dir, cache, online
        self.downloads: list[str] = []

    def download(
        self, repo_id: str, file: str, *, revision: str, local_files_only: bool = False
    ) -> str:
        assert (repo_id, revision) == ("owner/name", "v1")
        if file not in self.cache:
            if local_files_only:
                raise LocalEntryNotFoundError(file)
            if file not in self.online:
                raise RepositoryNotFoundError(file, response=MagicMock())
            self.downloads.append(file)
            self.cache.add(file)
        return str(self.model_dir / file)


FILES = {"voxalign.json", "model.bpk"}


def test_model_by_name(model_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Only a part of the model is in the cache, as after an interrupted download.
    hub = FakeHub(model_dir, cache={"voxalign.json"}, online=set(FILES))
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", hub.download)
    for _ in range(2):
        aligner = voxalign.Aligner("owner/name")
        assert len(aligned(aligner.align(NOISE, RATE, "ala ma kota"))) == 3
    assert hub.downloads == ["model.bpk"]


def test_directory_goes_before_hugging_face(
    model_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    shutil.copytree(model_dir, tmp_path / "owner" / "name")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)  # Not even imported.
    voxalign.Aligner("owner/name")
    voxalign.Aligner(Path("owner", "name"))


def test_missing_model(model_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    hub = FakeHub(model_dir, cache=set(), online=set())
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", hub.download)
    with pytest.raises(FileNotFoundError, match="'owner/name' is not a directory.*Hugging Face"):
        voxalign.Aligner("owner/name")
    no_network = MagicMock(side_effect=LocalEntryNotFoundError("no network"))
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", no_network)
    with pytest.raises(FileNotFoundError, match="'owner/name' is not a directory.*be reached"):
        voxalign.Aligner("owner/name")

    # These cannot be names on Hugging Face, so it is not asked.
    for path in ["missing", "/missing/model", "a/b/c", "./missing", "../missing", "owner/"]:
        with pytest.raises(FileNotFoundError, match="is not a directory or a Hugging Face name"):
            voxalign.Aligner(path)
