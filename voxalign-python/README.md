# voxalign for Python

[voxalign](https://github.com/AxonPod/voxalign) finds when each word of a text is spoken in a
recording (forced alignment), for example to time subtitles to a film. It does not transcribe; you
need the text already. Everything runs on your own computer, on the CPU or a GPU.

**▶ [Try it now in your browser](https://huggingface.co/spaces/AxonPod/voxalign)** with your own recording
or an example, before you install anything.

```sh
pip install "voxalign[hub]"
```

```python
import voxalign

# Downloads the model from Hugging Face on first use.
model = voxalign.download_model("AxonPod/voxalign-xlsr-53-english")
aligner = voxalign.Aligner(model, device="gpu")

# Mono float32 samples in [-1, 1], at any sample rate, for example from soundfile.
result = aligner.align(samples, sample_rate, "Text of the recording.")
for word in result.segments:
    print(f"{word.start:.2f}-{word.end:.2f} {word.text}")
```

- `device` is `"cpu"` by default. `"gpu"` is any GPU, through Metal, Vulkan or DirectX 12.
- `align` returns when it is done, and other threads can run in the meantime. With asyncio, use
  `await asyncio.to_thread(aligner.align, samples, sample_rate, text)`.
- The package is for Python 3.11 or newer on macOS (Apple silicon), Linux and Windows (x86-64).

## Models

voxalign needs a model of the language of the recording. Ready models are on
[Hugging Face](https://huggingface.co/collections/AxonPod/voxalign-forced-alignment-models), one for each of 16 languages and one for many languages;
the [list](https://github.com/AxonPod/voxalign#models) has their names and licenses.

`voxalign.download_model(name)` gets a model from there and returns its directory, which you pass to
`Aligner`. The first call downloads about 630 MB to the standard Hugging Face cache
(`~/.cache/huggingface`, or where `HF_HOME` points). A model that is already there, also one that the
voxalign command-line program downloaded, is used without the network.

It is the only function that uses the network, and it needs the package `huggingface_hub`, which
`voxalign[hub]` installs. If you already have a model on disk, `pip install voxalign` is enough:

```python
aligner = voxalign.Aligner("models/my-model")
# Or, if the two files of the model are in different places:
aligner = voxalign.Aligner.load_files("configs/voxalign.json", "weights/model.bpk")
```

## Building

With Rust installed, for example to add CUDA:

```sh
pip install maturin
maturin build --release --generate-stubs -m voxalign-python/Cargo.toml --features cuda
```

The features `cuda` and `metal` add these devices, `decode` adds `Aligner.align_file`, which reads
audio files, and `uroman` adds that romanizer.
