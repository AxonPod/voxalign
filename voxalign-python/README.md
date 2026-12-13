# voxalign for Python

[voxalign](https://github.com/AxonPod/voxalign) finds when each word of a text is spoken in a
recording (forced alignment), for example to time subtitles to a film. It does not transcribe; you
need the text already. Everything runs on your own computer, on the CPU or a GPU.

```sh
pip install "voxalign[hub]"
```

```python
import voxalign

model = voxalign.download_model("AxonPod/voxalign-xlsr-53-english")
aligner = voxalign.Aligner(model, device="gpu")

# Mono float32 samples in [-1, 1], at any sample rate, for example from soundfile.
result = aligner.align(samples, sample_rate, "Text of the recording.")
for word in result.segments:
    print(f"{word.start:.2f}-{word.end:.2f} {word.text}")
```

- Models for other languages: <https://huggingface.co/AxonPod>. `download_model` downloads a model
  once and then takes it from the Hugging Face cache. It is the only function that uses the
  network, and the only one that needs `huggingface_hub` (the `hub` extra). `Aligner` takes any
  model directory, also one made by `voxalign-convert`. If its two files are in different places,
  use `Aligner.load_files(config, weights)`.
- `device` is `"cpu"` by default. `"gpu"` is any GPU, through Metal, Vulkan or DirectX 12.
- `align` returns when it is done, and other threads can run in the meantime. With asyncio, use
  `await asyncio.to_thread(aligner.align, samples, sample_rate, text)`.
- The package is for Python 3.11 or newer on macOS (Apple silicon), Linux and Windows (x86-64).

## Building

With Rust installed, for example to add CUDA:

```sh
pip install maturin
maturin build --release --generate-stubs -m voxalign-python/Cargo.toml --features cuda
```

The features `cuda` and `metal` add these devices, `decode` adds `Aligner.align_file`, which reads
audio files, and `uroman` adds that romanizer.
