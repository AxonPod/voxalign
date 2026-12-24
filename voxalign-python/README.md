# voxalign for Python

[voxalign](https://github.com/AxonPod/voxalign) finds when each word of a text is spoken in a
recording (forced alignment), for example to time subtitles to a film. It does not transcribe; you
need the text already. Everything runs on your own computer, on the CPU or a GPU.

**▶ [Try it now in your browser](https://huggingface.co/spaces/AxonPod/voxalign)** with your own recording
or an example, before you install anything.

```sh
pip install voxalign
```

```python
import voxalign

# Downloads the model from Hugging Face on first use.
aligner = voxalign.Aligner("AxonPod/voxalign-xlsr-53-english", device="gpu")

# Mono float32 samples in [-1, 1], at any sample rate, for example from soundfile.
result = aligner.align(samples, sample_rate, "Text of the recording.")
for element in result.elements:
    match element:
        case voxalign.Aligned(text=text, start=start, end=end):
            print(f"{start:.2f}-{end:.2f} {text}")
```

`result.elements` alternates `Aligned` (a timed word) and `Unaligned` (the text between words, which
has no times). In Japanese and Chinese two `Aligned` elements can follow each other directly. Their texts joined give `result.source`, the text exactly as you gave it.

- `device` is `"cpu"` by default. `"gpu"` is any GPU, through Metal, Vulkan or DirectX 12.
- `align` returns when it is done, and other threads can run in the meantime. With asyncio, use
  `await asyncio.to_thread(aligner.align, samples, sample_rate, text)`.
- The package is for Python 3.11 or newer on macOS (Apple silicon), Linux and Windows (x86-64).

## Models

voxalign needs a model of the language of the recording. Ready models are on
[Hugging Face](https://huggingface.co/collections/AxonPod/voxalign-forced-alignment-models), one for each of 16 languages and one for many languages;
the [list](https://github.com/AxonPod/voxalign#models) has their names and licenses.

Pass the name of a model to `Aligner`. voxalign looks for it in this order:

1. a directory on your disk with this path,
2. the standard Hugging Face cache (`~/.cache/huggingface`, or where `HF_HOME` points), which it shares
   with the voxalign command-line program and other tools,
3. Hugging Face: it downloads the model, about 630 MB, to the cache. This is the only time it uses the
   network.

So a directory of your own works too:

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
