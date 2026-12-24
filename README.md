# voxalign

**voxalign finds the moment when each word is spoken.** Give it a recording and the text of what is said
in it, and you get the start and end time of every word, for example to time subtitles to a film.
This is called forced alignment. It does not transcribe: you need the text already.

## ▶ [Try it now in your browser](https://huggingface.co/spaces/AxonPod/voxalign)

Drop in a recording of your own, paste its text, and watch the words light up as they are spoken. No
recording at hand? Load one of the examples. There is nothing to install, and your recording never
leaves your computer: the page runs voxalign itself, as WebAssembly, **accelerated by your GPU through
WebGPU**. ([The same page](https://axonpod.github.io/voxalign/) on GitHub.)

voxalign is a [Rust library](#rust-library) built on [Burn](https://burn.dev), with bindings for
[Python](#python) and [C](#c). There is also a [command-line program](#command-line) and a
[program with a window](#program-with-a-window).

**The library also compiles to [WebAssembly](#webassembly) and keeps its GPU acceleration there, through
WebGPU.** The same code that runs on Metal, Vulkan, DirectX 12 and CUDA runs in a web page, on the GPU
of the person who opens it.

Everything runs on your own computer, without a cloud service. You choose the device, a GPU or the
CPU: feature flags select which ones are built in, see [Devices](#devices).

To work, voxalign needs a model of the language. Ready [models](#models) for 16 languages, and one for
many languages, are on Hugging Face; both programs and the Python package download them for you.

## Command line

```sh
cargo install voxalign-cli
voxalign --model AxonPod/voxalign-xlsr-53-english --audio speech.wav --text speech.txt -o speech.json
```

Ready-made programs for macOS, Linux and Windows are on the
[Releases](https://github.com/AxonPod/voxalign/releases) page.

`--model` takes the name of a model on Hugging Face. It is downloaded automatically on first use
and kept on disk, so later runs work offline. To use a model you already have, give its
directory with `--model-dir`. The [documentation of the command line](voxalign-cli/README.md) has all
options and formats.

## Subtitles

`voxalign` also writes subtitles:

```sh
voxalign --model AxonPod/voxalign-xlsr-53-english --audio speech.wav --text speech.txt --format srt -o speech.srt
```

`--format srt` is for video editors such as CapCut or DaVinci Resolve, `vtt` for web pages, and `ass`
highlights the spoken word, to burn into a video or to play in VLC or mpv. See
[Subtitles](voxalign-cli/README.md#subtitles) for how the phrases are made and the options of their
style.

### Skill for AI agents

The [`voxalign-subtitles`](skills/voxalign-subtitles/SKILL.md) skill lets an AI agent do all of this
for you: give it a video and its text, and it makes a copy of the video with the spoken words
highlighted, using `voxalign` and `ffmpeg`. You need `voxalign` and an `ffmpeg` with the `ass` filter
(libass).

To install it, download it to the directory of skills of your agent.

**Codex, Antigravity and OpenCode** all read `~/.agents/skills`:

```sh
curl -fsSL --create-dirs -o ~/.agents/skills/voxalign-subtitles/SKILL.md \
  https://raw.githubusercontent.com/AxonPod/voxalign/master/skills/voxalign-subtitles/SKILL.md
```

**Claude Code** reads `~/.claude/skills`:

```sh
curl -fsSL --create-dirs -o ~/.claude/skills/voxalign-subtitles/SKILL.md \
  https://raw.githubusercontent.com/AxonPod/voxalign/master/skills/voxalign-subtitles/SKILL.md
```

**Hermes** reads `~/.hermes/skills`:

```sh
curl -fsSL --create-dirs -o ~/.hermes/skills/voxalign-subtitles/SKILL.md \
  https://raw.githubusercontent.com/AxonPod/voxalign/master/skills/voxalign-subtitles/SKILL.md
```

To have the skill in one project only, put it in `.agents/skills/` (or `.claude/skills/` for Claude
Code) of that project instead. To update it, run the same command again.

## Program with a window

```sh
cargo install voxalign-gui
voxalign-gui
```

A small program to see and hear how voxalign works, like the page in the browser. Choose a model, a
device and a recording, paste the text, and the words appear under the sound. Play it, and each word
lights up as it is spoken. Save the times as JSON or TXT, the same files that `voxalign` writes.

It uses the GPU; add `--features metal` or `--features cuda` for the other [devices](#devices). To build
it on Linux you need the ALSA headers (`libasound2-dev` on Debian and Ubuntu).

## Devices

Each kind of device is a Cargo feature. Several can be built in at once, and you pick one when
you run the program:

| Feature | Runs on | Option |
|---|---|---|
| `flex` (always on) | CPU | `--device cpu` |
| `wgpu` (default) | any GPU, through Metal, Vulkan or DirectX 12 | `--device wgpu` |
| `metal` | Apple GPUs | `--device metal` |
| `cuda` | NVIDIA GPUs | `--device cuda` |

For example, to add CUDA:

```sh
cargo install voxalign-cli --features cuda
voxalign --device cuda --model AxonPod/voxalign-xlsr-53-english --audio speech.wav --text speech.txt
```

In the library only `flex` is on by default; enable the others in your `Cargo.toml`. Then pass
the device when loading a model:

```rust
let aligner = Aligner::load("models/my-model", &Device::cuda(0))?;
```

## Models

voxalign models are on
[Hugging Face](https://huggingface.co/collections/AxonPod/voxalign-forced-alignment-models), ready to
use. A model is about 630 MB.

The easiest way is to let voxalign use the standard Hugging Face cache (`~/.cache/huggingface`, or
where `HF_HOME` points), the same one as `transformers` and other tools. A model is downloaded there on
first use. After that all your programs share it, and no network is needed:

- **Program with a window:** choose the model from the list.
- **Command line:** pass the name, `--model AxonPod/voxalign-xlsr-53-polish`.
- **Python:** pass the name, `voxalign.Aligner("AxonPod/voxalign-xlsr-53-polish")`.
- **Rust and C:** the libraries do not use the network themselves. Download the model to the cache with
  the [`hf` program](https://huggingface.co/docs/huggingface_hub/guides/cli), which prints the
  directory to load:

  ```sh
  hf download AxonPod/voxalign-xlsr-53-polish
  ```

You can also download a model yourself to any directory, for example to ship it with your program:

```sh
hf download AxonPod/voxalign-xlsr-53-polish --local-dir models/polish
voxalign --model-dir models/polish --audio speech.wav --text speech.txt
```

| Language | Model | License |
|---|---|---|
| Arabic | [voxalign-xlsr-53-arabic](https://huggingface.co/AxonPod/voxalign-xlsr-53-arabic) | Apache-2.0 |
| Chinese | [voxalign-xlsr-53-chinese](https://huggingface.co/AxonPod/voxalign-xlsr-53-chinese) | Apache-2.0 |
| Dutch | [voxalign-xlsr-53-dutch](https://huggingface.co/AxonPod/voxalign-xlsr-53-dutch) | Apache-2.0 |
| English | [voxalign-xlsr-53-english](https://huggingface.co/AxonPod/voxalign-xlsr-53-english) | Apache-2.0 |
| Finnish | [voxalign-xlsr-53-finnish](https://huggingface.co/AxonPod/voxalign-xlsr-53-finnish) | Apache-2.0 |
| French | [voxalign-xlsr-53-french](https://huggingface.co/AxonPod/voxalign-xlsr-53-french) | Apache-2.0 |
| German | [voxalign-xlsr-53-german](https://huggingface.co/AxonPod/voxalign-xlsr-53-german) | Apache-2.0 |
| Greek | [voxalign-xlsr-53-greek](https://huggingface.co/AxonPod/voxalign-xlsr-53-greek) | Apache-2.0 |
| Hungarian | [voxalign-xlsr-53-hungarian](https://huggingface.co/AxonPod/voxalign-xlsr-53-hungarian) | Apache-2.0 |
| Italian | [voxalign-xlsr-53-italian](https://huggingface.co/AxonPod/voxalign-xlsr-53-italian) | Apache-2.0 |
| Japanese | [voxalign-xlsr-53-japanese](https://huggingface.co/AxonPod/voxalign-xlsr-53-japanese) | Apache-2.0 |
| Persian | [voxalign-xlsr-53-persian](https://huggingface.co/AxonPod/voxalign-xlsr-53-persian) | Apache-2.0 |
| Polish | [voxalign-xlsr-53-polish](https://huggingface.co/AxonPod/voxalign-xlsr-53-polish) | Apache-2.0 |
| Portuguese | [voxalign-xlsr-53-portuguese](https://huggingface.co/AxonPod/voxalign-xlsr-53-portuguese) | Apache-2.0 |
| Russian | [voxalign-xlsr-53-russian](https://huggingface.co/AxonPod/voxalign-xlsr-53-russian) | Apache-2.0 |
| Spanish | [voxalign-xlsr-53-spanish](https://huggingface.co/AxonPod/voxalign-xlsr-53-spanish) | Apache-2.0 |
| Multilingual | [voxalign-mms-300m](https://huggingface.co/AxonPod/voxalign-mms-300m) | CC-BY-NC-4.0 |

### Converting other models

You can convert other wav2vec2 CTC models from Hugging Face yourself, if they share this architecture
(`Wav2Vec2ForCTC` with `do_stable_layer_norm: true` and `feat_extract_norm: "layer"`): fine-tuned
`wav2vec2-large-xlsr-53`, `wav2vec2-xls-r` and `wav2vec2-large-lv60`.

```sh
cargo install voxalign-cli --features convert
voxalign-convert OWNER/NAME -o models/my-model
voxalign --model-dir models/my-model --audio speech.wav --text speech.txt
```

Not supported: `wav2vec2-base`, models with language adapters (`mms-1b-all`), HuBERT, WavLM,
Wav2Vec2-BERT and Whisper.

## Rust library

```sh
cargo add voxalign
```

```rust
use voxalign::{AlignOptions, Aligner, Device, Element};

let aligner = Aligner::load("models/my-model", &Device::default())?;
let output = aligner.align(&samples, sample_rate, "Wtedy ujrzałem ranę.", &AlignOptions::default())?;
for element in &output.elements {
    if let Element::Aligned { start, end, .. } = element {
        println!("{start:.2}–{end:.2} {}", output.text(element));
    }
}
```

See the [documentation](https://docs.rs/voxalign) and the [examples](voxalign/examples).

## Python

```sh
pip install voxalign
```

```python
import voxalign

# Downloads the model from Hugging Face on first use.
aligner = voxalign.Aligner("AxonPod/voxalign-xlsr-53-polish", device="gpu")
# Mono float32 samples in [-1, 1], at any sample rate.
result = aligner.align(samples, sample_rate, "Wtedy ujrzałem ranę.")
for element in result.elements:
    match element:
        case voxalign.Aligned(text=text, start=start, end=end):
            print(f"{start:.2f}-{end:.2f} {text}")
```

See [`voxalign-python`](voxalign-python/README.md).

## C

The [Releases](https://github.com/AxonPod/voxalign/releases) page has a dynamic library with a header
for macOS, Linux and Windows (`voxalign-…-c-…`). See [`voxalign-c`](voxalign-c/README.md).

## WebAssembly

voxalign runs in the browser as a WebAssembly module, on the GPU through WebGPU or on the CPU. The audio
never leaves the user's computer and you need no server for the computing. The
[demo](https://huggingface.co/spaces/AxonPod/voxalign) is a page made with this module.

The ready module, with a JavaScript API, TypeScript types and an example, is on the
[Releases](https://github.com/AxonPod/voxalign/releases) page (`voxalign-…-wasm.zip`). See
[`voxalign-wasm`](voxalign-wasm/README.md).

```js
const aligner = await Aligner.load(config, weights, { webgpu: true });
const result = await aligner.align(samples, sampleRate, "Text of the recording.");
```

To build the module and the page yourself (with wasm-pack 0.15 or newer):

```sh
wasm-pack build voxalign-wasm --profile wasm --target web --out-dir web/pkg
```

Then serve the directory `voxalign-wasm/web` with any web server.

## License

voxalign is based on [ctc-forced-aligner](https://github.com/MahmoudAshraf97/ctc-forced-aligner).

Licensed under either of [Apache License 2.0](LICENSE-APACHE) or [MIT](LICENSE-MIT) at your option.
