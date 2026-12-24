# voxalign on the command line

`voxalign` finds the moment when each word of a text is spoken in a recording, and writes the times
as JSON, as text, or as subtitles. See the [main page](../README.md) for what voxalign is and which
models there are.

## Install

```sh
cargo install voxalign-cli
```

Ready-made programs for macOS, Linux and Windows are on the
[Releases](https://github.com/AxonPod/voxalign/releases) page.

Cargo features choose what is built in:

| Feature | |
|---|---|
| `wgpu` (default) | any GPU, through Metal, Vulkan or DirectX 12 |
| `subtitles` (default) | the formats `srt`, `vtt` and `ass` |
| `metal` | Apple GPUs with native shaders |
| `cuda` | NVIDIA GPUs |
| `uroman` | the uroman romanizer, `--romanizer uroman` |
| `convert` | also the program `voxalign-convert`, see [Converting other models](../README.md#converting-other-models) |

For example `cargo install voxalign-cli --features cuda`. The CPU is always there.

## Use

```sh
voxalign --model AxonPod/voxalign-xlsr-53-english --audio speech.wav --text speech.txt -o speech.json
```

`--model` takes the name of a model on Hugging Face. It is downloaded on first use to the Hugging
Face cache (`~/.cache/huggingface`, or where `HF_HOME` points), so later runs work offline. To use a
model you already have, give its directory with `--model-dir` instead.

The recording can be WAV, FLAC, MP3, Ogg Vorbis, M4A (AAC or ALAC), AIFF, CAF or Matroska, and also
the sound of an MP4, MOV or MKV video. For other files, such as WebM, extract the sound first:

```sh
ffmpeg -i video.webm -vn -ac 1 -ar 16000 speech.wav
```

The text is a plain UTF-8 file. Write it the way it is spoken; numbers written as digits get no time
of their own (see [Messages](#messages)).

## Options

| Option | Default | |
|---|---|---|
| `--model OWNER/NAME` | | A model on Hugging Face |
| `--model-dir DIR` | | A model on your disk, instead of `--model` |
| `--audio FILE` | | The recording |
| `--text FILE` | | Its text |
| `--language CODE` | the model's | Language of the text, e.g. `pl` or `pol`. Only needed for the multilingual model, mainly for Japanese and Chinese, which are timed per character |
| `--romanizer` | `deunicode` | How to write letters the model does not know: `deunicode`, or `uroman` (feature `uroman`), best for non-Latin scripts |
| `--format` | `json` | `json`, `txt`, `srt`, `vtt` or `ass` |
| `-o`, `--output FILE` | standard output | Where to write the result |
| `--device` | `wgpu`, or `cpu` without it | `cpu`, `wgpu`, `metal` or `cuda`, as built in |
| `--merge-threshold S` | 0 | Glue words whose gap is shorter than this many seconds |
| `--window-size S` | 10 | Length of the pieces of sound the model takes at once, in seconds |
| `--context-size S` | 2 | Sound added on both sides of each piece, in seconds |
| `--batch-size N` | 1 | Pieces per pass of the model; more is faster on a big GPU and takes more memory |

The options for subtitles are under [Subtitles](#subtitles). `voxalign --help` lists all options of
your build.

## Formats

**JSON** (`--format json`) has the text and every word with its start and end in seconds and its score,
the mean log-probability of the word (at most 0; closer to 0 is better):

```json
{
  "text": "It was a small fox.",
  "segments": [
    { "start": 0.52, "end": 0.7, "text": "It", "score": -0.21 },
    { "start": 0.74, "end": 0.92, "text": "was", "score": -0.35 }
  ]
}
```

**TXT** (`--format txt`) has one `start-end: text` line per word:

```
0.52-0.7: It
0.74-0.92: was
```

Line breaks of the text are spaces in `text`. Words the model cannot spell, such as numbers, are not
in `segments`.

## Subtitles

```sh
voxalign --model AxonPod/voxalign-xlsr-53-english --audio speech.wav --text speech.txt --format srt -o speech.srt
```

The words are grouped into short phrases, one subtitle each. The three formats:

- **SRT** is plain text, one phrase per subtitle:

  ```
  1
  00:00:01,020 --> 00:00:02,380
  was a small fox.
  ```

- **VTT** (WebVTT) has a time before each word, so that a browser can show the spoken word in another
  style:

  ```
  00:00:01.020 --> 00:00:02.380
  was <00:00:01.180>a <00:00:01.280>small <00:00:01.600>fox.
  ```

- **ASS** has one event for each word, with the phrase on the screen and the spoken word in another
  colour:

  ```
  Dialogue: 0,0:00:01.28,0:00:01.60,Default,,0,0,0,,was a {\1c&H0000D7FF&}small{\r} fox.
  ```

Use SRT to import the subtitles into a video editor such as CapCut or DaVinci Resolve, where you give
them your own style. Use ASS to burn the highlighted words into a video, or to load them in a player
such as VLC or mpv. WebVTT is for web pages; if DaVinci Resolve does not read the `.vtt`, use the
`.srt`.

To burn ASS subtitles into a video with ffmpeg (it needs the `ass` filter, that is libass):

```sh
voxalign … --format ass --resolution 1920x1080 -o subtitles.ass
ffmpeg -i video.mp4 -vf ass=subtitles.ass -c:a copy result.mp4
```

The [`voxalign-subtitles`](../skills/voxalign-subtitles/SKILL.md) skill lets an AI agent do all of
this for you; [the main page](../README.md#skill-for-ai-agents) says how to install it.

| Option | Default | |
|---|---|---|
| `--max-words N` | 7 | Most words in a subtitle |
| `--max-chars N` | 42 | Most characters in a subtitle (16–20 is usual for Chinese and Japanese) |
| `--max-gap S` | 2 | A pause longer than this many seconds starts a new subtitle |
| `--words` | off | One subtitle per word, in all three formats; ASS then highlights nothing |
| `--highlight-color` | `#FFD700` | ASS: color of the spoken word, `#RRGGBB` |
| `--text-color` | `#FFFFFF` | ASS: color of the other text |
| `--font` | `Arial` | ASS: font name |
| `--font-size` | height / 15 | ASS: font size, in pixels of the resolution |
| `--position` | `bottom` | ASS: `bottom`, `middle` or `top` |
| `--resolution` | `1920x1080` | ASS: size of the video, `WIDTHxHEIGHT`; give the real size of your video |

How the phrases are made:

- A line break in your text always ends a subtitle, and so does a pause longer than `--max-gap`.
- A longer phrase is split at the end of a sentence first, then at a comma, then at the longest
  pause, and never so that one word is left alone if it can be helped.
- A subtitle stays on the screen until half a second after its last word, but not into the next one,
  and at least 0.7 s.
- In ASS, a word is highlighted from its start until the next word starts, so nothing flickers in the
  pauses.
- Punctuation belongs to its word, also when written apart, as in French "ça va ?", or in Japanese
  and Chinese "本。". An opening quote or bracket belongs to the next word, in any language.
- Words the model cannot spell, such as numbers, are shown inside a phrase but never highlighted;
  such a word before the first or after the last word of a subtitle is not shown.

## Messages

`voxalign` writes what it does to the standard error, and warns about:

- **Text romanized:** letters the model does not know were written in letters it knows (ż → z).
- **Characters the model cannot spell were skipped:** letters that could not be romanized either.
- **Units with nothing the model can spell:** words such as numbers. They get no time of their own;
  write them as words to have them timed.
