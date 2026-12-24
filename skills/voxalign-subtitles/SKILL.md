---
name: voxalign-subtitles
description: Add subtitles to a video, with the spoken word highlighted (karaoke style), from the video and the text of what is said in it. Use when the user wants subtitles, karaoke subtitles or highlighted words for a video, or an SRT, VTT or ASS file timed to a recording. Needs the text already; it does not transcribe.
---

# Subtitles with the spoken word highlighted

`voxalign` finds the time of every word of a known text in a recording. This skill turns that into
ASS subtitles and burns them into the video with `ffmpeg`. It does not transcribe: the user must have
the text.

## 1. Check the tools

- `voxalign --version`. If it is missing, tell the user to run `cargo install voxalign-cli` or to
  download the program from https://github.com/AxonPod/voxalign/releases.
- `ffmpeg -filters | grep -w ass` must list the `ass` filter (ffmpeg built with libass). If it does not,
  say so; on macOS `brew install ffmpeg-full` has it.

## 2. Agree on the details

Ask the user for:

- the video file (use its absolute path everywhere below: ffmpeg runs from a temporary directory);
- the text of what is said: a file, or pasted (save it to a text file, exactly as given);
- the model, which sets the language: `AxonPod/voxalign-xlsr-53-<language>` for arabic, chinese, dutch,
  english, finnish, french, german, greek, hungarian, italian, japanese, persian, polish, portuguese,
  russian, spanish; `AxonPod/voxalign-mms-300m` for other languages (add `--language`, e.g. `jpn`,
  mainly for Japanese and Chinese);
- the highlight colour (`#RRGGBB`, default `#FFD700`) and the position (`bottom`, `middle` or `top`,
  default `bottom`).

Use the defaults for the rest. The model is downloaded on first use (about 630 MB).

## 3. Get the resolution

```sh
ffprobe -v error -select_streams v:0 -show_entries stream=width,height -of csv=s=x:p=0 "VIDEO"
```

This prints `WIDTHxHEIGHT`, for example `1280x720`. It is the value of `--resolution`.

## 4. Extract the audio

```sh
ffmpeg -y -i "VIDEO" -vn -ac 1 -ar 16000 audio.wav
```

This works for every format ffmpeg reads. Work in a temporary directory, not next to the user's files.

## 5. Align and write the ASS file

```sh
voxalign --model AxonPod/voxalign-xlsr-53-english --audio audio.wav --text text.txt \
  --format ass --resolution WIDTHxHEIGHT --highlight-color "#FFD700" --position bottom \
  -o subtitles.ass
```

Other options: `--text-color`, `--font`, `--font-size` (default height / 15), `--max-words` (7),
`--max-chars` (42; about 16–20 for Chinese and Japanese), `--max-gap` (2.0 s), `--words` (one word per
subtitle, no highlight). Add `--device cpu` if there is no GPU. Read what voxalign prints: pass on its
warnings (for example words that got no time of their own, such as numbers) to the user.

## 6. Burn the subtitles in

Do not put the real path in the `ass=` filter: `:`, `'`, `\`, `,`, `[` and `]` have a meaning in
ffmpeg filter graphs and break it. Use a simple name instead: keep `subtitles.ass` in the working
directory (a name with only letters, digits, `.` and `-`) and run ffmpeg from that directory.

```sh
ffmpeg -y -i "VIDEO" -vf ass=subtitles.ass -c:a copy "RESULT.EXT"
```

`EXT` is the extension of the input: the same container, so copying the audio always works. Use an
absolute path for `RESULT` too. Do not overwrite the input; name the result for example
`NAME-subtitled.EXT`.

Burning subtitles re-encodes the video. For MP4 and MOV add `-c:v libx264 -crf 18 -preset medium`
(before the output name). For other containers pick an encoder that fits the container, or write MP4
after asking the user.

If the input has several video or audio streams, ffmpeg takes the best of each; say so if it matters.

## 7. Report

Give the user the path of the new video and of the `.ass` file (copy it next to the video; it can be
loaded in other players and editors), and the warnings from voxalign. Say what you did not check.
To see the result, take a frame while a word is spoken: `ffmpeg -y -ss 1.5 -i "RESULT" -frames:v 1 frame.png`.

## Only SRT or VTT

If the user wants subtitle files and no rendered video, skip steps 3 and 6 and use `--format srt` or
`--format vtt` in step 5 (`-o subtitles.srt`). Do not pass the ASS style options.

- SRT: plain text, one phrase per subtitle. Use it for CapCut and DaVinci Resolve.
- VTT: the same, with a time before every word (WebVTT karaoke), for browsers. Resolve users should
  take SRT.
