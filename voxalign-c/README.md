# voxalign for C

[voxalign](https://github.com/AxonPod/voxalign) finds when each word of a text is spoken in a
recording. This is the same library for C and for every language that can call C.

```c
#include <stdio.h>
#include "voxalign.h"

voxalign_aligner *aligner = voxalign_load("models/my-model", VOXALIGN_DEVICE_GPU);
/* Mono float samples in [-1, 1], at any sample rate. */
voxalign_result *result = NULL;
if (aligner) result = voxalign_align(aligner, samples, num_samples, sample_rate, text, NULL);
if (result) {
    /* Words have times; what lies between them (spaces, punctuation, numbers) does not. */
    for (size_t i = 0; i < result->num_elements; i++) {
        voxalign_element word = result->elements[i];
        if (word.aligned) printf("%.2f-%.2f %s\n", word.start, word.end, word.text);
    }
} else {
    fprintf(stderr, "%s\n", voxalign_last_error());
}
voxalign_result_free(result);
voxalign_free(aligner);
```

[`examples/align.c`](examples/align.c) is a complete program. With the files of a
[release](https://github.com/AxonPod/voxalign/releases) (`voxalign-…-c-….tar.gz` or `.zip`) on macOS
or Linux:

```sh
cc align.c -I. -L. -lvoxalign -Wl,-rpath,. -o align
```

- The library does not download models itself. `hf download AxonPod/voxalign-xlsr-53-english` downloads
  one to the Hugging Face cache and prints its directory for `voxalign_load`. There are
  [models](https://huggingface.co/collections/AxonPod/voxalign-forced-alignment-models) for other
  languages. A directory of your own works too, and if the two files of a model are in different
  places, use `voxalign_load_files`.
- Functions return when they are done. To not wait, call them from a thread of your own; one model
  can be used from several threads.
- `voxalign_options` has the same options and defaults as the command-line program.

## Building

```sh
cargo build --release -p voxalign-c
```

This makes a dynamic and a static library in `target/release` and the header
`voxalign-c/include/voxalign.h`. Features add to it: `decode` reads audio files
(`voxalign_align_file`), `cuda` and `metal` add devices, and `uroman` adds that romanizer. Define
`VOXALIGN_DECODE`, `VOXALIGN_CUDA` or `VOXALIGN_METAL` before including the header to use the first
three.
