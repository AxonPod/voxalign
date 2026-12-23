/* Prints when each word is spoken. Takes raw 32-bit float samples, mono, 16 kHz, e.g. from
 *     ffmpeg -i speech.wav -ac 1 -ar 16000 -f f32le speech.f32
 * Usage: align MODEL_DIRECTORY speech.f32 "Text of the recording." [gpu]
 */
#include <stdio.h>
#include <stdlib.h>

#include "voxalign.h"

static float *read_samples(const char *path, size_t *count) {
    FILE *file = fopen(path, "rb");
    if (!file) return NULL;
    size_t size = 1 << 20;
    float *samples = malloc(size * sizeof *samples);
    *count = 0;
    while (samples) {
        size_t read = fread(samples + *count, sizeof *samples, size - *count, file);
        *count += read;
        if (read == 0) break;
        if (*count == size) {
            float *larger = realloc(samples, (size *= 2) * sizeof *samples);
            if (!larger) free(samples);
            samples = larger;
        }
    }
    fclose(file);
    return samples;
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s MODEL_DIRECTORY SAMPLES TEXT [gpu]\n", argv[0]);
        return 2;
    }
    size_t count;
    float *samples = read_samples(argv[2], &count);
    if (!samples) {
        perror(argv[2]);
        return 1;
    }

    voxalign_device device = argc > 4 ? VOXALIGN_DEVICE_GPU : VOXALIGN_DEVICE_CPU;
    voxalign_aligner *aligner = voxalign_load(argv[1], device);
    voxalign_result *result = NULL;
    if (aligner) result = voxalign_align(aligner, samples, count, 16000, argv[3], NULL);
    if (result) {
        for (size_t i = 0; i < result->num_elements; i++) {
            const voxalign_element *word = &result->elements[i];
            if (word->aligned) printf("%.2f-%.2f %s\n", word->start, word->end, word->text);
        }
    } else {
        fprintf(stderr, "error: %s\n", voxalign_last_error());
    }

    int status = result ? 0 : 1;
    voxalign_result_free(result);
    voxalign_free(aligner);
    free(samples);
    return status;
}
