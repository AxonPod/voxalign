//! Audio input: down-mixing to mono, resampling and, with the `decode` feature, reading of
//! audio files with Symphonia (WAV, FLAC, MP3, Ogg Vorbis, M4A, AIFF, CAF, Matroska).

use rubato::audioadapter_buffers::direct::InterleavedSlice;
use rubato::{Fft, FixedSync, Resampler};

use crate::Error;

/// Decoded audio: mono samples in [-1, 1] at `sample_rate`.
#[derive(Debug, Clone, PartialEq)]
pub struct Audio {
    /// Mono samples.
    pub samples: Vec<f32>,
    /// Sample rate in Hz.
    pub sample_rate: u32,
}

impl Audio {
    /// Duration in seconds.
    pub fn duration(&self) -> f64 {
        self.samples.len() as f64 / f64::from(self.sample_rate)
    }
}

/// Averages interleaved channels into one.
pub fn downmix(interleaved: &[f32], channels: usize) -> Vec<f32> {
    interleaved
        .chunks_exact(channels.max(1))
        .map(|frame| frame.iter().sum::<f32>() / frame.len() as f32)
        .collect()
}

/// Resamples mono audio.
pub fn resample(samples: &[f32], from: u32, to: u32) -> Result<Vec<f32>, Error> {
    if from == to || samples.is_empty() {
        return Ok(samples.to_vec());
    }
    let error =
        |e: &dyn std::fmt::Display| Error::Audio(format!("resampling {from} → {to} Hz: {e}"));
    let mut resampler = Fft::<f32>::new(from as usize, to as usize, 1024, 1, FixedSync::Both)
        .map_err(|e| error(&e))?;
    let input = InterleavedSlice::new(samples, 1, samples.len()).map_err(|e| error(&e))?;
    let output = resampler
        .process_all(&input, samples.len(), None)
        .map_err(|e| error(&e))?;
    Ok(output.take_data())
}

/// Decodes an audio file to mono at its own sample rate.
#[cfg(feature = "decode")]
pub fn decode_file(path: impl AsRef<std::path::Path>) -> Result<Audio, Error> {
    use symphonia::core::{formats::TrackType, formats::probe::Hint, io::MediaSourceStream};

    let path = path.as_ref();
    let error = |e: &dyn std::fmt::Display| Error::Audio(format!("{}: {e}", path.display()));

    let file = std::fs::File::open(path).map_err(|e| error(&e))?;
    let stream = MediaSourceStream::new(Box::new(file), Default::default());
    let mut hint = Hint::new();
    if let Some(extension) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(extension);
    }
    let mut format = symphonia::default::get_probe()
        .probe(&hint, stream, Default::default(), Default::default())
        .map_err(|e| error(&e))?;
    let track = format
        .default_track(TrackType::Audio)
        .ok_or_else(|| error(&"no audio track"))?;
    let track_id = track.id;
    let params = track.codec_params.as_ref().and_then(|p| p.audio());
    let mut decoder = symphonia::default::get_codecs()
        .make_audio_decoder(
            params.ok_or_else(|| error(&"unknown audio codec"))?,
            &Default::default(),
        )
        .map_err(|e| error(&e))?;

    let mut audio = Audio {
        samples: Vec::new(),
        sample_rate: 0,
    };
    let mut interleaved = Vec::new();
    // An error here means a file cut short, or a streamed WAV that does not know its own
    // length: use what there is. Damaged packets are skipped.
    while let Ok(Some(packet)) = format.next_packet() {
        if packet.track_id != track_id {
            continue;
        }
        let Ok(decoded) = decoder.decode(&packet) else {
            continue;
        };
        decoded.copy_to_vec_interleaved(&mut interleaved);
        audio.sample_rate = decoded.spec().rate();
        let channels = decoded.spec().channels().count();
        audio.samples.extend(downmix(&interleaved, channels));
    }
    if audio.samples.is_empty() {
        return Err(error(&"no audio in the file"));
    }
    Ok(audio)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn downmix_averages_channels() {
        assert_eq!(downmix(&[1.0, 0.0, 0.5, 0.5], 2), [0.5, 0.5]);
        assert_eq!(downmix(&[0.1, 0.2], 1), [0.1, 0.2]);
    }

    #[test]
    fn resample_keeps_duration_and_frequency() {
        let tone = |rate: u32| -> Vec<f32> {
            (0..rate)
                .map(|i| (std::f32::consts::TAU * 440.0 * i as f32 / rate as f32).sin())
                .collect()
        };
        let out = resample(&tone(44_100), 44_100, 16_000).unwrap();
        assert!(out.len().abs_diff(16_000) <= 1);
        // Away from the edges it is the same tone.
        for (got, want) in out.iter().zip(tone(16_000)).take(15_000).skip(1_000) {
            assert!((got - want).abs() < 0.05);
        }
    }

    #[cfg(feature = "decode")]
    #[test]
    fn decodes_streamed_wav_and_rejects_other_files() {
        let path = std::env::temp_dir().join(format!("voxalign-{}.wav", std::process::id()));
        let decode = |bytes: &[u8]| {
            std::fs::write(&path, bytes).unwrap();
            decode_file(&path)
        };
        // 16 kHz stereo, 16 bits, declared length unknown (as written by a TTS server).
        let mut wav = b"RIFF\xff\xff\xff\xffWAVEfmt \x10\0\0\0\x01\0\x02\0".to_vec();
        wav.extend(b"\x80\x3e\0\0\0\xfa\0\0\x04\0\x10\0data\xff\xff\xff\xff");
        for i in 0..5_000i16 {
            wav.extend(i.to_le_bytes());
            wav.extend(0i16.to_le_bytes());
        }
        let audio = decode(&wav);
        let invalid = decode(b"hello world, not audio");
        std::fs::remove_file(&path).unwrap();

        let audio = audio.unwrap();
        assert_eq!((audio.sample_rate, audio.samples.len()), (16_000, 5_000));
        assert_eq!(audio.samples[4_000], 2_000.0 / 32_768.0);
        assert!(matches!(invalid, Err(Error::Audio(_))));
    }
}
