//! Aligns the text of a recording and prints the time of every word, then the phrases that
//! subtitles would be made of:
//!
//! ```sh
//! cargo run -p voxalign --features decode --example align_file -- MODEL_DIRECTORY AUDIO TEXT
//! ```
//!
//! A model directory comes from Hugging Face, e.g. `hf download AxonPod/voxalign-xlsr-53-english`.

use voxalign::phrases::{PhraseOptions, phrases};
use voxalign::{AlignOptions, Aligner, Device, Element};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let (Some(model), Some(audio), Some(text)) = (args.next(), args.next(), args.next()) else {
        return Err("usage: align_file MODEL_DIRECTORY AUDIO TEXT".into());
    };
    let text = std::fs::read_to_string(text)?;

    let aligner = Aligner::load(model, &Device::default())?;
    let output = aligner.align_file(audio, &text, &AlignOptions::default())?;

    for element in &output.elements {
        match element {
            Element::Aligned { start, end, .. } => {
                println!("{start:6.2}–{end:6.2}  {}", output.text(element));
            }
            // Spaces, line breaks and words the model cannot spell, such as numbers.
            Element::Unaligned { .. } => {}
        }
    }

    println!();
    let options = PhraseOptions {
        max_words: Some(7),
        max_chars: Some(42),
        max_gap: Some(2.0),
    };
    for phrase in phrases(&output, &options) {
        let words = &output.elements[phrase];
        let (first, last) = (words[0].source(), words[words.len() - 1].source());
        let text = output.source[first.start..last.end].split_whitespace();
        println!("{}", text.collect::<Vec<_>>().join(" "));
    }
    Ok(())
}
