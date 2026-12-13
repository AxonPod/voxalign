use thiserror::Error;

/// Any voxalign error.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum Error {
    /// The alignment stage failed.
    #[error(transparent)]
    Align(#[from] AlignError),
    /// A model could not be loaded, converted or run.
    #[error("model: {0}")]
    Model(String),
    /// Audio could not be decoded or resampled.
    #[error("audio: {0}")]
    Audio(String),
    /// Invalid options or input.
    #[error("invalid input: {0}")]
    InvalidOptions(String),
    /// File system error.
    #[error(transparent)]
    Io(#[from] std::io::Error),
    /// Malformed JSON.
    #[error(transparent)]
    Json(#[from] serde_json::Error),
}

/// Errors of the alignment stage.
#[derive(Debug, Error, Clone, PartialEq)]
#[non_exhaustive]
pub enum AlignError {
    /// The emission buffer length is not a multiple of the number of classes,
    /// or there are no classes at all.
    #[error(
        "emissions have {len} values, which is not a whole number of rows of {num_classes} classes"
    )]
    BadEmissionsShape {
        /// Length of the flat buffer.
        len: usize,
        /// Declared number of classes per frame.
        num_classes: usize,
    },
    /// No frames to align against.
    #[error("emissions contain no frames")]
    EmptyEmissions,
    /// Nothing to align.
    #[error("the target sequence is empty")]
    EmptyTargets,
    /// The blank index is not a valid class.
    #[error("blank index {blank} is out of range for {num_classes} classes")]
    BlankOutOfRange {
        /// Blank index.
        blank: u32,
        /// Number of classes.
        num_classes: usize,
    },
    /// A target is not a valid class.
    #[error("target {target} at position {position} is out of range for {num_classes} classes")]
    TargetOutOfRange {
        /// Offending target.
        target: u32,
        /// Its position in the target sequence.
        position: usize,
        /// Number of classes.
        num_classes: usize,
    },
    /// A target equals the blank index.
    #[error("target at position {position} is the blank index {blank}")]
    TargetIsBlank {
        /// Position in the target sequence.
        position: usize,
        /// Blank index.
        blank: u32,
    },
    /// CTC needs at least one frame per target plus one per repeated pair.
    #[error(
        "audio too short for the transcript: {num_frames} frames, at least {required} needed \
         ({num_targets} tokens + {num_repeats} repeats)"
    )]
    TooFewFrames {
        /// Available frames.
        num_frames: usize,
        /// Required frames (`num_targets + num_repeats`).
        required: usize,
        /// Number of targets.
        num_targets: usize,
        /// Number of adjacent equal target pairs.
        num_repeats: usize,
    },
    /// The back-pointers of the alignment do not fit in memory.
    #[error("not enough memory to align a recording this long; split it into parts")]
    OutOfMemory,
    /// The alignment path does not match the token units (internal invariant broken).
    #[error("alignment path does not match the transcript units: {0}")]
    SpanMismatch(String),
}
