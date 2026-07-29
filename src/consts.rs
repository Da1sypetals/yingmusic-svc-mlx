// ---------------------------------------------------------------------------
// Mel spectrogram — SVC (used in core::infer)
// ---------------------------------------------------------------------------
pub(crate) const SVC_N_FFT: usize = 2048;
pub(crate) const SVC_WIN_SIZE: usize = 2048;
pub(crate) const SVC_NUM_MELS: usize = 128;
pub(crate) const SVC_FMIN: f32 = 0.0;
pub(crate) const SVC_HOP_SIZE: usize = 512;

// ---------------------------------------------------------------------------
// Mel spectrogram — Whisper
// ---------------------------------------------------------------------------
pub(crate) const WHISPER_N_FFT: usize = 400;
pub(crate) const WHISPER_HOP: usize = 160;
pub(crate) const WHISPER_SAMPLE_RATE: f64 = 16_000.0;
pub(crate) const WHISPER_NUM_MELS: usize = 80;
pub(crate) const WHISPER_FMIN: f64 = 0.0;
pub(crate) const WHISPER_FMAX: f64 = 8_000.0;
pub(crate) const WHISPER_MEL_FLOOR: f32 = 1.0e-10;
pub(crate) const WHISPER_DR_OFFSET: f32 = 8.0;
pub(crate) const WHISPER_NORM: f32 = 4.0;

// ---------------------------------------------------------------------------
// Mel spectrogram — general
// ---------------------------------------------------------------------------
pub(crate) const MAGNITUDE_EPS: f32 = 1.0e-9;
pub(crate) const MEL_FLOOR: f32 = 1.0e-5;

// ---------------------------------------------------------------------------
// Audio sample rates
// ---------------------------------------------------------------------------
pub(crate) const MODEL_SAMPLE_RATE: u32 = 44_100;
pub(crate) const FEATURE_SAMPLE_RATE: u32 = 16_000;

// ---------------------------------------------------------------------------
// Whisper windowing
// ---------------------------------------------------------------------------
pub(crate) const WHISPER_WINDOW_SECONDS: usize = 30;
pub(crate) const WHISPER_OVERLAP_SECONDS: usize = 5;
pub(crate) const WHISPER_FRAMES_PER_SEC: i32 = 50;
/// `FEATURE_SAMPLE_RATE * WHISPER_WINDOW_SECONDS`
pub(crate) const WHISPER_WINDOW_SAMPLES: usize =
    FEATURE_SAMPLE_RATE as usize * WHISPER_WINDOW_SECONDS;
/// `FEATURE_SAMPLE_RATE * WHISPER_OVERLAP_SECONDS`
pub(crate) const WHISPER_OVERLAP_SAMPLES: usize =
    FEATURE_SAMPLE_RATE as usize * WHISPER_OVERLAP_SECONDS;
/// `WHISPER_FRAMES_PER_SEC * WHISPER_OVERLAP_SECONDS`
pub(crate) const WHISPER_OVERLAP_FRAMES: i32 =
    WHISPER_FRAMES_PER_SEC * WHISPER_OVERLAP_SECONDS as i32;

// ---------------------------------------------------------------------------
// CFM diffusion windowing — matches Python my_inference.py
// ---------------------------------------------------------------------------
/// Seconds of context used in CFM diffusion `sr // hop_length * MAX_CONTEXT_SECONDS`.
pub(crate) const MAX_CONTEXT_SECONDS: usize = 30;
pub(crate) const REFERENCE_WARNING_SECONDS: usize = 30;
pub(crate) const HOP_LENGTH: usize = 512;
pub(crate) const OVERLAP_FRAME_LEN: usize = 16;

// ---------------------------------------------------------------------------
// Whisper log mel — target padding length
// ---------------------------------------------------------------------------
pub(crate) const WHISPER_TARGET_LEN: usize = FEATURE_SAMPLE_RATE as usize * WHISPER_WINDOW_SECONDS;

// ---------------------------------------------------------------------------
// DiT model dimensions
// ---------------------------------------------------------------------------
pub(crate) const DIT_EMBED_DIM: i32 = 768;
pub(crate) const STYLE_DIM: i32 = 192;
