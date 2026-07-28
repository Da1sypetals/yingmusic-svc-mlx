use anyhow::{Result, ensure};
use fcpe_mlxrs::{
    CFNaiveMelPE, build_hann_window, build_mel_filterbank, postprocess_f0, wav_to_mel,
};
use mlx_rs::Array;
use std::path::Path;

const SAMPLE_RATE: f32 = 16_000.0;
const FFT_SIZE: i32 = 1_024;
const MEL_BINS: i32 = 128;
const FMIN: f32 = 0.0;
const FMAX: f32 = 8_000.0;
const DECODER_THRESHOLD: f32 = 0.006;

pub(crate) struct FcpeEstimator {
    model: CFNaiveMelPE,
    mel_basis: Array,
    hann_window: Array,
}

impl FcpeEstimator {
    pub(crate) fn load(path: &Path) -> Result<Self> {
        ensure!(
            path.is_file(),
            "FCPE checkpoint not found: {}",
            path.display()
        );
        Ok(Self {
            model: CFNaiveMelPE::load(path),
            mel_basis: build_mel_filterbank(SAMPLE_RATE, FFT_SIZE, MEL_BINS, FMIN, FMAX),
            hann_window: build_hann_window(FFT_SIZE),
        })
    }

    pub(crate) fn estimate(&mut self, audio_16k: &[f32]) -> Result<Array> {
        ensure!(!audio_16k.is_empty(), "cannot estimate F0 from empty audio");
        let waveform = Array::from_slice(audio_16k, &[1, audio_16k.len() as i32]);
        let mel = wav_to_mel(&waveform, &self.mel_basis, &self.hann_window);
        let raw_f0 = self.model.infer(&mel, "local_argmax", DECODER_THRESHOLD);
        let (f0, _) = postprocess_f0(&raw_f0, self.model.f0_min, Some(self.model.f0_max), false);
        let f0 = f0.reshape(&[1, -1])?;
        f0.eval()?;
        Ok(f0)
    }
}
