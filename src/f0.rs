use anyhow::{Result, ensure};
use fcpe_mlxrs::{
    CFNaiveMelPE, build_hann_window, build_mel_filterbank, postprocess_f0, wav_to_mel,
};
use log::info;
use mlx_rs::Array;
use rmvpe_mlx::Rmvpe;
use std::path::{Path, PathBuf};

const SAMPLE_RATE: f32 = 16_000.0;
const FFT_SIZE: i32 = 1_024;
const MEL_BINS: i32 = 128;
const FMIN: f32 = 0.0;
const FMAX: f32 = 8_000.0;
const DECODER_THRESHOLD: f32 = 0.006;
const RMVPE_THRESHOLD: f32 = 0.03;

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum F0Estimator {
    #[default]
    Rmvpe,
    Fcpe,
}

impl F0Estimator {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Rmvpe => "rmvpe",
            Self::Fcpe => "fcpe",
        }
    }
}

pub struct F0Estimators {
    rmvpe: Rmvpe,
    fcpe_path: PathBuf,
    fcpe: Option<FcpeEstimator>,
}

impl F0Estimators {
    pub fn load(rmvpe_path: &Path, fcpe_path: &Path) -> Result<Self> {
        ensure!(
            rmvpe_path.is_file(),
            "RMVPE checkpoint not found: {}",
            rmvpe_path.display()
        );
        Ok(Self {
            rmvpe: Rmvpe::new(rmvpe_path)?,
            fcpe_path: fcpe_path.to_owned(),
            fcpe: None,
        })
    }

    pub(crate) fn estimate(&mut self, estimator: F0Estimator, audio_16k: &[f32]) -> Result<Array> {
        ensure!(!audio_16k.is_empty(), "cannot estimate F0 from empty audio");
        match estimator {
            F0Estimator::Rmvpe => {
                let f0 = self.rmvpe.infer(audio_16k, RMVPE_THRESHOLD)?;
                let f0 = Array::from_slice(&f0, &[1, f0.len() as i32]);
                f0.eval()?;
                Ok(f0)
            }
            F0Estimator::Fcpe => {
                if self.fcpe.is_none() {
                    info!("loading FCPE on first use: {}", self.fcpe_path.display());
                    self.fcpe = Some(FcpeEstimator::load(&self.fcpe_path)?);
                }
                self.fcpe
                    .as_mut()
                    .expect("FCPE must be loaded")
                    .estimate(audio_16k)
            }
        }
    }

    pub fn estimate_f0(&mut self, estimator: F0Estimator, audio_16k: &[f32]) -> Result<Vec<f32>> {
        let f0 = self.estimate(estimator, audio_16k)?;
        Ok(f0.as_slice::<f32>().to_vec())
    }
}

struct FcpeEstimator {
    model: CFNaiveMelPE,
    mel_basis: Array,
    hann_window: Array,
}

impl FcpeEstimator {
    fn load(path: &Path) -> Result<Self> {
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

    fn estimate(&mut self, audio_16k: &[f32]) -> Result<Array> {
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
