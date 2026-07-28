use anyhow::{Context, Result};
use serde::Deserialize;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Deserialize)]
pub(crate) struct YingMusicSvcConfig {
    pub(crate) checkpoints: CheckpointConfig,
    pub(crate) audio: AudioConfig,
    pub(crate) diffusion: DiffusionConfig,
}

#[derive(Debug, Clone, Deserialize)]
pub(crate) struct CheckpointConfig {
    pub(crate) whisper: PathBuf,
    pub(crate) fcpe: PathBuf,
    pub(crate) campplus: PathBuf,
    pub(crate) yingmusic: PathBuf,
    pub(crate) pupu_vocoder: PathBuf,
    pub(crate) pc_nsf_hifigan: PathBuf,
}

#[derive(Debug, Clone, Deserialize)]
pub(crate) struct AudioConfig {
    pub(crate) model_sample_rate: u32,
    pub(crate) feature_sample_rate: u32,
}

#[derive(Debug, Clone, Deserialize)]
pub(crate) struct DiffusionConfig {
    pub(crate) cfg_rate: f32,
}

impl YingMusicSvcConfig {
    pub(crate) fn load(config_path: impl AsRef<Path>) -> Result<Self> {
        let config_path = config_path.as_ref();
        let config_dir = config_path.parent().context("config path has no parent")?;
        let config_text = fs::read_to_string(config_path)
            .with_context(|| format!("failed to read {}", config_path.display()))?;
        let mut config: Self = toml::from_str(&config_text)
            .with_context(|| format!("failed to parse {}", config_path.display()))?;
        config.checkpoints = config.checkpoints.resolve(config_dir);
        Ok(config)
    }
}

impl CheckpointConfig {
    fn resolve(mut self, base_dir: &Path) -> Self {
        self.whisper = resolve_config_path(base_dir, &self.whisper);
        self.fcpe = resolve_config_path(base_dir, &self.fcpe);
        self.campplus = resolve_config_path(base_dir, &self.campplus);
        self.yingmusic = resolve_config_path(base_dir, &self.yingmusic);
        self.pupu_vocoder = resolve_config_path(base_dir, &self.pupu_vocoder);
        self.pc_nsf_hifigan = resolve_config_path(base_dir, &self.pc_nsf_hifigan);
        self
    }
}

fn resolve_config_path(base_dir: &Path, path: &Path) -> PathBuf {
    if path.is_absolute() {
        path.to_path_buf()
    } else {
        base_dir.join(path)
    }
}
