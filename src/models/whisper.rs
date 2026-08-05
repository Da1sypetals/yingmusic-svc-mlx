use crate::layers;
use anyhow::Result;
use mlx_rs::Array;
use mlx_rs::Dtype;
use mlx_rs::builder::Builder;
use mlx_rs::error::Exception;
use mlx_rs::fast::scaled_dot_product_attention;
use mlx_rs::macros::ModuleParameters;
use mlx_rs::module::Module;
use mlx_rs::nn::{self, Conv1d, Embedding, LayerNorm, Linear};
use mlx_rs::ops::indexing::IndexOp;
use std::path::Path;

#[derive(Debug, Clone, ModuleParameters)]
pub(crate) struct WhisperEncoder {
    #[param]
    conv1: Conv1d,
    #[param]
    conv2: Conv1d,
    #[param]
    embed_positions: Embedding,
    #[param]
    layers: Vec<WhisperEncoderLayer>,
    #[param]
    layer_norm: LayerNorm,
}

impl WhisperEncoder {
    pub(crate) fn load(path: &Path) -> Result<Self> {
        let mut model = Self::new()?;
        crate::models::load_safetensors_strict(&mut model, path)?;
        crate::models::cast_module_params(&mut model, Dtype::Float16);
        Ok(model)
    }

    pub(crate) fn forward_tensor(
        &mut self,
        input_features: &Array,
        audio_len_16k: i32,
    ) -> Result<Array> {
        let x = self.forward(input_features)?;
        Ok(x.index((.., 0..(audio_len_16k / 320 + 1), ..)))
    }

    fn new() -> Result<Self, Exception> {
        let conv1 = layers::conv1d(80, 768, 3, 1, 1, 1, 1, true)?;
        let conv2 = layers::conv1d(768, 768, 3, 2, 1, 1, 1, true)?;
        let embed_positions = layers::embedding(1500, 768)?;
        let mut layers = Vec::with_capacity(12);
        for _ in 0..12 {
            layers.push(WhisperEncoderLayer::new()?);
        }
        let layer_norm = layer_norm_768()?;

        Ok(Self {
            conv1,
            conv2,
            embed_positions,
            layers,
            layer_norm,
        })
    }
}

impl Module<&Array> for WhisperEncoder {
    type Output = Array;
    type Error = Exception;

    fn forward(&mut self, input_features: &Array) -> Result<Self::Output, Self::Error> {
        let mut x = input_features.transpose_axes(&[0, 2, 1])?;
        x = nn::gelu(&self.conv1.forward(&x)?)?;
        x = nn::gelu(&self.conv2.forward(&x)?)?;
        x = x.add(&self.embed_positions.weight.value.reshape(&[1, 1500, 768])?)?;

        for layer in &mut self.layers {
            x = layer.forward(&x)?;
        }

        self.layer_norm.forward(&x)
    }

    fn training_mode(&mut self, mode: bool) {
        self.conv1.training_mode(mode);
        self.conv2.training_mode(mode);
        self.embed_positions.training_mode(mode);
        for layer in &mut self.layers {
            layer.training_mode(mode);
        }
        self.layer_norm.training_mode(mode);
    }
}

#[derive(Debug, Clone, ModuleParameters)]
struct WhisperEncoderLayer {
    #[param]
    self_attn: WhisperSelfAttention,
    #[param]
    self_attn_layer_norm: LayerNorm,
    #[param]
    fc1: Linear,
    #[param]
    fc2: Linear,
    #[param]
    final_layer_norm: LayerNorm,
}

impl WhisperEncoderLayer {
    fn new() -> Result<Self, Exception> {
        Ok(Self {
            self_attn: WhisperSelfAttention::new()?,
            self_attn_layer_norm: layer_norm_768()?,
            fc1: layers::linear(768, 3072, true)?,
            fc2: layers::linear(3072, 768, true)?,
            final_layer_norm: layer_norm_768()?,
        })
    }
}

impl Module<&Array> for WhisperEncoderLayer {
    type Output = Array;
    type Error = Exception;

    fn forward(&mut self, x: &Array) -> Result<Self::Output, Self::Error> {
        let residual = x.clone();
        let y = self.self_attn_layer_norm.forward(x)?;
        let y = self.self_attn.forward(&y)?;
        let x = residual.add(&y)?;

        let residual = x.clone();
        let mut y = self.final_layer_norm.forward(&x)?;
        y = self.fc1.forward(&y)?;
        y = nn::gelu(&y)?;
        y = self.fc2.forward(&y)?;
        residual.add(&y)
    }

    fn training_mode(&mut self, mode: bool) {
        self.self_attn.training_mode(mode);
        self.self_attn_layer_norm.training_mode(mode);
        self.fc1.training_mode(mode);
        self.fc2.training_mode(mode);
        self.final_layer_norm.training_mode(mode);
    }
}

#[derive(Debug, Clone, ModuleParameters)]
struct WhisperSelfAttention {
    #[param]
    q_proj: Linear,
    #[param]
    k_proj: Linear,
    #[param]
    v_proj: Linear,
    #[param]
    out_proj: Linear,
}

impl WhisperSelfAttention {
    fn new() -> Result<Self, Exception> {
        Ok(Self {
            q_proj: layers::linear(768, 768, true)?,
            k_proj: layers::linear(768, 768, false)?,
            v_proj: layers::linear(768, 768, true)?,
            out_proj: layers::linear(768, 768, true)?,
        })
    }
}

impl Module<&Array> for WhisperSelfAttention {
    type Output = Array;
    type Error = Exception;

    fn forward(&mut self, x: &Array) -> Result<Self::Output, Self::Error> {
        let batch = x.dim(0);
        let frames = x.dim(1);

        let q = self
            .q_proj
            .forward(x)?
            .multiply(Array::from_f32(0.125))?
            .reshape(&[batch, frames, 12, 64])?
            .transpose_axes(&[0, 2, 1, 3])?;
        let k = self
            .k_proj
            .forward(x)?
            .reshape(&[batch, frames, 12, 64])?
            .transpose_axes(&[0, 2, 1, 3])?;
        let v = self
            .v_proj
            .forward(x)?
            .reshape(&[batch, frames, 12, 64])?
            .transpose_axes(&[0, 2, 1, 3])?;

        let y = scaled_dot_product_attention(&q, &k, &v, 1.0, None, None)?
            .transpose_axes(&[0, 2, 1, 3])?
            .reshape(&[batch, frames, 768])?;
        self.out_proj.forward(&y)
    }

    fn training_mode(&mut self, mode: bool) {
        self.q_proj.training_mode(mode);
        self.k_proj.training_mode(mode);
        self.v_proj.training_mode(mode);
        self.out_proj.training_mode(mode);
    }
}

fn layer_norm_768() -> Result<LayerNorm, Exception> {
    nn::LayerNormBuilder::new(768).eps(1.0e-5).build()
}
