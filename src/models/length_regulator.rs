use crate::layers;
use anyhow::{Result, ensure};
use mlx_rs::Array;
use mlx_rs::builder::Builder;
use mlx_rs::error::Exception;
use mlx_rs::macros::ModuleParameters;
use mlx_rs::module::{Module, Param};
use mlx_rs::nn::{self, Conv1d, Embedding, GroupNorm, Linear};
use mlx_rs::ops::indexing::take_axis;
use mlx_rs::ops::{broadcast_to, concatenate_axis, maximum, mean_axes, minimum, sum_axes, tanh};

#[derive(Debug, Clone, ModuleParameters)]
pub(crate) struct LengthRegulator {
    #[param]
    content_in_proj: Linear,
    #[param]
    f0_embedding: Embedding,
    #[param]
    f0_mask: Param<Array>,
    #[param]
    residual_alpha: Param<Array>,
    #[param]
    f0_to_style_proj: Linear,
    #[param]
    f02style_mlp: StyleMlp,
    #[param]
    model: LengthNetwork,
}

impl LengthRegulator {
    pub(crate) fn forward_tensor(
        &mut self,
        content: &Array,
        target_len: i32,
        f0: &Array,
        style: &Array,
    ) -> Result<(Array, Array)> {
        self.forward(LengthRegulatorInput {
            content,
            target_len,
            f0,
            style,
        })
        .map_err(Into::into)
    }

    pub(super) fn new() -> Result<Self, Exception> {
        Ok(Self {
            content_in_proj: layers::linear(768, 768, true)?,
            f0_embedding: layers::embedding(256, 768)?,
            f0_mask: Param::new(Array::zeros::<f32>(&[1, 768])?),
            residual_alpha: Param::new(Array::from_f32(0.5)),
            f0_to_style_proj: layers::linear(768, 192, true)?,
            f02style_mlp: StyleMlp::new()?,
            model: LengthNetwork::new()?,
        })
    }

    fn f0_embedding(&mut self, f0: &Array, target_len: i32) -> Result<Array, Exception> {
        let coarse = f0_to_coarse_cpu(f0, 256).map_err(|err| Exception::custom(err.to_string()))?;
        let emb = self.f0_embedding.forward(&coarse)?;
        nearest_interpolate_btd(&emb, target_len)
    }

    fn style_residual(
        &mut self,
        f0_emb: &Array,
        f0: &Array,
        target_len: i32,
        style: &Array,
    ) -> Result<Array, Exception> {
        let batch = style.dim(0);
        let f0s = self.f0_to_style_proj.forward(f0_emb)?;
        let style_seq = broadcast_to(&style.reshape(&[batch, 1, 192])?, &[batch, target_len, 192])?;
        let res_in = concatenate_axis(&[style_seq, f0s], -1)?;
        let res = tanh(&self.f02style_mlp.forward(&res_in)?)?;

        let voiced = nearest_interpolate_btd(
            &voiced_mask(f0).map_err(|err| Exception::custom(err.to_string()))?,
            target_len,
        )?;
        let s_ref = rms_last(style, 1.0e-6)?;
        let res_rms_t = rms_last(&res, 1.0e-6)?;
        let res_rms =
            sum_axes(&res_rms_t, &[1], true)?.divide(Array::from_f32(target_len as f32))?;
        let target = s_ref
            .reshape(&[batch, 1, 1])?
            .multiply(&self.residual_alpha.value)?;
        let scale = minimum(
            &target.divide(&maximum(&res_rms, Array::from_f32(1.0e-6))?)?,
            Array::from_f32(1.0),
        )?;
        res.multiply(&scale)?.multiply(&voiced)
    }
}

struct LengthRegulatorInput<'a> {
    content: &'a Array,
    target_len: i32,
    f0: &'a Array,
    style: &'a Array,
}

impl Module<LengthRegulatorInput<'_>> for LengthRegulator {
    type Output = (Array, Array);
    type Error = Exception;

    fn forward(&mut self, input: LengthRegulatorInput<'_>) -> Result<Self::Output, Self::Error> {
        let mut x = self.content_in_proj.forward(input.content)?;
        x = nearest_interpolate_btd(&x, input.target_len)?;

        let f0_emb = self.f0_embedding(input.f0, input.target_len)?;
        x = x.add(&f0_emb)?;
        let style_residual =
            self.style_residual(&f0_emb, input.f0, input.target_len, input.style)?;

        x = self.model.forward(&x)?;

        Ok((x, style_residual))
    }

    fn training_mode(&mut self, mode: bool) {
        self.content_in_proj.training_mode(mode);
        self.f0_embedding.training_mode(mode);
        self.f0_to_style_proj.training_mode(mode);
        self.f02style_mlp.training_mode(mode);
        self.model.training_mode(mode);
    }
}

#[derive(Debug, Clone, ModuleParameters)]
struct StyleMlp {
    #[param]
    linear0: Linear,
    #[param]
    linear2: Linear,
}

impl StyleMlp {
    fn new() -> Result<Self, Exception> {
        Ok(Self {
            linear0: layers::linear(384, 192, true)?,
            linear2: layers::linear(192, 192, true)?,
        })
    }
}

impl Module<&Array> for StyleMlp {
    type Output = Array;
    type Error = Exception;

    fn forward(&mut self, x: &Array) -> Result<Self::Output, Self::Error> {
        let x = self.linear0.forward(x)?;
        let x = nn::mish(x)?;
        self.linear2.forward(&x)
    }

    fn training_mode(&mut self, mode: bool) {
        self.linear0.training_mode(mode);
        self.linear2.training_mode(mode);
    }
}

#[derive(Debug, Clone, ModuleParameters)]
struct LengthNetwork {
    #[param]
    conv0: Conv1d,
    #[param]
    norm0: GroupNorm,
    #[param]
    conv1: Conv1d,
    #[param]
    norm1: GroupNorm,
    #[param]
    conv2: Conv1d,
    #[param]
    norm2: GroupNorm,
    #[param]
    conv3: Conv1d,
    #[param]
    norm3: GroupNorm,
    #[param]
    conv4: Conv1d,
}

impl LengthNetwork {
    fn new() -> Result<Self, Exception> {
        Ok(Self {
            conv0: conv1d_768(3, 1)?,
            norm0: group_norm_768()?,
            conv1: conv1d_768(3, 1)?,
            norm1: group_norm_768()?,
            conv2: conv1d_768(3, 1)?,
            norm2: group_norm_768()?,
            conv3: conv1d_768(3, 1)?,
            norm3: group_norm_768()?,
            conv4: conv1d_768(1, 0)?,
        })
    }
}

impl Module<&Array> for LengthNetwork {
    type Output = Array;
    type Error = Exception;

    fn forward(&mut self, x: &Array) -> Result<Self::Output, Self::Error> {
        let x = self.conv0.forward(x)?;
        let x = self.norm0.forward(&x)?;
        let x = nn::mish(x)?;
        let x = self.conv1.forward(&x)?;
        let x = self.norm1.forward(&x)?;
        let x = nn::mish(x)?;
        let x = self.conv2.forward(&x)?;
        let x = self.norm2.forward(&x)?;
        let x = nn::mish(x)?;
        let x = self.conv3.forward(&x)?;
        let x = self.norm3.forward(&x)?;
        let x = nn::mish(x)?;
        self.conv4.forward(&x)
    }

    fn training_mode(&mut self, mode: bool) {
        self.conv0.training_mode(mode);
        self.norm0.training_mode(mode);
        self.conv1.training_mode(mode);
        self.norm1.training_mode(mode);
        self.conv2.training_mode(mode);
        self.norm2.training_mode(mode);
        self.conv3.training_mode(mode);
        self.norm3.training_mode(mode);
        self.conv4.training_mode(mode);
    }
}

fn conv1d_768(kernel_size: i32, padding: i32) -> Result<Conv1d, Exception> {
    layers::conv1d(768, 768, kernel_size, 1, padding, 1, 1, true)
}

fn group_norm_768() -> Result<GroupNorm, Exception> {
    nn::GroupNormBuilder::new(1, 768)
        .pytorch_compatible(true)
        .build()
}

fn nearest_interpolate_btd(x: &Array, target_len: i32) -> Result<Array, Exception> {
    let source_len = x.dim(1);
    if source_len == target_len {
        return Ok(x.clone());
    }
    let indices: Vec<i32> = (0..target_len)
        .map(|idx| ((idx as i64 * source_len as i64) / target_len as i64) as i32)
        .collect();
    take_axis(x, Array::from_slice(&indices, &[target_len]), 1)
}

fn f0_to_coarse_cpu(f0: &Array, bins: i32) -> Result<Array> {
    let shape = f0.shape().to_vec();
    ensure!(shape.len() == 2, "f0 must be [B,T]");
    let f0_mel_min = 1127.0f32 * (1.0 + 50.0f32 / 700.0).ln();
    let f0_mel_max = 1127.0f32 * (1.0 + 1100.0f32 / 700.0).ln();
    let a = (bins - 2) as f32 / (f0_mel_max - f0_mel_min);
    let b = f0_mel_min * a - 1.0;
    let values: Vec<i32> = f0
        .as_slice::<f32>()
        .iter()
        .map(|value| {
            let mel = 1127.0 * (1.0 + *value / 700.0).ln();
            let scaled = if mel > 0.0 { mel * a - b } else { mel };
            let coarse = scaled.round() as i32;
            coarse.clamp(1, bins - 1)
        })
        .collect();
    Ok(Array::from_slice(&values, &shape))
}

fn voiced_mask(f0: &Array) -> Result<Array> {
    let shape = f0.shape().to_vec();
    let mut out_shape = shape.clone();
    out_shape.push(1);
    let values: Vec<f32> = f0
        .as_slice::<f32>()
        .iter()
        .map(|value| if *value > 0.0 { 1.0 } else { 0.0 })
        .collect();
    Ok(Array::from_slice(&values, &out_shape))
}

fn rms_last(x: &Array, eps: f32) -> Result<Array, Exception> {
    mean_axes(&x.multiply(x)?, &[-1], true)?
        .add(Array::from_f32(eps))?
        .sqrt()
}
