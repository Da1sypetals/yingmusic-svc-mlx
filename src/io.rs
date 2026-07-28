use anyhow::{Context, Result, ensure};
use hound::{SampleFormat, WavSpec, WavWriter};
use mlx_rs::ops::indexing::IndexOp;
use mlx_rs::ops::{PadMode, arange, conv1d, maximum, minimum, pad, which};
use mlx_rs::{Array, Dtype};
use std::path::Path;

const AAC_PRIMING_FRAMES: usize = 2_112;

pub(crate) fn load_audio_mono(path: impl AsRef<Path>, target_sample_rate: u32) -> Result<Vec<f32>> {
    let path = path.as_ref();
    let decoded = oxiaudio_decode::decode_file(path)
        .with_context(|| format!("failed to decode audio {}", path.display()))?;
    let channels = decoded.channels.channel_count();
    ensure!(
        channels > 0,
        "decoded audio has no channels: {}",
        path.display()
    );
    ensure!(
        !decoded.samples.is_empty(),
        "decoded audio is empty: {}",
        path.display()
    );
    ensure!(
        decoded.samples.len() % channels == 0,
        "decoded sample count {} is not divisible by channel count {channels}: {}",
        decoded.samples.len(),
        path.display()
    );

    let mono = if channels == 1 {
        decoded.samples
    } else {
        decoded
            .samples
            .chunks_exact(channels)
            .map(|frame| frame.iter().copied().sum::<f32>() / channels as f32)
            .collect()
    };
    let mono = trim_encoder_delay(path, mono)?;
    resample_mono(&mono, decoded.sample_rate, target_sample_rate)
}

pub(crate) fn write_float_wav(
    path: impl AsRef<Path>,
    samples: &[f32],
    sample_rate: u32,
) -> Result<()> {
    let spec = WavSpec {
        channels: 1,
        sample_rate,
        bits_per_sample: 32,
        sample_format: SampleFormat::Float,
    };
    let mut writer = WavWriter::create(path.as_ref(), spec)
        .with_context(|| format!("failed to create output wav {}", path.as_ref().display()))?;
    for sample in samples {
        writer.write_sample(sample.clamp(-1.0, 1.0))?;
    }
    writer.finalize()?;
    Ok(())
}

pub(crate) fn resample_mono(
    input: &[f32],
    source_sample_rate: u32,
    target_sample_rate: u32,
) -> Result<Vec<f32>> {
    ensure!(!input.is_empty(), "cannot resample empty audio");
    ensure!(
        source_sample_rate > 0,
        "source sample rate must be positive"
    );
    ensure!(
        target_sample_rate > 0,
        "target sample rate must be positive"
    );
    if source_sample_rate == target_sample_rate {
        return Ok(input.to_vec());
    }

    let source_sample_rate = source_sample_rate as i32;
    let target_sample_rate = target_sample_rate as i32;
    let gcd = gcd_i32(source_sample_rate, target_sample_rate);
    let source_rate = source_sample_rate / gcd;
    let target_rate = target_sample_rate / gcd;
    let (kernel, width) = sinc_resample_kernel(source_rate, target_rate, 6, 0.99)?;
    apply_sinc_resample_kernel(input, source_rate, target_rate, &kernel, width)
}

fn trim_encoder_delay(path: &Path, samples: Vec<f32>) -> Result<Vec<f32>> {
    if !has_aac_container_extension(path) {
        return Ok(samples);
    }
    ensure!(
        samples.len() > AAC_PRIMING_FRAMES,
        "AAC audio is shorter than encoder delay: {} samples in {}",
        samples.len(),
        path.display()
    );
    Ok(samples[AAC_PRIMING_FRAMES..].to_vec())
}

fn has_aac_container_extension(path: &Path) -> bool {
    path.extension()
        .and_then(|extension| extension.to_str())
        .map(|extension| {
            matches!(
                extension.to_ascii_lowercase().as_str(),
                "aac" | "m4a" | "mp4"
            )
        })
        .unwrap_or(false)
}

fn sinc_resample_kernel(
    source_rate: i32,
    target_rate: i32,
    lowpass_filter_width: i32,
    rolloff: f32,
) -> Result<(Array, i32)> {
    ensure!(
        lowpass_filter_width > 0,
        "lowpass filter width must be positive"
    );
    let base_freq = source_rate.min(target_rate) as f32 * rolloff;
    let width = ((lowpass_filter_width as f32 * source_rate as f32) / base_freq).ceil() as i32;

    let idx = arange::<_, f32>(Some(-width), width + source_rate, Some(1))?
        .reshape(&[1, 1, width * 2 + source_rate])?
        .divide(Array::from_f32(source_rate as f32))?;
    let t_offsets = arange::<_, f32>(Some(0), -target_rate, Some(-1))?
        .reshape(&[target_rate, 1, 1])?
        .divide(Array::from_f32(target_rate as f32))?;
    let t = t_offsets.add(&idx)?.multiply(Array::from_f32(base_freq))?;
    let t = maximum(
        minimum(&t, Array::from_f32(lowpass_filter_width as f32))?,
        Array::from_f32(-(lowpass_filter_width as f32)),
    )?;

    let window_arg = t
        .multiply(Array::from_f32(std::f32::consts::PI))?
        .divide(Array::from_f32(lowpass_filter_width as f32 * 2.0))?;
    let window = window_arg.cos()?.square()?;

    let t = t.multiply(Array::from_f32(std::f32::consts::PI))?;
    let sinc = which(
        t.eq(Array::from_f32(0.0))?,
        Array::from_f32(1.0),
        t.sin()?.divide(&t)?,
    )?;
    let scale = base_freq / source_rate as f32;
    let kernels = sinc
        .multiply(&window)?
        .multiply(Array::from_f32(scale))?
        .transpose_axes(&[0, 2, 1])?
        .as_dtype(Dtype::Float32)?;
    Ok((kernels, width))
}

fn apply_sinc_resample_kernel(
    input: &[f32],
    source_rate: i32,
    target_rate: i32,
    kernel: &Array,
    width: i32,
) -> Result<Vec<f32>> {
    let length = input.len() as i32;
    let target_length = ((target_rate as i64 * input.len() as i64 + source_rate as i64 - 1)
        / source_rate as i64) as i32;
    let waveform = Array::from_slice(input, &[1, length, 1]);
    let waveform = pad(
        &waveform,
        &[(0, 0), (width, width + source_rate), (0, 0)],
        None,
        Some(PadMode::Constant),
    )?;
    let resampled = conv1d(
        &waveform,
        kernel,
        Some(source_rate),
        Some(0),
        Some(1),
        Some(1),
    )?;
    let resampled = resampled.reshape(&[1, -1])?.index((.., ..target_length));
    resampled.eval()?;
    Ok(resampled.as_slice::<f32>().to_vec())
}

fn gcd_i32(mut a: i32, mut b: i32) -> i32 {
    while b != 0 {
        let remainder = a % b;
        a = b;
        b = remainder;
    }
    a.abs()
}
