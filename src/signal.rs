use crate::consts::{
    MAGNITUDE_EPS, MEL_FLOOR, WHISPER_DR_OFFSET, WHISPER_FMAX, WHISPER_FMIN, WHISPER_HOP,
    WHISPER_MEL_FLOOR, WHISPER_N_FFT, WHISPER_NORM, WHISPER_NUM_MELS, WHISPER_SAMPLE_RATE,
    WHISPER_TARGET_LEN,
};
use anyhow::{Result, ensure};
use mel_spec::fbank::{Fbank, FbankConfig};
use mel_spec::mel::SparseMelFilterbank;
use mlx_rs::Array;
use mlx_rs::fft::rfft;
use mlx_rs::ops::indexing::take_axis;
use mlx_rs::ops::{
    arange, concatenate_axis, imag, matmul, maximum, mean_axes, real, reshape, sqrt, transpose_axes,
};

struct StftSpectrum {
    values: Array,
    freq_bins: usize,
    frames: usize,
}

enum SpectrumKind {
    Magnitude { eps: f32 },
    Power,
}

#[derive(Clone, Copy)]
enum MelTransform {
    Ln { floor: f32 },
    Log10 { floor: f32 },
}

pub(crate) fn shift_f0_forced(f0: &Array, semitones: f32) -> Result<Array> {
    let shape = f0.shape().to_vec();
    let factor = 2.0f32.powf(semitones / 12.0);
    let values: Vec<f32> = f0
        .as_slice::<f32>()
        .iter()
        .map(|value| {
            if semitones == 0.0 || *value <= 1.0 {
                *value
            } else {
                *value * factor
            }
        })
        .collect();
    Ok(Array::from_slice(&values, &shape))
}

#[cfg(test)]
mod tests {
    use super::shift_f0_forced;
    use mlx_rs::Array;

    #[test]
    fn shifts_one_cent() {
        let f0 = Array::from_slice(&[440.0f32, 0.0], &[1, 2]);
        let shifted = shift_f0_forced(&f0, 0.01).unwrap();
        shifted.eval().unwrap();
        let values = shifted.as_slice::<f32>();
        let expected = 440.0 * 2.0f32.powf(0.01 / 12.0);

        assert!((values[0] - expected).abs() < 0.0001);
        assert_eq!(values[1], 0.0);
    }
}

pub(crate) fn align_f0_frames(f0: &Array, target_len: i32) -> Result<Array> {
    let source_len = f0.dim(1);
    if source_len == target_len {
        return Ok(f0.clone());
    }
    let indices: Vec<i32> = (0..target_len)
        .map(|idx| ((idx as i64 * source_len as i64) / target_len as i64) as i32)
        .collect();
    take_axis(f0, Array::from_slice(&indices, &[target_len]), 1).map_err(Into::into)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn mel_spectrogram(
    wave: &[f32],
    n_fft: usize,
    num_mels: usize,
    sampling_rate: usize,
    hop_size: usize,
    win_size: usize,
    fmin: f32,
    fmax: Option<f32>,
) -> Result<Array> {
    let spectrum = reflect_stft_spectrum(
        wave,
        n_fft,
        hop_size,
        win_size,
        (n_fft - hop_size) / 2,
        None,
        SpectrumKind::Magnitude { eps: MAGNITUDE_EPS },
    )?;
    let mel_filters = SparseMelFilterbank::from_mel(
        sampling_rate as f64,
        n_fft,
        num_mels,
        Some(fmin as f64),
        fmax.map(|value| value as f64),
        false,
        true,
    );
    let mel = apply_mel_filterbank(
        &spectrum,
        &mel_filters,
        MelTransform::Ln { floor: MEL_FLOOR },
    )?;
    mel.reshape(&[1, num_mels as i32, spectrum.frames as i32])
        .map_err(Into::into)
}

pub(crate) fn kaldi_fbank(wave_16k: &[f32]) -> Result<Array> {
    let fbank = Fbank::new(FbankConfig {
        apply_cmn: false,
        ..FbankConfig::default()
    });
    let features = fbank.compute(wave_16k);
    ensure!(features.nrows() > 0, "wave is too short for Kaldi fbank");
    let output: Vec<f32> = features.iter().copied().collect();
    Ok(Array::from_slice(
        &output,
        &[features.nrows() as i32, features.ncols() as i32],
    ))
}

pub(crate) fn mean_normalize_columns(x: &Array) -> Result<Array> {
    let mean = mean_axes(x, &[0], true)?;
    x.subtract(&mean).map_err(Into::into)
}

pub(crate) fn whisper_log_mel(wave_16k: &[f32]) -> Result<Array> {
    let mut wave = vec![0.0f32; WHISPER_TARGET_LEN];
    let copy_len = wave_16k.len().min(WHISPER_TARGET_LEN);
    wave[..copy_len].copy_from_slice(&wave_16k[..copy_len]);
    let full_frames = 1 + wave.len() / WHISPER_HOP;
    let output_frames = full_frames - 1;
    let spectrum = reflect_stft_spectrum(
        &wave,
        WHISPER_N_FFT,
        WHISPER_HOP,
        WHISPER_N_FFT,
        WHISPER_N_FFT / 2,
        Some(output_frames),
        SpectrumKind::Power,
    )?;
    let mel_filters = SparseMelFilterbank::from_mel(
        WHISPER_SAMPLE_RATE,
        WHISPER_N_FFT,
        WHISPER_NUM_MELS,
        Some(WHISPER_FMIN),
        Some(WHISPER_FMAX),
        false,
        true,
    );
    let mel = apply_mel_filterbank(
        &spectrum,
        &mel_filters,
        MelTransform::Log10 {
            floor: WHISPER_MEL_FLOOR,
        },
    )?;

    let max_value = mel
        .as_slice::<f32>()
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);
    let floor = Array::from_f32(max_value - WHISPER_DR_OFFSET);
    let mel = maximum(&mel, floor)?.add(Array::from_f32(WHISPER_NORM))?;
    let mel = mel.divide(Array::from_f32(WHISPER_NORM))?;
    mel.reshape(&[1, WHISPER_NUM_MELS as i32, output_frames as i32])
        .map_err(Into::into)
}

fn reflect_stft_spectrum(
    wave: &[f32],
    n_fft: usize,
    hop_size: usize,
    win_size: usize,
    pad_size: usize,
    max_frames: Option<usize>,
    kind: SpectrumKind,
) -> Result<StftSpectrum> {
    ensure!(n_fft == win_size, "n_fft and win_size must match");
    ensure!(n_fft > hop_size, "n_fft must be greater than hop_size");
    ensure!(
        wave.len() > pad_size,
        "wave is too short for reflect padding"
    );
    let padded_len = wave.len() + pad_size * 2;
    ensure!(padded_len >= n_fft, "padded wave is shorter than n_fft");
    let available_frames = (padded_len - n_fft) / hop_size + 1;
    let frames = max_frames.unwrap_or(available_frames);
    ensure!(
        frames <= available_frames,
        "requested STFT frame count exceeds available frames"
    );
    ensure!(frames > 0, "no STFT frames available");

    let padded = reflect_centered_wave(wave, pad_size)?;
    let starts = reshape(
        arange::<_, i32>(Some(0), (frames * hop_size) as i32, Some(hop_size as i32))?,
        &[frames as i32, 1],
    )?;
    let offsets = reshape(
        arange::<_, i32>(Some(0), n_fft as i32, Some(1))?,
        &[1, n_fft as i32],
    )?;
    let frame_indices = starts.add(&offsets)?;
    let frames_array = padded.take_axis(&frame_indices, 0)?;
    let window = Array::from_slice(&periodic_hann_window(win_size), &[1, win_size as i32]);
    let fft = rfft(
        &frames_array.multiply(&window)?,
        Some(n_fft as i32),
        Some(-1),
    )?;
    let power = real(&fft)?.square()?.add(&imag(&fft)?.square()?)?;
    let values = match kind {
        SpectrumKind::Magnitude { eps } => sqrt(power.add(Array::from_f32(eps))?)?,
        SpectrumKind::Power => power,
    };
    Ok(StftSpectrum {
        values: transpose_axes(&values, &[1, 0])?,
        freq_bins: n_fft / 2 + 1,
        frames,
    })
}

fn apply_mel_filterbank(
    spectrum: &StftSpectrum,
    mel_filters: &SparseMelFilterbank,
    transform: MelTransform,
) -> Result<Array> {
    ensure!(
        mel_filters.fft_bins() == spectrum.freq_bins,
        "mel filterbank bin count does not match spectrum"
    );
    let num_mels = mel_filters.n_mels();
    let mut dense = vec![0.0f32; num_mels * spectrum.freq_bins];
    for mel_idx in 0..num_mels {
        for weight in mel_filters.weights_for_mel(mel_idx) {
            dense[mel_idx * spectrum.freq_bins + weight.bin] = weight.weight as f32;
        }
    }
    let filters = Array::from_slice(&dense, &[num_mels as i32, spectrum.freq_bins as i32]);
    let mel = matmul(&filters, &spectrum.values)?;
    match transform {
        MelTransform::Ln { floor } => maximum(&mel, Array::from_f32(floor))?
            .log()
            .map_err(Into::into),
        MelTransform::Log10 { floor } => maximum(&mel, Array::from_f32(floor))?
            .log10()
            .map_err(Into::into),
    }
}

fn reflect_centered_wave(wave: &[f32], pad_size: usize) -> Result<Array> {
    let wave = Array::from_slice(wave, &[wave.len() as i32]);
    let left_indices = arange::<_, i32>(Some(pad_size as i32), 0, Some(-1))?;
    let right_indices = arange::<_, i32>(
        Some(wave.shape()[0] - 2),
        wave.shape()[0] - 2 - pad_size as i32,
        Some(-1),
    )?;
    let left = wave.take_axis(&left_indices, 0)?;
    let right = wave.take_axis(&right_indices, 0)?;
    concatenate_axis(&[left, wave, right], 0).map_err(Into::into)
}

fn periodic_hann_window(win_size: usize) -> Vec<f32> {
    apodize::hanning_iter(win_size + 1)
        .take(win_size)
        .map(|value| value as f32)
        .collect()
}
