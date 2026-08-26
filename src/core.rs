use crate::consts::{
    DIT_EMBED_DIM, FEATURE_SAMPLE_RATE, HOP_LENGTH, MAX_CONTEXT_SECONDS, MODEL_SAMPLE_RATE,
    OVERLAP_FRAME_LEN, REFERENCE_WARNING_SECONDS, STYLE_DIM, SVC_FMIN, SVC_HOP_SIZE, SVC_N_FFT,
    SVC_NUM_MELS, SVC_WIN_SIZE, WHISPER_OVERLAP_FRAMES, WHISPER_OVERLAP_SAMPLES,
    WHISPER_WINDOW_SAMPLES,
};
use crate::f0::{F0Estimator, F0Estimators};
use crate::io::{load_audio_mono, resample_mono, write_float_wav};
use crate::models::YingMusicModel;
use crate::models::campplus::CampPlus;
use crate::models::whisper::WhisperEncoder;
use crate::signal::{
    align_f0_frames, kaldi_fbank, mean_normalize_columns, mel_spectrogram, shift_f0_forced,
    whisper_log_mel,
};
use anyhow::{Result, ensure};
use log::{info, warn};
use mlx_rs::Array;
use mlx_rs::Dtype;
use mlx_rs::ops::indexing::IndexOp;
use mlx_rs::ops::{concatenate_axis, zeros_dtype};
use mlx_rs::random;
use pc_nsf_hifigan::PcNsfHifigan;
use pupu_vocoder::PupuVocoder;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

pub struct YingMusicSvcPaths {
    pub whisper: PathBuf,
    pub rmvpe: PathBuf,
    pub fcpe: PathBuf,
    pub campplus: PathBuf,
    pub yingmusic: PathBuf,
    pub pupu_vocoder: PathBuf,
    pub pc_nsf_hifigan: PathBuf,
}

pub struct InferParams {
    pub f0_estimator: F0Estimator,
    pub diffusion_steps: usize,
    pub pitch_shift: f32,
    pub pitch_fine_tune_cents: f32,
    pub cfg_rate: f32,
    pub input_gain_db: f32,
    pub keep_first_vocoder_output: bool,
    pub collect_video_mel: bool,
}

pub struct MelVideo {
    pub steps: usize,
    pub num_mels: usize,
    pub num_frames: usize,
    pub values: Vec<f32>,
}

pub struct InferResult {
    pub mel_video: Option<MelVideo>,
}

pub struct InferSamplesResult {
    pub audio: Vec<f32>,
    pub first_vocoder: Option<Vec<f32>>,
    pub f0: Vec<f32>,
}

#[derive(Debug, Clone, Copy)]
pub struct Cancelled;

impl std::fmt::Display for Cancelled {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("inference cancelled")
    }
}

impl std::error::Error for Cancelled {}

pub enum Progress {
    Stage(&'static str),
    Diffusion {
        done: usize,
        total: usize,
    },
    ChunkStage {
        name: &'static str,
        chunk: usize,
        total: usize,
    },
}

pub struct YingMusicSvc {
    whisper: WhisperEncoder,
    f0_estimators: F0Estimators,
    campplus: CampPlus,
    model: YingMusicModel,
    pupu_vocoder: PupuVocoder,
    pc_nsf_hifigan: PcNsfHifigan,
}

impl YingMusicSvc {
    pub fn new(paths: &YingMusicSvcPaths) -> Result<Self> {
        let total_start = Instant::now();
        let whisper = time_stage("load whisper", || WhisperEncoder::load(&paths.whisper))?;
        let f0_estimators = time_stage("load rmvpe", || {
            F0Estimators::load(&paths.rmvpe, &paths.fcpe)
        })?;
        let campplus = time_stage("load campplus", || CampPlus::load(&paths.campplus))?;
        let model = time_stage("load yingmusic", || YingMusicModel::load(&paths.yingmusic))?;
        let pupu_vocoder = time_stage("load pupu vocoder", || {
            PupuVocoder::load(&paths.pupu_vocoder)
        })?;
        let pc_nsf_hifigan = time_stage("load pc-nsf-hifigan", || {
            PcNsfHifigan::load(&paths.pc_nsf_hifigan)
        })?;
        print_timing("load total", total_start.elapsed());

        Ok(Self {
            whisper,
            f0_estimators,
            campplus,
            model,
            pupu_vocoder,
            pc_nsf_hifigan,
        })
    }

    pub fn infer<F: FnMut(Progress)>(
        &mut self,
        source_audio: impl AsRef<Path>,
        target_audio: impl AsRef<Path>,
        params: &InferParams,
        output_path: impl AsRef<Path>,
        first_vocoder_output_path: Option<&Path>,
        mut progress: Option<&mut F>,
    ) -> Result<InferResult> {
        validate_params(params)?;
        ensure!(
            params.keep_first_vocoder_output == first_vocoder_output_path.is_some(),
            "first vocoder output path must match keep_first_vocoder_output"
        );
        let total_start = Instant::now();
        if let Some(cb) = progress.as_mut() {
            cb(Progress::Stage("load audio"));
        }
        let mut source_audio = time_stage("load source audio", || {
            load_audio_mono(source_audio, MODEL_SAMPLE_RATE)
        })?;
        time_stage("apply input gain", || {
            apply_gain_db(&mut source_audio, params.input_gain_db);
            Ok(())
        })?;
        let reference_audio = time_stage("load reference audio", || {
            load_audio_mono(target_audio, MODEL_SAMPLE_RATE)
        })?;

        let mut adapter = |event: Progress| {
            if let Some(cb) = progress.as_mut() {
                cb(event);
            }
            true
        };
        let (waveforms, _) =
            self.run_pipeline(&source_audio, &reference_audio, params, Some(&mut adapter))?;

        adapter(Progress::Stage("write output"));
        time_stage("write output wav", || {
            write_float_wav(output_path, &waveforms.output, MODEL_SAMPLE_RATE)
        })?;
        if let (Some(output_path), Some(waveform)) = (
            first_vocoder_output_path,
            waveforms.first_vocoder.as_deref(),
        ) {
            adapter(Progress::Stage("write first vocoder output"));
            time_stage("write first vocoder output wav", || {
                write_float_wav(output_path, waveform, MODEL_SAMPLE_RATE)
            })?;
        }
        print_timing("inference total", total_start.elapsed());
        Ok(InferResult {
            mel_video: waveforms.mel_video,
        })
    }

    pub fn infer_samples<F: FnMut(Progress) -> bool>(
        &mut self,
        source_44k: &[f32],
        reference_44k: &[f32],
        params: &InferParams,
        progress: Option<&mut F>,
    ) -> Result<InferSamplesResult> {
        validate_params(params)?;
        ensure!(
            !params.collect_video_mel,
            "infer_samples does not support collect_video_mel"
        );
        ensure!(!source_44k.is_empty(), "source audio is empty");
        ensure!(!reference_44k.is_empty(), "reference audio is empty");
        let total_start = Instant::now();
        let mut source_audio = source_44k.to_vec();
        time_stage("apply input gain", || {
            apply_gain_db(&mut source_audio, params.input_gain_db);
            Ok(())
        })?;
        let (waveforms, f0) = self.run_pipeline(&source_audio, reference_44k, params, progress)?;
        print_timing("inference total", total_start.elapsed());
        Ok(InferSamplesResult {
            audio: waveforms.output,
            first_vocoder: waveforms.first_vocoder,
            f0,
        })
    }

    // source_audio 为已施加增益的 44.1k 单声道，reference_audio 为 44.1k 单声道
    fn run_pipeline<F: FnMut(Progress) -> bool>(
        &mut self,
        source_audio: &[f32],
        reference_audio: &[f32],
        params: &InferParams,
        mut progress: Option<&mut F>,
    ) -> Result<(VocoderWaveforms, Vec<f32>)> {
        macro_rules! stage {
            ($name:expr) => {
                if let Some(cb) = progress.as_mut() {
                    if !cb(Progress::Stage($name)) {
                        return Err(Cancelled.into());
                    }
                }
            };
        }

        let source_audio_16k = time_stage("resample source audio", || {
            resample_mono(source_audio, MODEL_SAMPLE_RATE, FEATURE_SAMPLE_RATE)
        })?;
        warn_long_reference(reference_audio, MODEL_SAMPLE_RATE);
        let reference_audio_16k = time_stage("resample reference audio", || {
            resample_mono(reference_audio, MODEL_SAMPLE_RATE, FEATURE_SAMPLE_RATE)
        })?;

        stage!("extract features");
        let source_mel = time_stage("source mel", || {
            let value = mel_spectrogram(
                source_audio,
                SVC_N_FFT,
                SVC_NUM_MELS,
                MODEL_SAMPLE_RATE as usize,
                SVC_HOP_SIZE,
                SVC_WIN_SIZE,
                SVC_FMIN,
                None,
            )?;
            value.eval()?;
            Ok(value)
        })?;
        let prompt = time_stage("reference mel", || {
            let value = mel_spectrogram(
                reference_audio,
                SVC_N_FFT,
                SVC_NUM_MELS,
                MODEL_SAMPLE_RATE as usize,
                SVC_HOP_SIZE,
                SVC_WIN_SIZE,
                SVC_FMIN,
                None,
            )?;
            value.eval()?;
            Ok(value)
        })?;

        stage!("encode content");
        let reference_fbank = time_stage("reference fbank", || kaldi_fbank(&reference_audio_16k))?;
        let normalized_reference_fbank = time_stage("normalize reference fbank", || {
            mean_normalize_columns(&reference_fbank)
        })?;
        let style = time_stage("campplus style", || {
            let value = self.campplus.forward_tensor(&normalized_reference_fbank)?;
            value.eval()?;
            Ok(value)
        })?;
        let source_content =
            time_stage("source whisper", || self.whisper_content(&source_audio_16k))?;
        let reference_content = time_stage("reference whisper", || {
            self.whisper_content(&reference_audio_16k)
        })?;
        let source_f0_stage = format!("source {}", params.f0_estimator.name());
        let source_f0 = time_stage(&source_f0_stage, || {
            self.f0_estimators
                .estimate(params.f0_estimator, &source_audio_16k)
        })?;
        let reference_f0_stage = format!("reference {}", params.f0_estimator.name());
        let reference_f0 = time_stage(&reference_f0_stage, || {
            self.f0_estimators
                .estimate(params.f0_estimator, &reference_audio_16k)
        })?;
        let shifted_source_f0 = time_stage("shift source f0", || {
            let value = shift_f0_forced(
                &source_f0,
                params.pitch_shift + params.pitch_fine_tune_cents / 100.0,
            )?;
            value.eval()?;
            Ok(value)
        })?;
        let aligned_source_f0 = time_stage("align source f0", || {
            let value = align_f0_frames(&shifted_source_f0, source_mel.dim(2))?;
            value.eval()?;
            Ok(value)
        })?;

        let (cond, style_cond) = time_stage("source length regulator", || {
            let values = self.model.length_regulator.forward_tensor(
                &source_content,
                source_mel.dim(2),
                &shifted_source_f0,
                &style,
            )?;
            values.0.eval()?;
            values.1.eval()?;
            Ok(values)
        })?;
        let (prompt_condition, style_prompt) = time_stage("reference length regulator", || {
            let values = self.model.length_regulator.forward_tensor(
                &reference_content,
                prompt.dim(2),
                &reference_f0,
                &style,
            )?;
            values.0.eval()?;
            values.1.eval()?;
            Ok(values)
        })?;

        stage!("diffusion");
        let waveforms = time_stage("diffusion and vocoder", || {
            self.diffuse_and_vocode_chunks(
                &prompt,
                &cond,
                &style_cond,
                &prompt_condition,
                &style_prompt,
                &style,
                &aligned_source_f0,
                params,
                progress.as_deref_mut(),
            )
        })?;
        let f0 = source_f0.as_slice::<f32>().to_vec();
        Ok((waveforms, f0))
    }

    fn whisper_content(&mut self, audio_16k: &[f32]) -> Result<Array> {
        if audio_16k.len() <= WHISPER_WINDOW_SAMPLES {
            return self.whisper_content_chunk(audio_16k);
        }

        let mut chunks = Vec::new();
        let mut buffer = Vec::new();
        let mut traversed_samples = 0usize;
        while traversed_samples < audio_16k.len() {
            let chunk = if buffer.is_empty() {
                let end = (traversed_samples + WHISPER_WINDOW_SAMPLES).min(audio_16k.len());
                audio_16k[traversed_samples..end].to_vec()
            } else {
                let end = (traversed_samples + WHISPER_WINDOW_SAMPLES - WHISPER_OVERLAP_SAMPLES)
                    .min(audio_16k.len());
                let mut chunk = Vec::with_capacity(buffer.len() + end - traversed_samples);
                chunk.extend_from_slice(&buffer);
                chunk.extend_from_slice(&audio_16k[traversed_samples..end]);
                chunk
            };

            let content = self.whisper_content_chunk(&chunk)?;
            let content = if traversed_samples == 0 {
                content
            } else {
                content.index((.., WHISPER_OVERLAP_FRAMES.., ..))
            };
            chunks.push(content);

            let buffer_start = chunk.len().saturating_sub(WHISPER_OVERLAP_SAMPLES);
            buffer = chunk[buffer_start..].to_vec();
            traversed_samples += if traversed_samples == 0 {
                WHISPER_WINDOW_SAMPLES
            } else {
                chunk.len() - WHISPER_OVERLAP_SAMPLES
            };
        }

        let refs = chunks.iter().collect::<Vec<_>>();
        let content = concatenate_axis(&refs, 1)?;
        content.eval()?;
        Ok(content)
    }

    fn whisper_content_chunk(&mut self, audio_16k: &[f32]) -> Result<Array> {
        let mel = whisper_log_mel(audio_16k)?;
        let mel = mel.as_dtype(Dtype::Float16)?;
        let content = self.whisper.forward_tensor(&mel, audio_16k.len() as i32)?;
        content.as_dtype(Dtype::Float32).map_err(Into::into)
    }

    #[allow(clippy::too_many_arguments)]
    fn diffuse_and_vocode_chunks<F: FnMut(Progress) -> bool>(
        &mut self,
        prompt: &Array,
        cond: &Array,
        style_cond: &Array,
        prompt_condition: &Array,
        style_prompt: &Array,
        style: &Array,
        aligned_source_f0: &Array,
        params: &InferParams,
        mut progress: Option<&mut F>,
    ) -> Result<VocoderWaveforms> {
        let max_context_window = MODEL_SAMPLE_RATE as usize / HOP_LENGTH * MAX_CONTEXT_SECONDS;
        let source_frames = cond.dim(1) as usize;
        let prompt_len = prompt.dim(2) as usize;
        let max_source_window = if max_context_window > prompt_len + OVERLAP_FRAME_LEN {
            max_context_window - prompt_len
        } else {
            source_frames
        };
        let overlap_wave_len = OVERLAP_FRAME_LEN * HOP_LENGTH;

        let mut processed_frames = 0usize;
        let mut generated_output = Vec::new();
        let mut previous_output_overlap = Vec::new();
        let mut generated_first_vocoder = params.keep_first_vocoder_output.then(Vec::new);
        let mut previous_first_vocoder_overlap = params.keep_first_vocoder_output.then(Vec::new);
        let video_frames = source_frames.min(1280);
        let video_steps = params.diffusion_steps + 1;
        let mut video_values = params
            .collect_video_mel
            .then(|| vec![0.0; video_steps * SVC_NUM_MELS * video_frames]);
        let mut video_weights = params.collect_video_mel.then(|| vec![0.0; video_frames]);
        let mut chunk_index = 0usize;
        let total_chunks =
            count_diffusion_chunks(source_frames, max_source_window, OVERLAP_FRAME_LEN);
        while processed_frames < source_frames {
            let end = (processed_frames + max_source_window).min(source_frames);
            let is_last_chunk = end >= source_frames;
            let chunk_cond = cond.index((.., processed_frames as i32..end as i32, ..));
            let cat_condition = concatenate_axis(&[prompt_condition.clone(), chunk_cond], 1)?;
            let chunk_style_cond = style_cond.index((.., processed_frames as i32..end as i32, ..));
            let cat_style_cond = concatenate_axis(&[style_prompt.clone(), chunk_style_cond], 1)?;
            let chunk_f0 = aligned_source_f0.index((.., processed_frames as i32..end as i32));

            let (chunk_mel_frames, chunk_waveforms) = self.diffuse_and_vocode_chunk(
                prompt,
                &cat_condition,
                &cat_style_cond,
                style,
                &chunk_f0,
                params,
                chunk_index,
                total_chunks,
                progress.as_deref_mut(),
            )?;
            if let Some(chunk_mel_steps) = chunk_waveforms.mel_steps.as_deref() {
                if let Some(cb) = progress.as_mut()
                    && !cb(Progress::ChunkStage {
                        name: "collect video mel",
                        chunk: chunk_index + 1,
                        total: total_chunks,
                    })
                {
                    return Err(Cancelled.into());
                }
                accumulate_video_mel(
                    video_values
                        .as_mut()
                        .expect("video values must be initialized"),
                    video_weights
                        .as_mut()
                        .expect("video weights must be initialized"),
                    chunk_mel_steps,
                    video_steps,
                    chunk_mel_frames,
                    processed_frames,
                    source_frames,
                    processed_frames == 0,
                    is_last_chunk,
                )?;
            }
            if let Some(cb) = progress.as_mut()
                && !cb(Progress::ChunkStage {
                    name: "stitch audio",
                    chunk: chunk_index + 1,
                    total: total_chunks,
                })
            {
                return Err(Cancelled.into());
            }
            stitch_chunk(
                &mut generated_output,
                &mut previous_output_overlap,
                &chunk_waveforms.output,
                processed_frames == 0,
                is_last_chunk,
                overlap_wave_len,
            )?;
            ensure!(
                chunk_waveforms.first_vocoder.is_some() == params.keep_first_vocoder_output,
                "first vocoder chunk output does not match inference parameters"
            );
            if let Some(chunk_first_vocoder) = chunk_waveforms.first_vocoder.as_deref() {
                stitch_chunk(
                    generated_first_vocoder
                        .as_mut()
                        .expect("first vocoder output must be initialized"),
                    previous_first_vocoder_overlap
                        .as_mut()
                        .expect("first vocoder overlap must be initialized"),
                    chunk_first_vocoder,
                    processed_frames == 0,
                    is_last_chunk,
                    overlap_wave_len,
                )?;
            }
            if is_last_chunk {
                break;
            }

            processed_frames += chunk_mel_frames - OVERLAP_FRAME_LEN;
            chunk_index += 1;
        }

        if video_values.is_some()
            && let Some(cb) = progress.as_mut()
            && !cb(Progress::Stage("assemble video mel"))
        {
            return Err(Cancelled.into());
        }
        let mel_video = match (video_values, video_weights) {
            (Some(mut values), Some(weights)) => {
                for step in 0..video_steps {
                    for mel in 0..SVC_NUM_MELS {
                        let row_offset = (step * SVC_NUM_MELS + mel) * video_frames;
                        for frame in 0..video_frames {
                            ensure!(weights[frame] > 0.0, "video mel frame has no samples");
                            values[row_offset + frame] /= weights[frame];
                        }
                    }
                }
                Some(MelVideo {
                    steps: video_steps,
                    num_mels: SVC_NUM_MELS,
                    num_frames: video_frames,
                    values,
                })
            }
            (None, None) => None,
            _ => unreachable!("video mel buffers must be initialized together"),
        };

        Ok(VocoderWaveforms {
            output: generated_output,
            first_vocoder: generated_first_vocoder,
            mel_video,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn diffuse_and_vocode_chunk<F: FnMut(Progress) -> bool>(
        &mut self,
        prompt: &Array,
        cat_condition: &Array,
        cat_style_cond: &Array,
        style: &Array,
        f0: &Array,
        params: &InferParams,
        chunk_index: usize,
        total_chunks: usize,
        mut progress: Option<&mut F>,
    ) -> Result<(usize, ChunkOutputs)> {
        let chunk_start = Instant::now();
        let prompt_len = prompt.dim(2);
        let total_len = cat_condition.dim(1);
        let target_len = total_len - prompt_len;

        let prompt = prompt.as_dtype(Dtype::Float16)?;
        let cat_condition = cat_condition.as_dtype(Dtype::Float16)?;
        let cat_style_cond = cat_style_cond.as_dtype(Dtype::Float16)?;
        let style = style.as_dtype(Dtype::Float16)?;

        let zero_mu = zeros_dtype(&[1, total_len, DIT_EMBED_DIM], Dtype::Float16)?;
        let zero_style = zeros_dtype(&[1, STYLE_DIM], Dtype::Float16)?;
        let zero_style_r = zeros_dtype(&[1, total_len, STYLE_DIM], Dtype::Float16)?;
        let stacked_mu = concatenate_axis(&[cat_condition.clone(), zero_mu], 0)?;
        let stacked_style = concatenate_axis(&[style.clone(), zero_style], 0)?;
        let stacked_style_r = concatenate_axis(&[cat_style_cond.clone(), zero_style_r], 0)?;

        let zero_prompt_mel = zeros_dtype(&[1, SVC_NUM_MELS as i32, prompt_len], Dtype::Float16)?;
        let zero_target_mel = zeros_dtype(&[1, SVC_NUM_MELS as i32, target_len], Dtype::Float16)?;
        let prompt_x = concatenate_axis(&[prompt.clone(), zero_target_mel], 2)?;
        let target_noise =
            random::normal::<f32>(&[1, SVC_NUM_MELS as i32, target_len], None, None, None)?
                .as_dtype(Dtype::Float16)?;
        let mut x = concatenate_axis(&[zero_prompt_mel.clone(), target_noise], 2)?;
        let mut mel_steps = params.collect_video_mel.then(|| {
            Vec::with_capacity((params.diffusion_steps + 1) * SVC_NUM_MELS * target_len as usize)
        });
        if let Some(values) = mel_steps.as_mut() {
            let target = x.index((.., .., prompt_len..)).as_dtype(Dtype::Float32)?;
            target.eval()?;
            values.extend_from_slice(target.as_slice::<f32>());
        }

        for step in 0..params.diffusion_steps {
            let t_value = step as f32 / params.diffusion_steps as f32;
            let t = Array::full::<f32>(&[2], Array::from_f32(t_value))?.as_dtype(Dtype::Float16)?;
            let dphi = self.model.dit.forward_tensor(
                &x,
                &prompt_x,
                &t,
                &stacked_style,
                &stacked_mu,
                &stacked_style_r,
                total_len,
                params.cfg_rate,
            )?;
            let step_scale =
                Array::from_f32(1.0 / params.diffusion_steps as f32).as_dtype(Dtype::Float16)?;
            x = x.add(&dphi.multiply(&step_scale)?)?;
            x = concatenate_axis(
                &[zero_prompt_mel.clone(), x.index((.., .., prompt_len..))],
                2,
            )?;
            x.eval()?;
            if let Some(values) = mel_steps.as_mut() {
                let target = x.index((.., .., prompt_len..)).as_dtype(Dtype::Float32)?;
                target.eval()?;
                values.extend_from_slice(target.as_slice::<f32>());
            }
            if let Some(cb) = progress.as_mut()
                && !cb(Progress::Diffusion {
                    done: chunk_index * params.diffusion_steps + step + 1,
                    total: total_chunks * params.diffusion_steps,
                })
            {
                return Err(Cancelled.into());
            }
        }

        let vc_target = x.index((.., .., prompt_len..)).as_dtype(Dtype::Float32)?;
        let spec_a = vc_target.transpose_axes(&[0, 2, 1])?;
        if let Some(cb) = progress.as_mut()
            && !cb(Progress::ChunkStage {
                name: "pupu vocoder",
                chunk: chunk_index + 1,
                total: total_chunks,
            })
        {
            return Err(Cancelled.into());
        }
        let intermediate = self
            .pupu_vocoder
            .infer_mel(&spec_a, target_len as usize * HOP_LENGTH)?;
        let intermediate = intermediate.reshape(&[1, target_len * HOP_LENGTH as i32])?;
        intermediate.eval()?;
        let first_vocoder = params
            .keep_first_vocoder_output
            .then(|| intermediate.as_slice::<f32>().to_vec());
        if let Some(cb) = progress.as_mut()
            && !cb(Progress::ChunkStage {
                name: "pc-nsf-hifigan",
                chunk: chunk_index + 1,
                total: total_chunks,
            })
        {
            return Err(Cancelled.into());
        }
        let output = self.pc_nsf_hifigan.infer(&intermediate, f0)?;
        let output = output.as_slice::<f32>().to_vec();
        info!(
            "diffusion chunk {}/{}          {}",
            chunk_index + 1,
            total_chunks,
            format_duration(chunk_start.elapsed())
        );
        Ok((
            target_len as usize,
            ChunkOutputs {
                output,
                first_vocoder,
                mel_steps,
            },
        ))
    }
}

struct VocoderWaveforms {
    output: Vec<f32>,
    first_vocoder: Option<Vec<f32>>,
    mel_video: Option<MelVideo>,
}

struct ChunkOutputs {
    output: Vec<f32>,
    first_vocoder: Option<Vec<f32>>,
    mel_steps: Option<Vec<f32>>,
}

#[allow(clippy::too_many_arguments)]
fn accumulate_video_mel(
    output: &mut [f32],
    weights: &mut [f32],
    chunk: &[f32],
    steps: usize,
    chunk_frames: usize,
    chunk_start: usize,
    source_frames: usize,
    is_first_chunk: bool,
    is_last_chunk: bool,
) -> Result<()> {
    let video_frames = weights.len();
    ensure!(video_frames > 0, "video mel must contain frames");
    ensure!(
        chunk.len() == steps * SVC_NUM_MELS * chunk_frames,
        "video mel chunk length mismatch"
    );
    ensure!(
        output.len() == steps * SVC_NUM_MELS * video_frames,
        "video mel output length mismatch"
    );

    for local_frame in 0..chunk_frames {
        let global_frame = chunk_start + local_frame;
        ensure!(
            global_frame < source_frames,
            "video mel frame exceeds source"
        );
        let video_frame = global_frame * video_frames / source_frames;
        let fade_in = if is_first_chunk || local_frame >= OVERLAP_FRAME_LEN {
            1.0
        } else {
            (local_frame + 1) as f32 / (OVERLAP_FRAME_LEN + 1) as f32
        };
        let trailing = chunk_frames - local_frame;
        let fade_out = if is_last_chunk || trailing > OVERLAP_FRAME_LEN {
            1.0
        } else {
            trailing as f32 / (OVERLAP_FRAME_LEN + 1) as f32
        };
        let weight = fade_in.min(fade_out);
        weights[video_frame] += weight;

        for step in 0..steps {
            for mel in 0..SVC_NUM_MELS {
                let input_index = (step * SVC_NUM_MELS + mel) * chunk_frames + local_frame;
                let output_index = (step * SVC_NUM_MELS + mel) * video_frames + video_frame;
                output[output_index] += chunk[input_index] * weight;
            }
        }
    }
    Ok(())
}

fn validate_params(params: &InferParams) -> Result<()> {
    ensure!(
        params.diffusion_steps > 0,
        "diffusion_steps must be positive"
    );
    ensure!(
        params.pitch_fine_tune_cents.is_finite()
            && (-100.0..=100.0).contains(&params.pitch_fine_tune_cents),
        "pitch_fine_tune_cents must be within -100 and +100 cents"
    );
    ensure!(
        params.input_gain_db.is_finite() && (-12.0..=3.0).contains(&params.input_gain_db),
        "input_gain_db must be within -12 dB and +3 dB"
    );
    ensure!(
        (params.input_gain_db * 2.0).fract() == 0.0,
        "input_gain_db must use 0.5 dB steps"
    );
    Ok(())
}

fn apply_gain_db(samples: &mut [f32], gain_db: f32) {
    let scale = 10.0_f32.powf(gain_db / 20.0);
    for sample in samples {
        *sample *= scale;
    }
}

fn stitch_chunk(
    generated: &mut Vec<f32>,
    previous_overlap: &mut Vec<f32>,
    chunk: &[f32],
    is_first_chunk: bool,
    is_last_chunk: bool,
    overlap: usize,
) -> Result<()> {
    if is_first_chunk {
        if is_last_chunk {
            generated.extend_from_slice(chunk);
            return Ok(());
        }
        ensure!(
            chunk.len() > overlap,
            "generated chunk is shorter than overlap"
        );
        let keep = chunk.len() - overlap;
        generated.extend_from_slice(&chunk[..keep]);
        previous_overlap.extend_from_slice(&chunk[keep..]);
        return Ok(());
    }

    if is_last_chunk {
        generated.extend(crossfade(previous_overlap, chunk, overlap)?);
        return Ok(());
    }

    ensure!(
        chunk.len() > overlap,
        "generated chunk is shorter than overlap"
    );
    let keep = chunk.len() - overlap;
    generated.extend(crossfade(previous_overlap, &chunk[..keep], overlap)?);
    previous_overlap.clear();
    previous_overlap.extend_from_slice(&chunk[keep..]);
    Ok(())
}

fn time_stage<T>(name: &str, f: impl FnOnce() -> Result<T>) -> Result<T> {
    let start = Instant::now();
    let value = f()?;
    print_timing(name, start.elapsed());
    Ok(value)
}

fn print_timing(name: &str, duration: Duration) {
    info!("{name:<32} {}", format_duration(duration));
}

fn warn_long_reference(samples: &[f32], sample_rate: u32) {
    let warning_samples = sample_rate as usize * REFERENCE_WARNING_SECONDS;
    if samples.len() > warning_samples {
        let seconds = samples.len() as f64 / sample_rate as f64;
        warn!("reference audio is {seconds:.2}s, longer than {REFERENCE_WARNING_SECONDS}s");
    }
}

fn format_duration(duration: Duration) -> String {
    format!("{:.3}s", duration.as_secs_f64())
}

fn count_diffusion_chunks(source_frames: usize, max_source_window: usize, overlap: usize) -> usize {
    let mut processed_frames = 0usize;
    let mut chunks = 0usize;
    while processed_frames < source_frames {
        let end = (processed_frames + max_source_window).min(source_frames);
        let target_len = end - processed_frames;
        chunks += 1;
        if end >= source_frames {
            break;
        }
        processed_frames += target_len - overlap;
    }
    chunks
}

fn crossfade(previous: &[f32], current: &[f32], overlap: usize) -> Result<Vec<f32>> {
    ensure!(
        previous.len() == overlap,
        "previous overlap length mismatch"
    );
    if current.len() < overlap {
        let mut output = Vec::with_capacity(current.len());
        for idx in 0..current.len() {
            let fade_out = (std::f32::consts::FRAC_PI_2 * idx as f32 / overlap as f32)
                .cos()
                .powi(2);
            let fade_in = (std::f32::consts::FRAC_PI_2 * (1.0 - idx as f32 / overlap as f32))
                .cos()
                .powi(2);
            output.push(current[idx] * fade_in + previous[idx] * fade_out);
        }
        return Ok(output);
    }

    let mut output = current.to_vec();
    for idx in 0..overlap {
        let fade_out = (std::f32::consts::FRAC_PI_2 * idx as f32 / overlap as f32)
            .cos()
            .powi(2);
        let fade_in = (std::f32::consts::FRAC_PI_2 * (1.0 - idx as f32 / overlap as f32))
            .cos()
            .powi(2);
        output[idx] = current[idx] * fade_in + previous[idx] * fade_out;
    }
    Ok(output)
}
