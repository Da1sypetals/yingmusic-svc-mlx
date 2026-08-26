use anyhow::Result;
use clap::Parser;
use indicatif::{ProgressBar, ProgressDrawTarget, ProgressStyle};
use std::fs;
use std::path::{Path, PathBuf};
use yingmusic::{F0Estimator, InferParams, Progress, YingMusicSvc, YingMusicSvcPaths};

#[derive(Parser, Debug)]
struct Args {
    #[arg(long, default_value = "checkpoints/mlx")]
    checkpoints: PathBuf,
    #[arg(long, default_value = "audio/骨簪干音.wav")]
    source: PathBuf,
    #[arg(long, default_value = "audio/timbre")]
    timbre_dir: PathBuf,
    #[arg(long, default_value = "audio/output")]
    output_dir: PathBuf,
    #[arg(long, default_value_t = 16)]
    diffusion_steps: usize,
    #[arg(long, default_value_t = 14.0)]
    pitch_shift: f32,
    #[arg(long, default_value_t = 0.0)]
    pitch_fine_tune_cents: f32,
    #[arg(long, default_value_t = 0.9)]
    cfg_rate: f32,
    #[arg(long, default_value_t = -2.0)]
    input_gain_db: f32,
    #[arg(long, default_value_t = false, action = clap::ArgAction::Set)]
    keep_first_vocoder_output: bool,
}

fn main() -> Result<()> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();
    let args = Args::parse();
    fs::create_dir_all(&args.output_dir)?;

    let paths = YingMusicSvcPaths {
        whisper: args.checkpoints.join("whisper.safetensors"),
        rmvpe: args.checkpoints.join("rmvpe.safetensors"),
        fcpe: args.checkpoints.join("fcpe.safetensors"),
        campplus: args.checkpoints.join("campplus.safetensors"),
        yingmusic: args.checkpoints.join("yingmusic_step_000640.safetensors"),
        pupu_vocoder: args
            .checkpoints
            .join("vocoders/pupu-vocoder-large.safetensors"),
        pc_nsf_hifigan: args.checkpoints.join("vocoders/pc-nsf-hifigan.safetensors"),
    };
    let params = InferParams {
        f0_estimator: F0Estimator::Rmvpe,
        diffusion_steps: args.diffusion_steps,
        pitch_shift: args.pitch_shift,
        pitch_fine_tune_cents: args.pitch_fine_tune_cents,
        cfg_rate: args.cfg_rate,
        input_gain_db: args.input_gain_db,
        keep_first_vocoder_output: args.keep_first_vocoder_output,
        collect_video_mel: false,
    };

    let mut svc = YingMusicSvc::new(&paths)?;
    for timbre_name in ["guan", "opencpop", "xiaoke"] {
        let reference = args.timbre_dir.join(format!("{timbre_name}.wav"));
        let output = output_path(&args.output_dir, &args.source, timbre_name);
        let first_vocoder_output = args
            .keep_first_vocoder_output
            .then(|| first_vocoder_output_path(&output));
        let bar = make_progress_bar();
        let mut last_stage = String::new();
        svc.infer(
            &args.source,
            reference,
            &params,
            &output,
            first_vocoder_output.as_deref(),
            Some(&mut |event| match event {
                Progress::Stage(name) => {
                    last_stage = name.to_string();
                    bar.set_message(last_stage.clone());
                }
                Progress::Diffusion { done, total } => {
                    bar.set_length(total as u64);
                    bar.set_position(done as u64);
                }
                Progress::ChunkStage { name, chunk, total } => {
                    last_stage = format!("{name} {chunk}/{total}");
                    bar.set_message(last_stage.clone());
                }
            }),
        )?;
        bar.finish_and_clear();
        println!("wrote {}", output.display());
        if let Some(output) = first_vocoder_output {
            println!("wrote {}", output.display());
        }
    }
    Ok(())
}

fn make_progress_bar() -> ProgressBar {
    let bar = ProgressBar::new(0);
    bar.set_draw_target(ProgressDrawTarget::stderr_with_hz(10));
    bar.set_style(
        ProgressStyle::with_template(
            "{spinner:.green} [{elapsed_precise}] [{bar:40.cyan/blue}] {pos}/{len} {msg}",
        )
        .expect("valid progress template")
        .progress_chars("=>-"),
    );
    bar
}

fn output_path(output_dir: &Path, source: &Path, timbre_name: &str) -> PathBuf {
    let source_name = source
        .file_stem()
        .expect("source audio path must have a file stem")
        .to_string_lossy();
    output_dir.join(format!("{source_name}_to_{timbre_name}.wav"))
}

fn first_vocoder_output_path(output: &Path) -> PathBuf {
    let stem = output
        .file_stem()
        .expect("output path must have a file stem")
        .to_string_lossy();
    output.with_file_name(format!("{stem}_first_vocoder.wav"))
}
