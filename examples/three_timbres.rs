use anyhow::Result;
use clap::Parser;
use std::fs;
use std::path::{Path, PathBuf};
use yingmusic::YingMusicSvc;

#[derive(Parser, Debug)]
struct Args {
    #[arg(long, default_value = "yingmusic-svc.toml")]
    config: PathBuf,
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
}

fn main() -> Result<()> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();
    let args = Args::parse();
    fs::create_dir_all(&args.output_dir)?;

    let mut svc = YingMusicSvc::new(&args.config)?;
    for timbre_name in ["guan", "opencpop", "xiaoke"] {
        let reference = args.timbre_dir.join(format!("{timbre_name}.wav"));
        let output = output_path(&args.output_dir, &args.source, timbre_name);
        svc.infer(
            &args.source,
            reference,
            args.diffusion_steps,
            args.pitch_shift,
            &output,
        )?;
        println!("wrote {}", output.display());
    }
    Ok(())
}

fn output_path(output_dir: &Path, source: &Path, timbre_name: &str) -> PathBuf {
    let source_name = source
        .file_stem()
        .expect("source audio path must have a file stem")
        .to_string_lossy();
    output_dir.join(format!("{source_name}_to_{timbre_name}.wav"))
}
