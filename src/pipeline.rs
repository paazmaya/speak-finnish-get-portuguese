use anyhow::{Context, Result};

pub trait SpeechServices {
    fn capture(&mut self) -> Result<Vec<f32>>;
    fn transcribe(&mut self, samples: &[f32]) -> Result<String>;
    fn translate(&mut self, text: &str) -> Result<String>;
    fn synthesize(&mut self, text: &str) -> Result<Vec<f32>>;
    fn play(&mut self, samples: &[f32]) -> Result<()>;
}

pub fn run_once<S: SpeechServices>(services: &mut S) -> Result<String> {
    let samples = services.capture().context("failed to capture audio")?;
    if samples.is_empty() {
        anyhow::bail!("no audio samples captured");
    }
    let finnish = services
        .transcribe(&samples)
        .context("failed to transcribe audio")?;
    if finnish.trim().is_empty() {
        anyhow::bail!("speech recognizer returned empty text");
    }
    let portuguese = services
        .translate(&finnish)
        .context("failed to translate speech")?;
    if portuguese.trim().is_empty() {
        anyhow::bail!("translator returned empty text");
    }
    let output = services
        .synthesize(&portuguese)
        .context("failed to synthesize speech")?;
    services.play(&output).context("failed to play speech")?;
    Ok(portuguese)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default)]
    struct Fake {
        capture: Vec<f32>,
        transcription: String,
        translation: String,
        synthesis: Vec<f32>,
        fail: Option<&'static str>,
        played: Option<Vec<f32>>,
    }

    impl SpeechServices for Fake {
        fn capture(&mut self) -> Result<Vec<f32>> {
            if self.fail == Some("capture") {
                anyhow::bail!("capture");
            }
            Ok(self.capture.clone())
        }
        fn transcribe(&mut self, _: &[f32]) -> Result<String> {
            if self.fail == Some("transcribe") {
                anyhow::bail!("transcribe");
            }
            Ok(self.transcription.clone())
        }
        fn translate(&mut self, _: &str) -> Result<String> {
            if self.fail == Some("translate") {
                anyhow::bail!("translate");
            }
            Ok(self.translation.clone())
        }
        fn synthesize(&mut self, _: &str) -> Result<Vec<f32>> {
            if self.fail == Some("synthesize") {
                anyhow::bail!("synthesize");
            }
            Ok(self.synthesis.clone())
        }
        fn play(&mut self, samples: &[f32]) -> Result<()> {
            if self.fail == Some("play") {
                anyhow::bail!("play");
            }
            self.played = Some(samples.to_vec());
            Ok(())
        }
    }

    fn valid() -> Fake {
        Fake {
            capture: vec![0.25],
            transcription: "hei".into(),
            translation: "olá".into(),
            synthesis: vec![0.5],
            ..Default::default()
        }
    }

    #[test]
    fn runs_the_complete_pipeline() {
        let mut fake = valid();
        assert_eq!(run_once(&mut fake).unwrap(), "olá");
        assert_eq!(fake.played, Some(vec![0.5]));
    }

    #[test]
    fn rejects_empty_stage_results() {
        let mut fake = valid();
        fake.capture.clear();
        assert!(run_once(&mut fake)
            .unwrap_err()
            .to_string()
            .contains("no audio"));
        fake = valid();
        fake.transcription.clear();
        assert!(run_once(&mut fake)
            .unwrap_err()
            .to_string()
            .contains("empty text"));
        fake = valid();
        fake.translation.clear();
        assert!(run_once(&mut fake)
            .unwrap_err()
            .to_string()
            .contains("empty text"));
    }

    #[test]
    fn propagates_each_adapter_failure() {
        for stage in ["capture", "transcribe", "translate", "synthesize", "play"] {
            let mut fake = valid();
            fake.fail = Some(stage);
            assert!(run_once(&mut fake).is_err(), "{stage}");
        }
    }
}
