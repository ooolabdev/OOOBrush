use std::fmt;
use std::sync::{Arc, Mutex};

/// Host-side state shared by a single training stream and its CLI error reporter.
#[derive(Clone, Default)]
pub struct TrainingDiagnostics(Arc<Mutex<Snapshot>>);

#[derive(Clone, Copy)]
struct Snapshot {
    stage: &'static str,
    iteration: Option<u32>,
    confirmed: Option<u32>,
    target: Option<u32>,
}

impl Default for Snapshot {
    fn default() -> Self {
        Self {
            stage: "loading",
            iteration: None,
            confirmed: None,
            target: None,
        }
    }
}

impl TrainingDiagnostics {
    pub fn stage(&self, stage: &'static str, iteration: Option<u32>) {
        let mut state = self.0.lock().unwrap_or_else(|p| p.into_inner());
        state.stage = stage;
        state.iteration = iteration;
        state.target = None;
    }

    pub fn counts(&self, confirmed: u32, target: Option<u32>) {
        let mut state = self.0.lock().unwrap_or_else(|p| p.into_inner());
        state.confirmed = Some(confirmed);
        state.target = target;
        let snapshot = *state;
        drop(state);
        log::info!("Training splats: {snapshot}");
    }
}

impl fmt::Display for Snapshot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "stage={}", self.stage)?;
        if let Some(iter) = self.iteration {
            write!(f, " iteration={iter}")?;
        }
        match self.confirmed {
            Some(n) => write!(f, " confirmed_splats={n}")?,
            None => write!(f, " confirmed_splats=unknown")?,
        }
        if let Some(target) = self.target {
            write!(f, " target_splats={target}")?;
        }
        Ok(())
    }
}

impl fmt::Display for TrainingDiagnostics {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let state = *self.0.lock().unwrap_or_else(|p| p.into_inner());
        state.fmt(f)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn completed_lod_replaces_target_with_actual_count() {
        let state = TrainingDiagnostics::default();
        state.stage("lod-decimation", Some(31));
        state.counts(102, Some(51));
        assert!(
            state
                .to_string()
                .contains("confirmed_splats=102 target_splats=51")
        );
        state.counts(50, None);
        assert_eq!(
            state.to_string(),
            "stage=lod-decimation iteration=31 confirmed_splats=50"
        );
    }
}
