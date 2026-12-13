//! HTTP only over literal IPv4 loopback. Never inherit system proxies, accept
//! redirects or interpret server paths as local files.
use super::{Ensemble, Query};
use anyhow::{bail, ensure, Context, Result};
use serde_json::{json, Value};
use std::time::{Duration, Instant};
use ureq::Agent;

pub(super) struct Workbench {
    base: String,
    http: Agent,
}

impl Workbench {
    pub(super) fn connect(port: u16) -> Result<Self> {
        let http = Agent::config_builder()
            .proxy(None)
            .max_redirects(0)
            .http_status_as_error(false)
            .timeout_connect(Some(Duration::from_secs(3)))
            .timeout_global(Some(Duration::from_secs(60)))
            .build()
            .into();
        let api = Self {
            base: format!("http://127.0.0.1:{port}/api"),
            http,
        };
        let health: Value = serde_json::from_slice(
            &api.request("health", None)
                .with_context(|| format!("Start ZAO Workbench on 127.0.0.1:{port} and retry"))?,
        )?;
        ensure!(
            health["status"] == "ok" && health["pid"].is_u64(),
            "Unrecognized ZAO Workbench health response"
        );
        Ok(api)
    }

    fn request(&self, path: &str, body: Option<Value>) -> Result<Vec<u8>> {
        let url = format!("{}/{path}", self.base);
        let mut response = if let Some(payload) = body {
            self.http
                .post(&url)
                .header("Content-Type", "application/json")
                .send(serde_json::to_vec(&payload)?)?
        } else {
            self.http.get(&url).call()?
        };
        let status = response.status();
        let bytes = response
            .body_mut()
            .with_config()
            .limit(4 * 1024 * 1024)
            .read_to_vec()?;
        if !status.is_success() {
            let detail = serde_json::from_slice::<Value>(&bytes).unwrap_or_default();
            let reason: String = detail["detail"]
                .as_str()
                .unwrap_or("Check ZAO Workbench")
                .chars()
                .take(220)
                .collect();
            bail!("ZAO Workbench HTTP {status} · {reason}");
        }
        Ok(bytes)
    }

    pub(super) fn conformers(&self, q: &Query) -> Result<Ensemble> {
        let input = json!({"smiles":q.smiles,"count":q.count});
        Ok(serde_json::from_slice(
            &self.request("studio/conformers", Some(input))?,
        )?)
    }

    pub(super) fn encode(&self, q: &Query) -> Result<Vec<f32>> {
        let payload = json!({"smiles":[q.smiles],"names":["Dance"],"num_conformers":q.count,
            "n_jobs":1,"batch_size":1,"save_prefix":"particle_dance"});
        let ticket: Value = serde_json::from_slice(&self.request("encode", Some(payload))?)?;
        let id = component(&ticket["job_id"], "")?;
        let start = Instant::now();
        loop {
            ensure!(
                start.elapsed() < Duration::from_secs(600),
                "Timed out. Check job {id} in ZAO Workbench"
            );
            let job: Value = serde_json::from_slice(&self.request(&format!("jobs/{id}"), None)?)?;
            match job["status"].as_str() {
                Some("queued" | "running") => std::thread::sleep(Duration::from_millis(450)),
                Some("done") => {
                    let result = &job["result"];
                    ensure!(result["ok"] == true && result["valid_count"] == 1 &&
                        result["total_count"] == 1 && result["dim"] == 2048, "ZAO returned no valid 2048-dimensional embedding. Check model access and molecule eligibility (e.g. molecular weight between 100 and 1000). For 3D only, omit --encode.");
                    let name = component(&result["output_csv_name"], ".csv")?;
                    let csv = self.request(&format!("download/outputs/{name}"), None)?;
                    return parse_embedding(std::str::from_utf8(&csv)?, &q.smiles);
                }
                _ => bail!("ZAO encoding failed or was cancelled. Check job {id} in Workbench"),
            }
        }
    }
}

fn component<'a>(value: &'a Value, suffix: &str) -> Result<&'a str> {
    let s = value.as_str().context("Missing ZAO job ID or filename")?;
    let stem = s.strip_suffix(suffix).context("Unexpected ZAO filename")?;
    ensure!(
        (1..=200).contains(&stem.len())
            && stem
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_')),
        "Invalid ZAO job ID or filename"
    );
    Ok(s)
}

// ZAO writes a single ASCII name and plain SMILES without commas or quotes.
// Bind both to our request, then accept only the complete ordered feature set.
pub(super) fn parse_embedding(csv: &str, smiles: &str) -> Result<Vec<f32>> {
    let mut lines = csv.lines();
    let mut header = lines.next().context("Missing ZAO header")?.split(',');
    let mut data = lines.next().context("Missing ZAO row")?.split(',');
    ensure!(
        header.next() == Some("name")
            && header.next() == Some("smiles")
            && data.next() == Some("Dance")
            && data.next() == Some(smiles)
            && lines.next().is_none(),
        "Unexpected ZAO embedding row"
    );
    let mut embedding = Vec::with_capacity(2048);
    for i in 0..2048 {
        ensure!(
            header.next() == Some(format!("zao{i}").as_str()),
            "Unexpected ZAO column {i}"
        );
        let v: f32 = data.next().context("Missing ZAO feature")?.parse()?;
        ensure!(v.is_finite(), "Non-finite ZAO feature");
        embedding.push(v);
    }
    ensure!(
        header.next().is_none() && data.next().is_none(),
        "Extra ZAO features"
    );
    Ok(embedding)
}
