use std::{fs, path::Path, process::Command};

#[test]
fn gate_requires_complete_coverage_unless_explicitly_partial() {
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../oracle/fixtures");
    let dir = std::env::temp_dir().join(format!("quench6k-gate-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let run = |partial: bool| {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_quench6k"));
        cmd.arg("gate")
            .arg("--fixtures")
            .arg(&fixtures)
            .arg("--candidates")
            .arg(&dir);
        if partial {
            cmd.arg("--allow-partial");
        }
        cmd.output().unwrap()
    };
    assert!(!run(true).status.success());
    for (i, fixture) in quench6k_engine::oracle::fixtures(&fixtures)
        .unwrap()
        .iter()
        .enumerate()
    {
        let stem = dir.join(fixture.file_name().unwrap());
        for ext in ["json", "bin"] {
            fs::copy(
                fixture.join(format!("llama-w4a4.{ext}")),
                stem.with_extension(ext),
            )
            .unwrap();
            if i == 0 && ext == "json" {
                assert!(!run(true).status.success());
            }
        }
        if i == 0 {
            assert!(!run(false).status.success());
            let partial = run(true);
            assert!(partial.status.success());
            assert!(String::from_utf8_lossy(&partial.stdout).contains("partial check"));
        }
    }
    assert!(run(false).status.success());
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn gate_rejects_bad_scores_without_panicking() {
    use quench6k_engine::oracle::Distributions;
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../oracle/fixtures");
    let dir = std::env::temp_dir().join(format!("quench6k-bad-score-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let stem = dir.join("code");
    let reference = fixtures.join("code/llama-w4a4");
    let run = || {
        Command::new(env!("CARGO_BIN_EXE_quench6k"))
            .arg("gate")
            .arg("--fixtures")
            .arg(&fixtures)
            .arg("--candidates")
            .arg(&dir)
            .arg("--allow-partial")
            .output()
            .unwrap()
    };

    let reject = |edit: fn(&mut Distributions), reason: &str| {
        let mut d = Distributions::load(&reference).unwrap();
        edit(&mut d);
        d.save(&stem).unwrap();
        let out = run();
        let err = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(1), "{reason}: {err}");
        assert!(err.contains(reason), "{err}");
    };
    reject(|d| d.meta.positions = usize::MAX, "overflow");
    reject(|d| d.meta.top_k = 0, "empty distribution");
    reject(|d| d.meta.prompt_len -= 1, "prompt length");
    reject(|d| d.lse[0] = f32::NAN, "non-finite");
    reject(|d| d.target[0] = f32::INFINITY, "non-finite");
    reject(|d| d.top_logits[0] = f32::NEG_INFINITY, "non-finite");
    reject(|d| d.top_ids[0] = -1, "invalid token IDs");
    reject(|d| d.top_ids[0] = d.top_ids[1], "invalid token IDs");
    reject(
        |d| d.top_logits[1] = d.top_logits[0] + 1.0,
        "inconsistent top logits",
    );
    reject(|d| d.target[d.meta.prompt_len - 1] -= 1.0, "target logit");

    // Well-formed rankings alone cannot pass the numerical gate.
    let mut d = Distributions::load(&reference).unwrap();
    for x in &mut d.lse {
        *x += 10.0;
    }
    d.save(&stem).unwrap();
    let out = run();
    assert_eq!(out.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&out.stdout).contains("FAIL"));
    fs::remove_dir_all(dir).unwrap();
}
