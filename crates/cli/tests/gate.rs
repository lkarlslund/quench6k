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
