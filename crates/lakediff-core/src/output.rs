//! Output files: never written over an input, never visible half-written.

use std::fs::{File, OpenOptions};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::{LakeDiffError, Result};

static STAGING_SEQ: AtomicU64 = AtomicU64::new(0);

/// A file written to a hidden sibling and renamed onto its destination by
/// [`StagedFile::commit`]. Dropped uncommitted (error, panic), the partial file is removed, so
/// readers only ever see the previous file or the complete new one.
#[derive(Debug)]
pub struct StagedFile {
    staging: PathBuf,
    dest: PathBuf,
    committed: bool,
}

impl StagedFile {
    /// Create the staging file next to `dest` (same directory, so the rename is atomic).
    pub fn create(dest: &Path) -> Result<(Self, File)> {
        let parent = match dest.parent() {
            Some(p) if !p.as_os_str().is_empty() => p,
            _ => Path::new("."),
        };
        let name = dest
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("output");
        let seq = STAGING_SEQ.fetch_add(1, Ordering::Relaxed);
        let staging = parent.join(format!(".{name}.{}.{seq}.partial", std::process::id()));
        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&staging)?;
        Ok((
            Self {
                staging,
                dest: dest.to_path_buf(),
                committed: false,
            },
            file,
        ))
    }

    /// Atomically replace the destination with the fully written staging file.
    pub fn commit(mut self) -> Result<()> {
        std::fs::rename(&self.staging, &self.dest)?;
        self.committed = true;
        Ok(())
    }
}

impl Drop for StagedFile {
    fn drop(&mut self) {
        if !self.committed {
            let _ = std::fs::remove_file(&self.staging);
        }
    }
}

/// Refuse a dataset output (Parquet / NDJSON export, snapshot, profile) that is one of `inputs`
/// or lies inside an input directory, before anything is created, truncated, or deleted.
pub fn ensure_output_outside_inputs(output: &Path, inputs: &[PathBuf]) -> Result<()> {
    check_output(output, inputs, |_| true)
}

/// Refuse a report-style output that is one of `inputs` or a Parquet file inside an input
/// directory (the files a directory source reads); other files beside the data stay allowed.
pub fn ensure_not_an_input_file(output: &Path, inputs: &[PathBuf]) -> Result<()> {
    check_output(output, inputs, |out| {
        out.extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("parquet"))
    })
}

fn check_output(
    output: &Path,
    inputs: &[PathBuf],
    refuse_inside_dir: impl Fn(&Path) -> bool,
) -> Result<()> {
    let out = resolve_path(output)?;
    for input in inputs {
        let Ok(input) = std::fs::canonicalize(input) else {
            continue;
        };
        if out == input || (input.is_dir() && out.starts_with(&input) && refuse_inside_dir(&out)) {
            return Err(LakeDiffError::InvalidContract(format!(
                "output `{}` would overwrite or land inside input `{}`; write it elsewhere",
                output.display(),
                input.display()
            )));
        }
    }
    Ok(())
}

/// Absolute, symlink-resolved form of a path that may not exist yet: canonicalize the deepest
/// existing ancestor, then apply the remaining components lexically. They do not exist, so they
/// cannot be symlinks, and `missing/..` resolves exactly as `create_dir_all` + open would.
fn resolve_path(path: &Path) -> Result<PathBuf> {
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()?.join(path)
    };
    let mut existing = abs.as_path();
    let mut rest: Vec<Component<'_>> = Vec::new();
    let mut out = loop {
        if let Ok(canon) = std::fs::canonicalize(existing) {
            break canon;
        }
        match (existing.parent(), existing.components().next_back()) {
            (
                Some(parent),
                Some(c @ (Component::Normal(_) | Component::CurDir | Component::ParentDir)),
            ) => {
                rest.push(c);
                existing = parent;
            }
            _ => return Ok(abs),
        }
    };
    for c in rest.iter().rev() {
        match c {
            Component::ParentDir => {
                out.pop();
            }
            Component::Normal(name) => out.push(name),
            _ => {}
        }
    }
    Ok(out)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn staged_file_is_invisible_until_commit_and_removed_when_dropped() {
        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("out.parquet");
        std::fs::write(&dest, b"old").unwrap();
        let (staged, file) = StagedFile::create(&dest).unwrap();
        std::io::Write::write_all(&mut &file, b"new").unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), b"old");
        drop(file);
        staged.commit().unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), b"new");

        let (staged, _file) = StagedFile::create(&dest).unwrap();
        drop(staged);
        let names: Vec<_> = std::fs::read_dir(dir.path())
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        assert_eq!(names, vec![std::ffi::OsString::from("out.parquet")]);
    }

    #[test]
    fn outputs_over_or_inside_inputs_are_refused() {
        let dir = tempfile::tempdir().unwrap();
        let data = dir.path().join("right");
        std::fs::create_dir_all(data.join("p=1")).unwrap();
        let file = data.join("p=1").join("a.parquet");
        std::fs::write(&file, b"x").unwrap();
        let single = dir.path().join("left.parquet");
        std::fs::write(&single, b"x").unwrap();
        let inputs = vec![data.clone(), single.clone()];
        for bad in [
            file.clone(),
            data.join("new.parquet"),
            data.join("missing").join("x.parquet"),
            single.clone(),
            dir.path().join(".").join("left.parquet"),
            dir.path().join("nosuch").join("..").join("left.parquet"),
            data.join("x").join("..").join("p=1").join("a.parquet"),
            dir.path()
                .join("nosuch")
                .join("..")
                .join("right")
                .join("new.parquet"),
        ] {
            assert!(
                ensure_output_outside_inputs(&bad, &inputs).is_err(),
                "{}",
                bad.display()
            );
        }
        for ok in [
            dir.path().join("diff.parquet"),
            dir.path().join("out").join("dk.parquet"),
        ] {
            ensure_output_outside_inputs(&ok, &inputs).unwrap();
        }
        // Reports: only input files (and Parquet files a directory source would read) are refused.
        ensure_not_an_input_file(&data.join("report.json"), &inputs).unwrap();
        for bad in [single.clone(), file.clone(), data.join("new.parquet")] {
            assert!(
                ensure_not_an_input_file(&bad, &inputs).is_err(),
                "{}",
                bad.display()
            );
        }
    }
}
