use std::collections::BTreeMap;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::error::{LakeDiffError, Result};

/// Diff-time anti-hallucination expectations loaded from TOML (`--expect`).
#[derive(Debug, Clone, Default, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct DiffExpectation {
    #[serde(default)]
    pub append_only: bool,
    pub min_row_count_ratio: Option<f64>,
    pub max_row_count_ratio: Option<f64>,
    pub max_removed_pct: Option<f64>,
    pub max_added_pct: Option<f64>,
    pub max_modified_pct: Option<f64>,
    #[serde(default)]
    pub forbid_changes_on: Vec<String>,
    #[serde(default)]
    pub max_val_to_null_pct: BTreeMap<String, f64>,
    #[serde(default)]
    pub max_null_to_val_pct: BTreeMap<String, f64>,
    #[serde(default)]
    pub max_sum_delta_pct: BTreeMap<String, f64>,
    #[serde(default)]
    pub max_abs_sum_delta: BTreeMap<String, f64>,
    pub key_multiplicity_max: Option<u64>,
}

impl DiffExpectation {
    /// Parses and validates a [`DiffExpectation`] from a TOML string.
    pub fn from_toml_str(input: &str) -> Result<Self> {
        let exp: Self = toml::from_str(input).map_err(|err| {
            LakeDiffError::InvalidContract(format!("failed to parse TOML expectations: {err}"))
        })?;
        exp.validate()?;
        Ok(exp)
    }

    /// Reads, parses, and validates a [`DiffExpectation`] from a TOML file on disk.
    pub fn from_file(path: &Path) -> Result<Self> {
        let content = std::fs::read_to_string(path)?;
        Self::from_toml_str(&content)
    }

    /// Validates all numeric bounds and column lists.
    pub fn validate(&self) -> Result<()> {
        if let Some(min_r) = self.min_row_count_ratio {
            validate_non_negative_finite("min_row_count_ratio", min_r)?;
        }
        if let Some(max_r) = self.max_row_count_ratio {
            validate_non_negative_finite("max_row_count_ratio", max_r)?;
        }
        if let (Some(min_r), Some(max_r)) = (self.min_row_count_ratio, self.max_row_count_ratio)
            && min_r > max_r
        {
            return Err(LakeDiffError::InvalidContract(format!(
                "min_row_count_ratio ({min_r}) must be <= max_row_count_ratio ({max_r})"
            )));
        }

        if let Some(v) = self.max_removed_pct {
            validate_non_negative_finite("max_removed_pct", v)?;
        }
        if let Some(v) = self.max_added_pct {
            validate_non_negative_finite("max_added_pct", v)?;
        }
        if let Some(v) = self.max_modified_pct {
            validate_non_negative_finite("max_modified_pct", v)?;
        }

        for (idx, col) in self.forbid_changes_on.iter().enumerate() {
            if col.trim().is_empty() {
                return Err(LakeDiffError::InvalidContract(format!(
                    "forbid_changes_on[{idx}] must not be empty"
                )));
            }
        }

        validate_col_pct_map("max_val_to_null_pct", &self.max_val_to_null_pct)?;
        validate_col_pct_map("max_null_to_val_pct", &self.max_null_to_val_pct)?;
        validate_col_pct_map("max_sum_delta_pct", &self.max_sum_delta_pct)?;
        validate_col_pct_map("max_abs_sum_delta", &self.max_abs_sum_delta)?;

        Ok(())
    }
}

fn validate_non_negative_finite(field: &str, value: f64) -> Result<()> {
    if !value.is_finite() || value < 0.0 {
        return Err(LakeDiffError::InvalidContract(format!(
            "{field} ({value}) must be finite and >= 0.0"
        )));
    }
    Ok(())
}

fn validate_col_pct_map(field: &str, map: &BTreeMap<String, f64>) -> Result<()> {
    for (col, &val) in map {
        if col.trim().is_empty() {
            return Err(LakeDiffError::InvalidContract(format!(
                "{field} contains an empty column name"
            )));
        }
        validate_non_negative_finite(&format!("{field}.{col}"), val)?;
    }
    Ok(())
}

#[cfg(test)]
#[cfg_attr(test, allow(clippy::unwrap_used))]
mod tests {
    use super::*;

    #[test]
    fn valid_expectations_parse_and_roundtrip() {
        let toml_str = r#"
min_row_count_ratio = 0.9
max_row_count_ratio = 1.1
max_removed_pct = 2.5
max_added_pct = 5.0
max_modified_pct = 1.0
forbid_changes_on = ["tenant_id", "currency"]
key_multiplicity_max = 1

[max_val_to_null_pct]
email = 0.5

[max_null_to_val_pct]
phone = 10.0

[max_sum_delta_pct]
amount = 3.0
"#;
        let exp = DiffExpectation::from_toml_str(toml_str).unwrap();
        assert_eq!(exp.min_row_count_ratio, Some(0.9));
        assert_eq!(exp.max_row_count_ratio, Some(1.1));
        assert_eq!(exp.forbid_changes_on, vec!["tenant_id", "currency"]);
        assert_eq!(exp.max_sum_delta_pct.get("amount"), Some(&3.0));
        assert_eq!(exp.key_multiplicity_max, Some(1));
    }

    #[test]
    fn rejects_unknown_fields() {
        let bad = r#"
unknown_expectation = 1.0
"#;
        assert!(matches!(
            DiffExpectation::from_toml_str(bad),
            Err(LakeDiffError::InvalidContract(_))
        ));
    }

    #[test]
    fn rejects_invalid_bounds() {
        let bad_ratio = r#"
min_row_count_ratio = 1.5
max_row_count_ratio = 1.0
"#;
        assert!(matches!(
            DiffExpectation::from_toml_str(bad_ratio),
            Err(LakeDiffError::InvalidContract(_))
        ));

        let neg = r#"
max_removed_pct = -0.1
"#;
        assert!(matches!(
            DiffExpectation::from_toml_str(neg),
            Err(LakeDiffError::InvalidContract(_))
        ));

        let nan_val = r#"
[max_sum_delta_pct]
amount = nan
"#;
        assert!(matches!(
            DiffExpectation::from_toml_str(nan_val),
            Err(LakeDiffError::InvalidContract(_))
        ));

        let inf_val = r#"
max_added_pct = inf
"#;
        assert!(matches!(
            DiffExpectation::from_toml_str(inf_val),
            Err(LakeDiffError::InvalidContract(_))
        ));
    }

    #[test]
    fn loads_from_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("expect.toml");
        std::fs::write(&path, "max_removed_pct = 1.0\nkey_multiplicity_max = 2\n").unwrap();
        let exp = DiffExpectation::from_file(&path).unwrap();
        assert_eq!(exp.max_removed_pct, Some(1.0));
        assert_eq!(exp.key_multiplicity_max, Some(2));
    }

    #[test]
    fn validates_append_only_and_max_abs_sum_delta() {
        let toml_str = r#"
append_only = true

[max_abs_sum_delta]
net_balance = 0.01
"#;
        let exp = DiffExpectation::from_toml_str(toml_str).unwrap();
        assert!(exp.append_only);
        assert_eq!(exp.max_abs_sum_delta.get("net_balance"), Some(&0.01));

        let neg = r#"
[max_abs_sum_delta]
net_balance = -1.0
"#;
        assert!(matches!(
            DiffExpectation::from_toml_str(neg),
            Err(LakeDiffError::InvalidContract(_))
        ));

        let nan_val = r#"
[max_abs_sum_delta]
net_balance = nan
"#;
        assert!(matches!(
            DiffExpectation::from_toml_str(nan_val),
            Err(LakeDiffError::InvalidContract(_))
        ));

        let empty_col = r#"
[max_abs_sum_delta]
"   " = 1.0
"#;
        assert!(matches!(
            DiffExpectation::from_toml_str(empty_col),
            Err(LakeDiffError::InvalidContract(_))
        ));
    }
}
