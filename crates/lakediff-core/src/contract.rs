use std::collections::BTreeMap;
use std::path::Path;

use regex::Regex;
use serde::{Deserialize, Serialize};

use crate::error::{LakeDiffError, Result};

/// Top-level data contract loaded from TOML.
#[derive(Debug, Clone, Default, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Contract {
    #[serde(default)]
    pub table: TableContract,
    #[serde(default)]
    pub columns: BTreeMap<String, ColumnContract>,
}

/// Table-level contract constraints.
#[derive(Debug, Clone, Default, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct TableContract {
    pub row_count_min: Option<u64>,
    pub row_count_max: Option<u64>,
    pub max_row_count_drop_pct: Option<f64>,
    pub max_null_rate: Option<f64>,
    pub schema_mode: Option<String>,
    #[serde(default)]
    pub composite_unique: Vec<Vec<String>>,
}

/// Column-level contract constraints and drift thresholds.
#[derive(Debug, Clone, Default, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ColumnContract {
    #[serde(default)]
    pub not_null: bool,
    #[serde(default)]
    pub forbid_blank: bool,
    #[serde(default)]
    pub unique: bool,
    pub max_null_rate: Option<f64>,
    pub min: Option<f64>,
    pub max: Option<f64>,
    pub exclusive_min: Option<f64>,
    pub exclusive_max: Option<f64>,
    pub allowed_values: Option<Vec<String>>,
    pub forbid_values: Option<Vec<String>>,
    pub regex: Option<String>,
    pub max_psi: Option<f64>,
    pub max_w1_sigma: Option<f64>,
    pub max_ndv_change_pct: Option<f64>,
}

impl ColumnContract {
    /// Compiles the column's optional regex pattern.
    pub fn compiled_regex(&self) -> Result<Option<Regex>> {
        match &self.regex {
            Some(pattern) => Regex::new(pattern).map(Some).map_err(|err| {
                LakeDiffError::InvalidContract(format!("invalid regex `{pattern}`: {err}"))
            }),
            None => Ok(None),
        }
    }
}

impl Contract {
    /// Parses and validates a contract from a TOML string.
    pub fn from_toml_str(input: &str) -> Result<Self> {
        let contract: Self = toml::from_str(input).map_err(|err| {
            LakeDiffError::InvalidContract(format!("failed to parse TOML contract: {err}"))
        })?;
        contract.validate()?;
        Ok(contract)
    }

    /// Reads, parses, and validates a contract (`.toml` or ODCS `.yaml`/`.yml`) from disk.
    pub fn from_file(path: &Path) -> Result<Self> {
        Self::from_file_with_object(path, None).map(|(c, _)| c)
    }

    /// Reads, parses, and validates a contract from disk, selecting `object` for multi-object ODCS YAML.
    pub fn from_file_with_object(
        path: &Path,
        object: Option<&str>,
    ) -> Result<(Self, Vec<crate::odcs::OdcsDiagnostic>)> {
        let content = std::fs::read_to_string(path)?;
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .map(str::to_ascii_lowercase);
        match ext.as_deref() {
            Some("yaml" | "yml") => crate::odcs::parse_odcs_yaml_str(&content, object),
            _ => Self::from_toml_str(&content).map(|c| (c, Vec::new())),
        }
    }

    /// Validates all table-level and column-level constraints.
    pub fn validate(&self) -> Result<()> {
        if let (Some(min), Some(max)) = (self.table.row_count_min, self.table.row_count_max)
            && min > max
        {
            return Err(LakeDiffError::InvalidContract(format!(
                "table.row_count_min ({min}) must be <= table.row_count_max ({max})"
            )));
        }

        if let Some(drop_pct) = self.table.max_row_count_drop_pct {
            validate_non_negative_finite("table.max_row_count_drop_pct", drop_pct)?;
        }

        if let Some(null_rate) = self.table.max_null_rate
            && (!null_rate.is_finite() || !(0.0..=1.0).contains(&null_rate))
        {
            return Err(LakeDiffError::InvalidContract(format!(
                "table.max_null_rate ({null_rate}) must be in [0.0, 1.0]"
            )));
        }

        if let Some(mode) = &self.table.schema_mode {
            match mode.as_str() {
                "evolve" | "intersect" | "strict" => {}
                other => {
                    return Err(LakeDiffError::InvalidContract(format!(
                        "table.schema_mode `{other}` must be one of `evolve`, `intersect`, or `strict`"
                    )));
                }
            }
        }

        for (idx, group) in self.table.composite_unique.iter().enumerate() {
            if group.is_empty() || group.iter().any(|col| col.trim().is_empty()) {
                return Err(LakeDiffError::InvalidContract(format!(
                    "table.composite_unique[{idx}] must contain at least one non-empty column name"
                )));
            }
        }

        for (col_name, col) in &self.columns {
            if let Some(null_rate) = col.max_null_rate
                && (!null_rate.is_finite() || !(0.0..=1.0).contains(&null_rate))
            {
                return Err(LakeDiffError::InvalidContract(format!(
                    "columns.{col_name}.max_null_rate ({null_rate}) must be in [0.0, 1.0]"
                )));
            }
            if let Some(min) = col.min
                && !min.is_finite()
            {
                return Err(LakeDiffError::InvalidContract(format!(
                    "columns.{col_name}.min must be finite"
                )));
            }
            if let Some(max) = col.max
                && !max.is_finite()
            {
                return Err(LakeDiffError::InvalidContract(format!(
                    "columns.{col_name}.max must be finite"
                )));
            }
            if let Some(ex_min) = col.exclusive_min
                && !ex_min.is_finite()
            {
                return Err(LakeDiffError::InvalidContract(format!(
                    "columns.{col_name}.exclusive_min must be finite"
                )));
            }
            if let Some(ex_max) = col.exclusive_max
                && !ex_max.is_finite()
            {
                return Err(LakeDiffError::InvalidContract(format!(
                    "columns.{col_name}.exclusive_max must be finite"
                )));
            }
            if col.min.is_some() && col.exclusive_min.is_some() {
                return Err(LakeDiffError::InvalidContract(format!(
                    "columns.{col_name} cannot specify both `min` and `exclusive_min`"
                )));
            }
            if col.max.is_some() && col.exclusive_max.is_some() {
                return Err(LakeDiffError::InvalidContract(format!(
                    "columns.{col_name} cannot specify both `max` and `exclusive_max`"
                )));
            }
            if let (Some(min), Some(max)) = (col.min, col.max)
                && min > max
            {
                return Err(LakeDiffError::InvalidContract(format!(
                    "columns.{col_name}.min ({min}) must be <= max ({max})"
                )));
            }
            if let (Some(min), Some(ex_max)) = (col.min, col.exclusive_max)
                && min >= ex_max
            {
                return Err(LakeDiffError::InvalidContract(format!(
                    "columns.{col_name}.min ({min}) must be < exclusive_max ({ex_max})"
                )));
            }
            if let (Some(ex_min), Some(max)) = (col.exclusive_min, col.max)
                && ex_min >= max
            {
                return Err(LakeDiffError::InvalidContract(format!(
                    "columns.{col_name}.exclusive_min ({ex_min}) must be < max ({max})"
                )));
            }
            if let (Some(ex_min), Some(ex_max)) = (col.exclusive_min, col.exclusive_max)
                && ex_min >= ex_max
            {
                return Err(LakeDiffError::InvalidContract(format!(
                    "columns.{col_name}.exclusive_min ({ex_min}) must be < exclusive_max ({ex_max})"
                )));
            }

            if let Some(vals) = &col.forbid_values
                && vals.is_empty()
            {
                return Err(LakeDiffError::InvalidContract(format!(
                    "columns.{col_name}.forbid_values must not be empty"
                )));
            }
            if let (Some(allowed), Some(forbidden)) = (&col.allowed_values, &col.forbid_values) {
                for val in forbidden {
                    if allowed.contains(val) {
                        return Err(LakeDiffError::InvalidContract(format!(
                            "columns.{col_name} cannot both allow and forbid value `{val}`"
                        )));
                    }
                }
            }

            if let Some(pattern) = &col.regex {
                Regex::new(pattern).map_err(|err| {
                    LakeDiffError::InvalidContract(format!(
                        "columns.{col_name}.regex `{pattern}` failed to compile: {err}"
                    ))
                })?;
            }

            if let Some(psi) = col.max_psi {
                validate_non_negative_finite(&format!("columns.{col_name}.max_psi"), psi)?;
            }
            if let Some(w1) = col.max_w1_sigma {
                validate_non_negative_finite(&format!("columns.{col_name}.max_w1_sigma"), w1)?;
            }
            if let Some(ndv) = col.max_ndv_change_pct {
                validate_non_negative_finite(
                    &format!("columns.{col_name}.max_ndv_change_pct"),
                    ndv,
                )?;
            }
        }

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

#[cfg(test)]
#[cfg_attr(test, allow(clippy::unwrap_used))]
mod tests {
    use proptest::prelude::*;

    use super::*;

    #[test]
    fn valid_contract_parses() {
        let toml_str = r#"
[table]
row_count_min = 10
row_count_max = 1000
max_row_count_drop_pct = 5.0
max_null_rate = 0.05
schema_mode = "strict"
composite_unique = [["tenant_id", "event_id"]]

[columns.amount]
not_null = true
min = 0.0
max = 10000.0
max_psi = 0.25
max_w1_sigma = 0.5
max_ndv_change_pct = 15.0

[columns.status]
allowed_values = ["pending", "paid", "failed"]
regex = "^(pending|paid|failed)$"
unique = false
"#;
        let contract = Contract::from_toml_str(toml_str).unwrap();
        assert_eq!(contract.table.row_count_min, Some(10));
        assert_eq!(contract.table.schema_mode.as_deref(), Some("strict"));
        assert_eq!(contract.columns.len(), 2);
        assert!(
            contract.columns["status"]
                .compiled_regex()
                .unwrap()
                .is_some()
        );
    }

    #[test]
    fn rejects_unknown_fields() {
        let bad_top = r#"
unknown_top = 42
[table]
row_count_min = 1
"#;
        let err = Contract::from_toml_str(bad_top).unwrap_err();
        assert!(matches!(err, LakeDiffError::InvalidContract(_)));

        let bad_table = r#"
[table]
bogus_field = true
"#;
        assert!(matches!(
            Contract::from_toml_str(bad_table),
            Err(LakeDiffError::InvalidContract(_))
        ));

        let bad_col = r#"
[columns.id]
unknown_rule = "nope"
"#;
        assert!(matches!(
            Contract::from_toml_str(bad_col),
            Err(LakeDiffError::InvalidContract(_))
        ));
    }

    #[test]
    fn rejects_invalid_constraints() {
        let bad_regex = r#"
[columns.email]
regex = "[unclosed"
"#;
        assert!(matches!(
            Contract::from_toml_str(bad_regex),
            Err(LakeDiffError::InvalidContract(_))
        ));

        let bad_minmax = r#"
[columns.price]
min = 100.0
max = 10.0
"#;
        assert!(matches!(
            Contract::from_toml_str(bad_minmax),
            Err(LakeDiffError::InvalidContract(_))
        ));

        let bad_null_rate = r#"
[table]
max_null_rate = 1.5
"#;
        assert!(matches!(
            Contract::from_toml_str(bad_null_rate),
            Err(LakeDiffError::InvalidContract(_))
        ));

        let bad_schema_mode = r#"
[table]
schema_mode = "invalid_mode"
"#;
        assert!(matches!(
            Contract::from_toml_str(bad_schema_mode),
            Err(LakeDiffError::InvalidContract(_))
        ));

        let bad_threshold = r#"
[columns.score]
max_psi = -0.1
"#;
        assert!(matches!(
            Contract::from_toml_str(bad_threshold),
            Err(LakeDiffError::InvalidContract(_))
        ));
    }

    #[test]
    fn loads_from_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("contract.toml");
        std::fs::write(
            &path,
            "[table]\nschema_mode = \"intersect\"\n[columns.id]\nnot_null = true\nunique = true\n",
        )
        .unwrap();
        let contract = Contract::from_file(&path).unwrap();
        assert!(contract.columns["id"].not_null);
        assert!(contract.columns["id"].unique);

        let yaml_path = dir.path().join("odcs.yaml");
        std::fs::write(
            &yaml_path,
            "apiVersion: v3.2.0\nkind: DataContract\nschema:\n  - name: orders\n    properties:\n      - name: amount\n        logicalTypeOptions:\n          exclusiveMinimum: 0\n          exclusiveMaximum: 100\n",
        )
        .unwrap();
        let (odcs_contract, diags) = Contract::from_file_with_object(&yaml_path, None).unwrap();
        assert!(diags.is_empty());
        assert_eq!(odcs_contract.columns["amount"].exclusive_min, Some(0.0));
        assert_eq!(odcs_contract.columns["amount"].exclusive_max, Some(100.0));
    }

    #[test]
    fn validates_exclusive_bounds_and_col_null_rate() {
        let valid = r#"
[columns.rate]
max_null_rate = 0.25
exclusive_min = 0.0
exclusive_max = 1.0
"#;
        assert!(Contract::from_toml_str(valid).is_ok());

        let both_min = r#"
[columns.x]
min = 0.0
exclusive_min = 0.0
"#;
        assert!(matches!(
            Contract::from_toml_str(both_min),
            Err(LakeDiffError::InvalidContract(_))
        ));

        let ex_min_ge_max = r#"
[columns.x]
exclusive_min = 10.0
max = 10.0
"#;
        assert!(matches!(
            Contract::from_toml_str(ex_min_ge_max),
            Err(LakeDiffError::InvalidContract(_))
        ));

        let bad_col_null_rate = r#"
[columns.x]
max_null_rate = 1.2
"#;
        assert!(matches!(
            Contract::from_toml_str(bad_col_null_rate),
            Err(LakeDiffError::InvalidContract(_))
        ));
    }

    #[test]
    fn validates_forbid_blank_and_forbid_values() {
        let valid = r#"
[columns.name]
forbid_blank = true
forbid_values = ["", "N/A"]
"#;
        let contract = Contract::from_toml_str(valid).unwrap();
        assert!(contract.columns["name"].forbid_blank);
        assert_eq!(
            contract.columns["name"].forbid_values.as_deref(),
            Some(&[String::new(), "N/A".to_string()][..])
        );

        let empty_forbid = r#"
[columns.name]
forbid_values = []
"#;
        assert!(matches!(
            Contract::from_toml_str(empty_forbid),
            Err(LakeDiffError::InvalidContract(_))
        ));

        let overlap = r#"
[columns.status]
allowed_values = ["pending", "N/A"]
forbid_values = ["N/A", "unknown"]
"#;
        assert!(matches!(
            Contract::from_toml_str(overlap),
            Err(LakeDiffError::InvalidContract(_))
        ));
    }

    proptest! {
        #[test]
        fn prop_valid_bounds_and_thresholds_accepted(
            a in -1e6f64..1e6f64,
            b in -1e6f64..1e6f64,
            null_rate in 0.0f64..=1.0f64,
            psi in 0.0f64..100.0f64,
            w1 in 0.0f64..100.0f64,
            ndv in 0.0f64..1000.0f64,
        ) {
            let (min, max) = if a <= b { (a, b) } else { (b, a) };
            let toml_str = format!(
                "[table]\nmax_null_rate = {null_rate}\nschema_mode = \"evolve\"\n[columns.x]\nmin = {min}\nmax = {max}\nmax_psi = {psi}\nmax_w1_sigma = {w1}\nmax_ndv_change_pct = {ndv}\n"
            );
            prop_assert!(Contract::from_toml_str(&toml_str).is_ok());
        }
    }
}
