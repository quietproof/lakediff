use std::cmp::Ordering;
use std::collections::{BTreeMap, HashSet};

use crate::contract::{ColumnContract, Contract, NumericBound};
use crate::error::{LakeDiffError, Result};

const MAX_YAML_DEPTH: usize = 64;
const MAX_ALIAS_EXPANSIONS: usize = 64;
const MAX_YAML_NODES: usize = 65_536;

/// Diagnostic emitted when an ODCS v3.2 YAML contract contains unconsumed semantic keys
/// or rules that cannot be losslessly represented in [`Contract`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OdcsDiagnostic {
    pub path: String,
    pub message: String,
}

#[derive(Debug, Clone, PartialEq)]
enum YamlValue {
    Null,
    Bool(bool),
    Int(i128),
    Float(f64),
    Str(String),
    Seq(Vec<YamlValue>),
    Map(Vec<(String, YamlValue)>),
}

impl YamlValue {
    fn as_map(&self) -> Option<&[(String, YamlValue)]> {
        match self {
            Self::Map(entries) => Some(entries),
            _ => None,
        }
    }

    fn as_seq(&self) -> Option<&[YamlValue]> {
        match self {
            Self::Seq(items) => Some(items),
            _ => None,
        }
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s),
            _ => None,
        }
    }

    fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Int(i) => Some(*i as f64),
            Self::Float(f) => Some(*f),
            _ => None,
        }
    }

    fn as_numeric_bound(&self) -> Option<NumericBound> {
        match self {
            Self::Int(i) => Some(NumericBound::Int(*i)),
            Self::Float(f) => Some(NumericBound::Float(*f)),
            _ => None,
        }
    }

    fn as_u64(&self) -> Option<u64> {
        match self {
            Self::Int(i) if *i >= 0 => u64::try_from(*i).ok(),
            _ => None,
        }
    }

    fn get(&self, key: &str) -> Option<&YamlValue> {
        self.as_map()?
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v)
    }

    fn scalar_to_string(&self) -> Option<String> {
        match self {
            Self::Str(s) => Some(s.clone()),
            Self::Int(i) => Some(i.to_string()),
            Self::Float(f) => Some(f.to_string()),
            Self::Bool(b) => Some(b.to_string()),
            Self::Null | Self::Seq(_) | Self::Map(_) => None,
        }
    }
}

struct Line<'a> {
    num: usize,
    indent: usize,
    content: &'a str,
}

struct YamlParser<'a> {
    lines: Vec<Line<'a>>,
    pos: usize,
    anchors: BTreeMap<String, YamlValue>,
    alias_expansions: usize,
    total_nodes: usize,
}

fn yaml_node_count(root: &YamlValue) -> usize {
    let mut stack = vec![root];
    let mut count = 0usize;
    while let Some(node) = stack.pop() {
        count = count.saturating_add(1);
        match node {
            YamlValue::Seq(items) => {
                for item in items {
                    stack.push(item);
                }
            }
            YamlValue::Map(entries) => {
                for (_, val) in entries {
                    stack.push(val);
                }
            }
            _ => {}
        }
    }
    count
}

fn ends_with_block_scalar_indicator(trimmed: &str) -> bool {
    if let Some((_, val)) = split_mapping_kv(trimmed) {
        return matches!(val.trim(), "|" | "|-" | ">" | ">-");
    }
    if is_seq_item(trimmed) {
        let after = trimmed.strip_prefix('-').unwrap_or("").trim();
        return matches!(after, "|" | "|-" | ">" | ">-");
    }
    false
}

fn parse_yaml_str(input: &str) -> Result<YamlValue> {
    let mut lines = Vec::new();
    let mut saw_doc_start = false;
    let mut saw_content = false;
    let mut block_scalar_parent_indent: Option<usize> = None;

    for (idx, raw_line) in input.lines().enumerate() {
        let line_num = idx + 1;
        let stripped = raw_line.trim_end_matches('\r');
        if stripped.contains('\t') {
            let leading = stripped
                .chars()
                .take_while(|c| *c == ' ' || *c == '\t')
                .collect::<String>();
            if leading.contains('\t') {
                return Err(LakeDiffError::InvalidContract(format!(
                    "YAML line {line_num}: tabs are not allowed in indentation"
                )));
            }
        }
        if let Some(parent_indent) = block_scalar_parent_indent {
            if stripped.trim().is_empty() {
                continue;
            }
            let raw_indent = stripped.len() - stripped.trim_start().len();
            if raw_indent > parent_indent {
                saw_content = true;
                lines.push(Line {
                    num: line_num,
                    indent: raw_indent,
                    content: stripped.trim(),
                });
                continue;
            }
            block_scalar_parent_indent = None;
        }
        let no_comment = strip_line_comment(stripped);
        let trimmed = no_comment.trim();
        if trimmed.is_empty() {
            continue;
        }
        if !saw_content
            && !saw_doc_start
            && (trimmed.starts_with("%YAML ") || trimmed.starts_with("%TAG "))
        {
            continue;
        }
        if trimmed == "---" || trimmed.starts_with("--- ") {
            if saw_doc_start || saw_content {
                return Err(LakeDiffError::InvalidContract(format!(
                    "YAML line {line_num}: multi-document streams are not supported"
                )));
            }
            saw_doc_start = true;
            let rest = trimmed.strip_prefix("---").unwrap_or("").trim();
            if !rest.is_empty() {
                let indent = no_comment.len() - no_comment.trim_start().len();
                saw_content = true;
                if ends_with_block_scalar_indicator(rest) {
                    block_scalar_parent_indent = Some(indent);
                }
                lines.push(Line {
                    num: line_num,
                    indent,
                    content: rest,
                });
            }
            continue;
        }
        if trimmed == "..." {
            let remaining = input.lines().skip(idx + 1).any(|l| {
                let c = strip_line_comment(l.trim_end_matches('\r'));
                !c.trim().is_empty()
            });
            if remaining {
                return Err(LakeDiffError::InvalidContract(format!(
                    "YAML line {line_num}: multi-document streams are not supported"
                )));
            }
            break;
        }
        let indent = no_comment.len() - no_comment.trim_start().len();
        saw_content = true;
        if ends_with_block_scalar_indicator(trimmed) {
            block_scalar_parent_indent = Some(indent);
        }
        lines.push(Line {
            num: line_num,
            indent,
            content: trimmed,
        });
    }

    if lines.is_empty() {
        return Ok(YamlValue::Null);
    }

    let mut parser = YamlParser {
        lines,
        pos: 0,
        anchors: BTreeMap::new(),
        alias_expansions: 0,
        total_nodes: 0,
    };
    let min_indent = parser.lines[0].indent;
    let val = parser.parse_node(min_indent, 0)?;
    if parser.pos < parser.lines.len() {
        let line = &parser.lines[parser.pos];
        return Err(LakeDiffError::InvalidContract(format!(
            "YAML line {}: unexpected trailing content `{}`",
            line.num, line.content
        )));
    }
    Ok(val)
}

fn strip_line_comment(line: &str) -> &str {
    let bytes = line.as_bytes();
    let mut in_single = false;
    let mut in_double = false;
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if in_single {
            if b == b'\'' {
                if i + 1 < bytes.len() && bytes[i + 1] == b'\'' {
                    i += 2;
                    continue;
                }
                in_single = false;
            }
        } else if in_double {
            if b == b'\\' {
                i += 2;
                continue;
            }
            if b == b'"' {
                in_double = false;
            }
        } else {
            if b == b'\'' {
                in_single = true;
            } else if b == b'"' {
                in_double = true;
            } else if b == b'#' && (i == 0 || bytes[i - 1].is_ascii_whitespace()) {
                return &line[..i];
            }
        }
        i += 1;
    }
    line
}

impl<'a> YamlParser<'a> {
    fn count_nodes(&mut self, added: usize, line_num: usize) -> Result<()> {
        let next = self.total_nodes.saturating_add(added);
        if next > MAX_YAML_NODES {
            return Err(LakeDiffError::InvalidContract(format!(
                "YAML line {line_num}: alias/node expansion budget ({MAX_YAML_NODES}) exceeded"
            )));
        }
        self.total_nodes = next;
        Ok(())
    }

    fn peek(&self) -> Option<&Line<'a>> {
        self.lines.get(self.pos)
    }

    fn collect_flow_text(&mut self, first: &str, line_num: usize) -> Result<String> {
        let mut buf = first.to_owned();
        let mut depth = flow_bracket_delta(first);
        while depth > 0 {
            let Some(next) = self.peek().map(|l| l.content) else {
                return Err(LakeDiffError::InvalidContract(format!(
                    "YAML line {line_num}: unterminated flow collection"
                )));
            };
            self.pos += 1;
            buf.push(' ');
            buf.push_str(next);
            depth += flow_bracket_delta(next);
        }
        Ok(buf)
    }

    fn parse_node(&mut self, min_indent: usize, depth: usize) -> Result<YamlValue> {
        if depth > MAX_YAML_DEPTH {
            return Err(LakeDiffError::InvalidContract(
                "YAML nesting depth exceeds maximum".to_owned(),
            ));
        }
        let Some(line) = self.peek() else {
            return Ok(YamlValue::Null);
        };
        if line.indent < min_indent {
            return Ok(YamlValue::Null);
        }
        let indent = line.indent;
        let content = line.content;
        let line_num = line.num;
        self.count_nodes(1, line_num)?;

        if is_seq_item(content) {
            return self.parse_block_seq(indent, depth + 1);
        }
        if split_mapping_kv(content).is_some() {
            let mut seen = HashSet::new();
            return self.parse_block_map_with_seen(indent, &mut seen, depth + 1);
        }
        if content.starts_with('[') || content.starts_with('{') {
            self.pos += 1;
            let flow = self.collect_flow_text(content, line_num)?;
            return self.parse_flow_str(&flow, line_num, depth + 1);
        }
        self.pos += 1;
        self.parse_scalar_with_anchor(content, line_num)
    }

    fn parse_block_seq(&mut self, seq_indent: usize, depth: usize) -> Result<YamlValue> {
        if depth > MAX_YAML_DEPTH {
            return Err(LakeDiffError::InvalidContract(
                "YAML nesting depth exceeds maximum".to_owned(),
            ));
        }
        let mut items = Vec::new();
        while let Some(line) = self.peek() {
            if line.indent < seq_indent || (line.indent == seq_indent && !is_seq_item(line.content))
            {
                break;
            }
            if line.indent != seq_indent {
                return Err(LakeDiffError::InvalidContract(format!(
                    "YAML line {}: inconsistent sequence indentation",
                    line.num
                )));
            }
            let line_num = line.num;
            let content = line.content;
            let after_dash = content.strip_prefix('-').unwrap_or("").trim_start();
            self.pos += 1;

            if after_dash.is_empty() {
                if let Some(next) = self.peek() {
                    if next.indent > seq_indent {
                        let next_indent = next.indent;
                        items.push(self.parse_node(next_indent, depth + 1)?);
                    } else {
                        items.push(YamlValue::Null);
                    }
                } else {
                    items.push(YamlValue::Null);
                }
                continue;
            }

            if let Some((anchor_name, rest)) = strip_anchor_prefix(after_dash, line_num)? {
                let val = if rest.is_empty() {
                    if let Some(next) = self.peek()
                        && next.indent > seq_indent
                    {
                        let next_indent = next.indent;
                        self.parse_node(next_indent, depth + 1)?
                    } else {
                        YamlValue::Null
                    }
                } else if split_mapping_kv(rest).is_some() {
                    self.parse_inline_seq_map(rest, seq_indent, line_num, depth + 1)?
                } else {
                    self.parse_inline_value(rest, line_num, depth + 1)?
                };
                self.anchors.insert(anchor_name, val.clone());
                items.push(val);
                continue;
            }

            if is_seq_item(after_dash) {
                let nested_indent = seq_indent + (content.len() - after_dash.len());
                let mut nested = vec![self.parse_inline_value(
                    after_dash.strip_prefix('-').unwrap_or("").trim(),
                    line_num,
                    depth + 1,
                )?];
                while let Some(next) = self.peek() {
                    if next.indent == nested_indent && is_seq_item(next.content) {
                        let sub_line_num = next.num;
                        let sub_after = next.content.strip_prefix('-').unwrap_or("").trim();
                        self.pos += 1;
                        nested.push(self.parse_inline_value(sub_after, sub_line_num, depth + 1)?);
                    } else {
                        break;
                    }
                }
                items.push(YamlValue::Seq(nested));
            } else if split_mapping_kv(after_dash).is_some() {
                let map_val =
                    self.parse_inline_seq_map(after_dash, seq_indent, line_num, depth + 1)?;
                items.push(map_val);
            } else {
                items.push(self.parse_inline_value(after_dash, line_num, depth + 1)?);
            }
        }
        Ok(YamlValue::Seq(items))
    }

    fn parse_inline_seq_map(
        &mut self,
        first_kv: &'a str,
        seq_indent: usize,
        line_num: usize,
        depth: usize,
    ) -> Result<YamlValue> {
        let Some((k, v_raw)) = split_mapping_kv(first_kv) else {
            return Err(LakeDiffError::InvalidContract(format!(
                "YAML line {line_num}: expected mapping entry"
            )));
        };
        let key = parse_key_scalar(k, line_num)?;
        let mut seen = HashSet::new();
        seen.insert(key.clone());
        let first_val = self.parse_map_value(v_raw, seq_indent + 1, line_num, depth + 1)?;
        let mut entries = vec![(key, first_val)];

        if let Some(next) = self.peek()
            && next.indent > seq_indent
            && !is_seq_item(next.content)
        {
            let map_indent = next.indent;
            let YamlValue::Map(rest) =
                self.parse_block_map_with_seen(map_indent, &mut seen, depth + 1)?
            else {
                return Err(LakeDiffError::InvalidContract(format!(
                    "YAML line {}: expected mapping",
                    line_num
                )));
            };
            entries.extend(rest);
        }

        Ok(YamlValue::Map(entries))
    }

    fn parse_block_map_with_seen(
        &mut self,
        map_indent: usize,
        seen: &mut HashSet<String>,
        depth: usize,
    ) -> Result<YamlValue> {
        if depth > MAX_YAML_DEPTH {
            return Err(LakeDiffError::InvalidContract(
                "YAML nesting depth exceeds maximum".to_owned(),
            ));
        }
        let mut entries = Vec::new();
        while let Some(line) = self.peek() {
            if line.indent < map_indent {
                break;
            }
            if line.indent > map_indent {
                return Err(LakeDiffError::InvalidContract(format!(
                    "YAML line {}: unexpected indentation",
                    line.num
                )));
            }
            if is_seq_item(line.content) {
                break;
            }
            let line_num = line.num;
            let content = line.content;
            let Some((raw_key, raw_val)) = split_mapping_kv(content) else {
                return Err(LakeDiffError::InvalidContract(format!(
                    "YAML line {line_num}: expected `key: value` mapping entry"
                )));
            };
            let key = parse_key_scalar(raw_key, line_num)?;
            if !seen.insert(key.clone()) {
                return Err(LakeDiffError::InvalidContract(format!(
                    "YAML line {line_num}: duplicate mapping key `{key}`"
                )));
            }
            self.pos += 1;
            let val = self.parse_map_value(raw_val, map_indent, line_num, depth + 1)?;
            entries.push((key, val));
        }
        Ok(YamlValue::Map(entries))
    }

    fn parse_map_value(
        &mut self,
        raw_val: &'a str,
        parent_indent: usize,
        line_num: usize,
        depth: usize,
    ) -> Result<YamlValue> {
        let trimmed = raw_val.trim();
        if trimmed.is_empty() {
            if let Some(next) = self.peek()
                && (next.indent > parent_indent
                    || (next.indent == parent_indent && is_seq_item(next.content)))
            {
                let next_indent = next.indent;
                return self.parse_node(next_indent, depth + 1);
            }
            return Ok(YamlValue::Null);
        }

        if let Some((anchor_name, rest)) = strip_anchor_prefix(trimmed, line_num)? {
            let val = if rest.is_empty() {
                if let Some(next) = self.peek() {
                    if next.indent > parent_indent
                        || (next.indent == parent_indent && is_seq_item(next.content))
                    {
                        let next_indent = next.indent;
                        self.parse_node(next_indent, depth + 1)?
                    } else {
                        YamlValue::Null
                    }
                } else {
                    YamlValue::Null
                }
            } else {
                self.parse_inline_value(rest, line_num, depth + 1)?
            };
            self.anchors.insert(anchor_name, val.clone());
            return Ok(val);
        }

        if trimmed == "|" || trimmed == "|-" || trimmed == ">" || trimmed == ">-" {
            let fold = trimmed.starts_with('>');
            return Ok(YamlValue::Str(self.parse_block_scalar(parent_indent, fold)));
        }

        self.parse_inline_value(trimmed, line_num, depth + 1)
    }

    fn parse_block_scalar(&mut self, parent_indent: usize, fold: bool) -> String {
        let mut parts: Vec<&'a str> = Vec::new();
        while let Some(line) = self.peek() {
            if line.indent <= parent_indent {
                break;
            }
            parts.push(line.content);
            self.pos += 1;
        }
        if fold {
            parts.join(" ")
        } else {
            parts.join("\n")
        }
    }

    fn parse_inline_value(
        &mut self,
        trimmed: &str,
        line_num: usize,
        depth: usize,
    ) -> Result<YamlValue> {
        if trimmed.starts_with('[') || trimmed.starts_with('{') {
            let flow = self.collect_flow_text(trimmed, line_num)?;
            return self.parse_flow_str(&flow, line_num, depth + 1);
        }
        self.parse_scalar_with_anchor(trimmed, line_num)
    }

    fn parse_scalar_with_anchor(&mut self, trimmed: &str, line_num: usize) -> Result<YamlValue> {
        if let Some(alias) = trimmed.strip_prefix('*') {
            let name = alias.trim();
            if name.is_empty() {
                return Err(LakeDiffError::InvalidContract(format!(
                    "YAML line {line_num}: empty alias `*`"
                )));
            }
            self.alias_expansions += 1;
            if self.alias_expansions > MAX_ALIAS_EXPANSIONS {
                return Err(LakeDiffError::InvalidContract(format!(
                    "YAML line {line_num}: alias expansion budget ({MAX_ALIAS_EXPANSIONS}) exceeded"
                )));
            }
            let added = {
                let Some(anchored) = self.anchors.get(name) else {
                    return Err(LakeDiffError::InvalidContract(format!(
                        "YAML line {line_num}: undefined alias `*{name}`"
                    )));
                };
                yaml_node_count(anchored)
            };
            self.count_nodes(added, line_num)?;
            return Ok(self.anchors[name].clone());
        }
        if let Some((anchor_name, rest)) = strip_anchor_prefix(trimmed, line_num)? {
            let val = if rest.is_empty() {
                YamlValue::Null
            } else {
                parse_scalar(rest, line_num)?
            };
            self.anchors.insert(anchor_name, val.clone());
            return Ok(val);
        }
        self.count_nodes(1, line_num)?;
        parse_scalar(trimmed, line_num)
    }

    fn parse_flow_str(&mut self, input: &str, line_num: usize, depth: usize) -> Result<YamlValue> {
        let mut cursor = FlowCursor {
            src: input,
            pos: 0,
            line_num,
        };
        let val = self.parse_flow_value(&mut cursor, depth)?;
        cursor.skip_ws();
        if cursor.pos < cursor.src.len() {
            return Err(LakeDiffError::InvalidContract(format!(
                "YAML line {line_num}: unexpected trailing characters in flow collection"
            )));
        }
        Ok(val)
    }

    fn parse_flow_value(&mut self, cursor: &mut FlowCursor<'_>, depth: usize) -> Result<YamlValue> {
        if depth > MAX_YAML_DEPTH {
            return Err(LakeDiffError::InvalidContract(
                "YAML nesting depth exceeds maximum".to_owned(),
            ));
        }
        cursor.skip_ws();
        match cursor.peek_char() {
            Some('[') => {
                cursor.pos += 1;
                let mut items = Vec::new();
                loop {
                    cursor.skip_ws();
                    if cursor.peek_char() == Some(']') {
                        cursor.pos += 1;
                        return Ok(YamlValue::Seq(items));
                    }
                    items.push(self.parse_flow_value(cursor, depth + 1)?);
                    cursor.skip_ws();
                    match cursor.peek_char() {
                        Some(',') => cursor.pos += 1,
                        Some(']') => {
                            cursor.pos += 1;
                            return Ok(YamlValue::Seq(items));
                        }
                        _ => {
                            return Err(LakeDiffError::InvalidContract(format!(
                                "YAML line {}: expected `,` or `]` in flow sequence",
                                cursor.line_num
                            )));
                        }
                    }
                }
            }
            Some('{') => {
                cursor.pos += 1;
                let mut entries = Vec::new();
                let mut seen = HashSet::new();
                loop {
                    cursor.skip_ws();
                    if cursor.peek_char() == Some('}') {
                        cursor.pos += 1;
                        return Ok(YamlValue::Map(entries));
                    }
                    let key_val = self.parse_flow_scalar_or_quoted(cursor, true)?;
                    let key = key_val.scalar_to_string().ok_or_else(|| {
                        LakeDiffError::InvalidContract(format!(
                            "YAML line {}: flow mapping key must be a scalar",
                            cursor.line_num
                        ))
                    })?;
                    if !seen.insert(key.clone()) {
                        return Err(LakeDiffError::InvalidContract(format!(
                            "YAML line {}: duplicate mapping key `{key}`",
                            cursor.line_num
                        )));
                    }
                    cursor.skip_ws();
                    if cursor.peek_char() != Some(':') {
                        return Err(LakeDiffError::InvalidContract(format!(
                            "YAML line {}: expected `:` in flow mapping",
                            cursor.line_num
                        )));
                    }
                    cursor.pos += 1;
                    let val = self.parse_flow_value(cursor, depth + 1)?;
                    entries.push((key, val));
                    cursor.skip_ws();
                    match cursor.peek_char() {
                        Some(',') => cursor.pos += 1,
                        Some('}') => {
                            cursor.pos += 1;
                            return Ok(YamlValue::Map(entries));
                        }
                        _ => {
                            return Err(LakeDiffError::InvalidContract(format!(
                                "YAML line {}: expected `,` or `}}` in flow mapping",
                                cursor.line_num
                            )));
                        }
                    }
                }
            }
            _ => self.parse_flow_scalar_or_quoted(cursor, false),
        }
    }

    fn parse_flow_scalar_or_quoted(
        &mut self,
        cursor: &mut FlowCursor<'_>,
        is_key: bool,
    ) -> Result<YamlValue> {
        cursor.skip_ws();
        let line_num = cursor.line_num;
        match cursor.peek_char() {
            Some('"') => {
                let (parsed, consumed) =
                    parse_double_quoted_prefix(&cursor.src[cursor.pos..], line_num)?;
                cursor.pos += consumed;
                Ok(YamlValue::Str(parsed))
            }
            Some('\'') => {
                let (parsed, consumed) =
                    parse_single_quoted_prefix(&cursor.src[cursor.pos..], line_num)?;
                cursor.pos += consumed;
                Ok(YamlValue::Str(parsed))
            }
            _ => {
                let start = cursor.pos;
                let bytes = cursor.src.as_bytes();
                while cursor.pos < bytes.len() {
                    let b = bytes[cursor.pos];
                    if matches!(b, b',' | b']' | b'}') || (is_key && b == b':') {
                        break;
                    }
                    cursor.pos += 1;
                }
                let raw = cursor.src[start..cursor.pos].trim();
                if raw.is_empty() {
                    return Ok(YamlValue::Null);
                }
                self.parse_scalar_with_anchor(raw, line_num)
            }
        }
    }
}

struct FlowCursor<'a> {
    src: &'a str,
    pos: usize,
    line_num: usize,
}

impl FlowCursor<'_> {
    fn skip_ws(&mut self) {
        let bytes = self.src.as_bytes();
        while self.pos < bytes.len() && bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn peek_char(&self) -> Option<char> {
        self.src[self.pos..].chars().next()
    }
}

fn is_seq_item(content: &str) -> bool {
    content == "-" || content.starts_with("- ")
}

fn strip_anchor_prefix(s: &str, line_num: usize) -> Result<Option<(String, &str)>> {
    let Some(after_amp) = s.strip_prefix('&') else {
        return Ok(None);
    };
    let end = after_amp
        .find(|c: char| c.is_ascii_whitespace())
        .unwrap_or(after_amp.len());
    let name = &after_amp[..end];
    if name.is_empty() {
        return Err(LakeDiffError::InvalidContract(format!(
            "YAML line {line_num}: empty anchor `&`"
        )));
    }
    let rest = after_amp[end..].trim_start();
    Ok(Some((name.to_owned(), rest)))
}

fn flow_bracket_delta(s: &str) -> isize {
    let bytes = s.as_bytes();
    let mut in_single = false;
    let mut in_double = false;
    let mut delta = 0isize;
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if in_single {
            if b == b'\'' {
                if i + 1 < bytes.len() && bytes[i + 1] == b'\'' {
                    i += 2;
                    continue;
                }
                in_single = false;
            }
        } else if in_double {
            if b == b'\\' {
                i += 2;
                continue;
            }
            if b == b'"' {
                in_double = false;
            }
        } else {
            match b {
                b'\'' => in_single = true,
                b'"' => in_double = true,
                b'[' | b'{' => delta += 1,
                b']' | b'}' => delta -= 1,
                _ => {}
            }
        }
        i += 1;
    }
    delta
}

fn split_mapping_kv(content: &str) -> Option<(&str, &str)> {
    let bytes = content.as_bytes();
    let mut in_single = false;
    let mut in_double = false;
    let mut flow_depth = 0usize;
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if in_single {
            if b == b'\'' {
                if i + 1 < bytes.len() && bytes[i + 1] == b'\'' {
                    i += 2;
                    continue;
                }
                in_single = false;
            }
        } else if in_double {
            if b == b'\\' {
                i += 2;
                continue;
            }
            if b == b'"' {
                in_double = false;
            }
        } else if b == b'\'' {
            in_single = true;
        } else if b == b'"' {
            in_double = true;
        } else if matches!(b, b'[' | b'{') {
            flow_depth += 1;
        } else if matches!(b, b']' | b'}') {
            flow_depth = flow_depth.saturating_sub(1);
        } else if flow_depth == 0
            && b == b':'
            && (i + 1 == bytes.len() || bytes[i + 1].is_ascii_whitespace())
        {
            let key = content[..i].trim();
            let val = content[i + 1..].trim();
            if !key.is_empty() {
                return Some((key, val));
            }
            return None;
        }
        i += 1;
    }
    None
}

fn parse_key_scalar(raw: &str, line_num: usize) -> Result<String> {
    if raw.starts_with('"') {
        let (s, consumed) = parse_double_quoted_prefix(raw, line_num)?;
        if consumed != raw.len() {
            return Err(LakeDiffError::InvalidContract(format!(
                "YAML line {line_num}: invalid quoted key `{raw}`"
            )));
        }
        return Ok(s);
    }
    if raw.starts_with('\'') {
        let (s, consumed) = parse_single_quoted_prefix(raw, line_num)?;
        if consumed != raw.len() {
            return Err(LakeDiffError::InvalidContract(format!(
                "YAML line {line_num}: invalid quoted key `{raw}`"
            )));
        }
        return Ok(s);
    }
    Ok(raw.to_owned())
}

fn parse_scalar(raw: &str, line_num: usize) -> Result<YamlValue> {
    if raw.starts_with('"') {
        let (s, consumed) = parse_double_quoted_prefix(raw, line_num)?;
        if consumed != raw.len() {
            return Err(LakeDiffError::InvalidContract(format!(
                "YAML line {line_num}: unexpected trailing characters after quoted string"
            )));
        }
        return Ok(YamlValue::Str(s));
    }
    if raw.starts_with('\'') {
        let (s, consumed) = parse_single_quoted_prefix(raw, line_num)?;
        if consumed != raw.len() {
            return Err(LakeDiffError::InvalidContract(format!(
                "YAML line {line_num}: unexpected trailing characters after quoted string"
            )));
        }
        return Ok(YamlValue::Str(s));
    }
    match raw {
        "null" | "Null" | "NULL" | "~" => return Ok(YamlValue::Null),
        "true" | "True" | "TRUE" => return Ok(YamlValue::Bool(true)),
        "false" | "False" | "FALSE" => return Ok(YamlValue::Bool(false)),
        _ => {}
    }
    if let Some(hex) = raw.strip_prefix("0x")
        && !hex.is_empty()
        && let Ok(v) = i128::from_str_radix(hex, 16)
    {
        return Ok(YamlValue::Int(v));
    }
    if let Some(oct) = raw.strip_prefix("0o")
        && !oct.is_empty()
        && let Ok(v) = i128::from_str_radix(oct, 8)
    {
        return Ok(YamlValue::Int(v));
    }
    if let Ok(v) = raw.parse::<i128>() {
        return Ok(YamlValue::Int(v));
    }
    if (raw.contains('.') || raw.contains('e') || raw.contains('E'))
        && let Ok(f) = raw.parse::<f64>()
        && f.is_finite()
    {
        return Ok(YamlValue::Float(f));
    }
    Ok(YamlValue::Str(raw.to_owned()))
}

fn parse_single_quoted_prefix(s: &str, line_num: usize) -> Result<(String, usize)> {
    let mut out = String::new();
    let bytes = s.as_bytes();
    let mut i = 1;
    while i < bytes.len() {
        if bytes[i] == b'\'' {
            if i + 1 < bytes.len() && bytes[i + 1] == b'\'' {
                out.push('\'');
                i += 2;
                continue;
            }
            return Ok((out, i + 1));
        }
        let Some(ch) = s[i..].chars().next() else {
            break;
        };
        out.push(ch);
        i += ch.len_utf8();
    }
    Err(LakeDiffError::InvalidContract(format!(
        "YAML line {line_num}: unterminated single-quoted string"
    )))
}

fn parse_double_quoted_prefix(s: &str, line_num: usize) -> Result<(String, usize)> {
    let mut out = String::new();
    let bytes = s.as_bytes();
    let mut i = 1;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'"' {
            return Ok((out, i + 1));
        }
        if b == b'\\' {
            i += 1;
            if i >= bytes.len() {
                return Err(LakeDiffError::InvalidContract(format!(
                    "YAML line {line_num}: trailing escape in double-quoted string"
                )));
            }
            match bytes[i] {
                b'"' => out.push('"'),
                b'\\' => out.push('\\'),
                b'/' => out.push('/'),
                b'n' => out.push('\n'),
                b'r' => out.push('\r'),
                b't' => out.push('\t'),
                b'0' => out.push('\0'),
                b' ' => out.push(' '),
                b'x' => {
                    let hex = s.get(i + 1..i + 3).ok_or_else(|| {
                        LakeDiffError::InvalidContract(format!(
                            "YAML line {line_num}: invalid \\x escape"
                        ))
                    })?;
                    let code = u8::from_str_radix(hex, 16).map_err(|_| {
                        LakeDiffError::InvalidContract(format!(
                            "YAML line {line_num}: invalid \\x escape `{hex}`"
                        ))
                    })?;
                    out.push(code as char);
                    i += 2;
                }
                b'u' => {
                    let hex = s.get(i + 1..i + 5).ok_or_else(|| {
                        LakeDiffError::InvalidContract(format!(
                            "YAML line {line_num}: invalid \\u escape"
                        ))
                    })?;
                    let code = u32::from_str_radix(hex, 16).map_err(|_| {
                        LakeDiffError::InvalidContract(format!(
                            "YAML line {line_num}: invalid \\u escape `{hex}`"
                        ))
                    })?;
                    let ch = char::from_u32(code).ok_or_else(|| {
                        LakeDiffError::InvalidContract(format!(
                            "YAML line {line_num}: invalid unicode scalar U+{hex}"
                        ))
                    })?;
                    out.push(ch);
                    i += 4;
                }
                other => {
                    return Err(LakeDiffError::InvalidContract(format!(
                        "YAML line {line_num}: unsupported escape `\\{}`",
                        other as char
                    )));
                }
            }
            i += 1;
            continue;
        }
        let Some(ch) = s[i..].chars().next() else {
            break;
        };
        out.push(ch);
        i += ch.len_utf8();
    }
    Err(LakeDiffError::InvalidContract(format!(
        "YAML line {line_num}: unterminated double-quoted string"
    )))
}

const TOP_DESCRIPTIVE_KEYS: &[&str] = &[
    "apiVersion",
    "kind",
    "id",
    "name",
    "version",
    "status",
    "domain",
    "description",
    "tags",
    "team",
    "servers",
    "support",
    "slaProperties",
    "authoritativeDefinitions",
    "customProperties",
];

const SCHEMA_DESCRIPTIVE_KEYS: &[&str] = &[
    "name",
    "physicalName",
    "businessName",
    "description",
    "tags",
    "logicalType",
    "physicalType",
    "authoritativeDefinitions",
    "customProperties",
    "dataGranularityDescription",
];

const PROP_DESCRIPTIVE_KEYS: &[&str] = &[
    "name",
    "physicalName",
    "businessName",
    "description",
    "tags",
    "logicalType",
    "physicalType",
    "authoritativeDefinitions",
    "customProperties",
    "classification",
    "examples",
];

const QUALITY_DESCRIPTIVE_KEYS: &[&str] = &[
    "id",
    "name",
    "description",
    "dimension",
    "type",
    "severity",
    "businessImpact",
    "scheduler",
    "schedule",
    "tags",
    "authoritativeDefinitions",
    "customProperties",
];

/// Parses an ODCS v3.2 YAML contract string into a [`Contract`] and any [`OdcsDiagnostic`] warnings.
pub(crate) fn parse_odcs_yaml_str(
    input: &str,
    object_name: Option<&str>,
) -> Result<(Contract, Vec<OdcsDiagnostic>)> {
    let root = parse_yaml_str(input)?;
    let Some(top_map) = root.as_map() else {
        return Err(LakeDiffError::InvalidContract(
            "ODCS YAML root must be a mapping".to_owned(),
        ));
    };

    let mut diagnostics = Vec::new();
    let mut contract = Contract::default();

    for (k, v) in top_map {
        if k == "schema" {
            continue;
        }
        if TOP_DESCRIPTIVE_KEYS.contains(&k.as_str()) {
            if k == "customProperties" {
                check_custom_properties(v, "customProperties", &mut diagnostics);
            }
            continue;
        }
        diagnostics.push(OdcsDiagnostic {
            path: k.clone(),
            message: format!("unconsumed top-level key `{k}`"),
        });
    }

    let Some(schema_val) = root.get("schema") else {
        return Err(LakeDiffError::InvalidContract(
            "ODCS YAML is missing `schema` array".to_owned(),
        ));
    };
    let Some(schemas) = schema_val.as_seq() else {
        return Err(LakeDiffError::InvalidContract(
            "ODCS `schema` must be a sequence".to_owned(),
        ));
    };
    if schemas.is_empty() {
        return Err(LakeDiffError::InvalidContract(
            "ODCS `schema` array must not be empty".to_owned(),
        ));
    }

    let (schema_idx, schema_obj) = select_schema_object(schemas, object_name)?;
    let schema_path = format!("schema[{schema_idx}]");
    let Some(schema_map) = schema_obj.as_map() else {
        return Err(LakeDiffError::InvalidContract(format!(
            "ODCS `{schema_path}` must be a mapping"
        )));
    };

    for (k, v) in schema_map {
        if matches!(k.as_str(), "properties" | "quality") {
            continue;
        }
        if SCHEMA_DESCRIPTIVE_KEYS.contains(&k.as_str()) {
            if k == "customProperties" {
                check_custom_properties(
                    v,
                    &format!("{schema_path}.customProperties"),
                    &mut diagnostics,
                );
            }
            continue;
        }
        diagnostics.push(OdcsDiagnostic {
            path: format!("{schema_path}.{k}"),
            message: format!("unconsumed schema key `{k}`"),
        });
    }

    if let Some(quality_val) = schema_obj.get("quality") {
        let Some(rules) = quality_val.as_seq() else {
            return Err(LakeDiffError::InvalidContract(format!(
                "ODCS `{schema_path}.quality` must be a sequence"
            )));
        };
        for (q_idx, rule) in rules.iter().enumerate() {
            let q_path = format!("{schema_path}.quality[{q_idx}]");
            translate_table_quality_rule(rule, &q_path, &mut contract, &mut diagnostics)?;
        }
    }

    let mut pk_cols: Vec<(i128, usize, String)> = Vec::new();
    if let Some(props_val) = schema_obj.get("properties") {
        let Some(props) = props_val.as_seq() else {
            return Err(LakeDiffError::InvalidContract(format!(
                "ODCS `{schema_path}.properties` must be a sequence"
            )));
        };
        for (p_idx, prop) in props.iter().enumerate() {
            let p_path = format!("{schema_path}.properties[{p_idx}]");
            translate_property(
                prop,
                p_idx,
                &p_path,
                &mut contract,
                &mut pk_cols,
                &mut diagnostics,
            )?;
        }
    }

    if pk_cols.len() == 1 {
        let col_name = &pk_cols[0].2;
        if let Some(col) = contract.columns.get_mut(col_name) {
            col.unique = true;
        }
    } else if pk_cols.len() > 1 {
        pk_cols.sort_by_key(|(pos, order, _)| (*pos, *order));
        let group = pk_cols.into_iter().map(|(_, _, name)| name).collect();
        contract.table.composite_unique.push(group);
    }

    contract.validate()?;
    Ok((contract, diagnostics))
}

fn check_custom_properties(val: &YamlValue, path: &str, diagnostics: &mut Vec<OdcsDiagnostic>) {
    if let Some(items) = val.as_seq() {
        for (idx, item) in items.iter().enumerate() {
            if item
                .get("property")
                .and_then(YamlValue::as_str)
                .is_some_and(|p| p.eq_ignore_ascii_case("lakediff"))
            {
                diagnostics.push(OdcsDiagnostic {
                    path: format!("{path}[{idx}]"),
                    message: "customProperties `lakediff` entry is not translated automatically"
                        .to_owned(),
                });
            }
        }
    } else if let Some(entries) = val.as_map() {
        for (k, _) in entries {
            if k.eq_ignore_ascii_case("lakediff") {
                diagnostics.push(OdcsDiagnostic {
                    path: format!("{path}.{k}"),
                    message: "customProperties `lakediff` entry is not translated automatically"
                        .to_owned(),
                });
            }
        }
    }
}

fn select_schema_object<'a>(
    schemas: &'a [YamlValue],
    object_name: Option<&str>,
) -> Result<(usize, &'a YamlValue)> {
    match object_name {
        None => {
            if schemas.len() > 1 {
                return Err(LakeDiffError::InvalidContract(format!(
                    "ODCS YAML defines {} schema objects; pass `--object <name>` to select one",
                    schemas.len()
                )));
            }
            Ok((0, &schemas[0]))
        }
        Some(target) => {
            for (idx, obj) in schemas.iter().enumerate() {
                let name_match = obj
                    .get("name")
                    .and_then(YamlValue::as_str)
                    .is_some_and(|s| s == target);
                let phys_match = obj
                    .get("physicalName")
                    .and_then(YamlValue::as_str)
                    .is_some_and(|s| s == target);
                if name_match || phys_match {
                    return Ok((idx, obj));
                }
            }
            Err(LakeDiffError::InvalidContract(format!(
                "ODCS schema object `{target}` not found"
            )))
        }
    }
}

fn translate_property(
    prop: &YamlValue,
    prop_idx: usize,
    p_path: &str,
    contract: &mut Contract,
    pk_cols: &mut Vec<(i128, usize, String)>,
    diagnostics: &mut Vec<OdcsDiagnostic>,
) -> Result<()> {
    let Some(prop_map) = prop.as_map() else {
        return Err(LakeDiffError::InvalidContract(format!(
            "ODCS `{p_path}` must be a mapping"
        )));
    };

    let col_name = prop
        .get("physicalName")
        .and_then(YamlValue::as_str)
        .filter(|s| !s.trim().is_empty())
        .or_else(|| {
            prop.get("name")
                .and_then(YamlValue::as_str)
                .filter(|s| !s.trim().is_empty())
        })
        .ok_or_else(|| {
            LakeDiffError::InvalidContract(format!(
                "ODCS `{p_path}` is missing `physicalName` or `name`"
            ))
        })?
        .to_owned();

    let mut col = contract.columns.remove(&col_name).unwrap_or_default();

    for (k, v) in prop_map {
        match k.as_str() {
            "required" => match v.as_bool() {
                Some(true) => col.not_null = true,
                Some(false) => {}
                None => diagnostics.push(OdcsDiagnostic {
                    path: format!("{p_path}.required"),
                    message: "expected boolean value for `required`".to_owned(),
                }),
            },
            "unique" => match v.as_bool() {
                Some(true) => col.unique = true,
                Some(false) => {}
                None => diagnostics.push(OdcsDiagnostic {
                    path: format!("{p_path}.unique"),
                    message: "expected boolean value for `unique`".to_owned(),
                }),
            },
            "primaryKey" => match v.as_bool() {
                Some(true) => {
                    let pos = prop
                        .get("primaryKeyPosition")
                        .and_then(|pv| match pv {
                            YamlValue::Int(i) => Some(*i),
                            _ => None,
                        })
                        .unwrap_or(i128::MAX);
                    pk_cols.push((pos, prop_idx, col_name.clone()));
                }
                Some(false) => {}
                None => diagnostics.push(OdcsDiagnostic {
                    path: format!("{p_path}.primaryKey"),
                    message: "expected boolean value for `primaryKey`".to_owned(),
                }),
            },
            "primaryKeyPosition" => {}
            "logicalTypeOptions" => {
                translate_logical_type_options(
                    v,
                    &format!("{p_path}.logicalTypeOptions"),
                    &mut col,
                    diagnostics,
                )?;
            }
            "quality" => {
                let Some(rules) = v.as_seq() else {
                    return Err(LakeDiffError::InvalidContract(format!(
                        "ODCS `{p_path}.quality` must be a sequence"
                    )));
                };
                for (q_idx, rule) in rules.iter().enumerate() {
                    translate_column_quality_rule(
                        rule,
                        &format!("{p_path}.quality[{q_idx}]"),
                        &mut col,
                        diagnostics,
                    )?;
                }
            }
            other if PROP_DESCRIPTIVE_KEYS.contains(&other) => {
                if other == "customProperties" {
                    check_custom_properties(v, &format!("{p_path}.customProperties"), diagnostics);
                }
            }
            other => {
                diagnostics.push(OdcsDiagnostic {
                    path: format!("{p_path}.{other}"),
                    message: format!("unconsumed property key `{other}`"),
                });
            }
        }
    }

    contract.columns.insert(col_name, col);
    Ok(())
}

fn translate_logical_type_options(
    val: &YamlValue,
    path: &str,
    col: &mut ColumnContract,
    diagnostics: &mut Vec<OdcsDiagnostic>,
) -> Result<()> {
    let Some(map) = val.as_map() else {
        return Err(LakeDiffError::InvalidContract(format!(
            "ODCS `{path}` must be a mapping"
        )));
    };

    let apply_bound = |bound_val: Option<NumericBound>,
                       ex_val: Option<&YamlValue>,
                       bound_key: &str,
                       ex_key: &str,
                       is_lower: bool,
                       inclusive_out: &mut Option<NumericBound>,
                       exclusive_out: &mut Option<NumericBound>,
                       diagnostics: &mut Vec<OdcsDiagnostic>| {
        match ex_val {
            Some(YamlValue::Bool(true)) => {
                if let Some(m) = bound_val {
                    *exclusive_out = Some(m);
                } else {
                    diagnostics.push(OdcsDiagnostic {
                        path: format!("{path}.{ex_key}"),
                        message: format!("boolean `{ex_key}: true` requires `{bound_key}`"),
                    });
                }
            }
            Some(YamlValue::Bool(false)) | None => {
                if let Some(m) = bound_val {
                    *inclusive_out = Some(m);
                }
            }
            Some(num_val) => {
                if let Some(m) = num_val.as_numeric_bound() {
                    let keep_inclusive = bound_val.is_some_and(|incl| {
                        if is_lower {
                            incl.partial_cmp_bound(&m) == Some(Ordering::Greater)
                        } else {
                            incl.partial_cmp_bound(&m) == Some(Ordering::Less)
                        }
                    });
                    if keep_inclusive {
                        *inclusive_out = bound_val;
                    } else {
                        *exclusive_out = Some(m);
                    }
                } else {
                    diagnostics.push(OdcsDiagnostic {
                        path: format!("{path}.{ex_key}"),
                        message: format!("unrecognized `{ex_key}` value"),
                    });
                }
            }
        }
    };

    apply_bound(
        val.get("minimum").and_then(YamlValue::as_numeric_bound),
        val.get("exclusiveMinimum"),
        "minimum",
        "exclusiveMinimum",
        true,
        &mut col.min,
        &mut col.exclusive_min,
        diagnostics,
    );
    apply_bound(
        val.get("maximum").and_then(YamlValue::as_numeric_bound),
        val.get("exclusiveMaximum"),
        "maximum",
        "exclusiveMaximum",
        false,
        &mut col.max,
        &mut col.exclusive_max,
        diagnostics,
    );

    for (k, v) in map {
        match k.as_str() {
            "minimum" | "maximum" | "exclusiveMinimum" | "exclusiveMaximum" => {}
            "pattern" => {
                if let Some(pat) = v.as_str() {
                    col.regex = Some(pat.to_owned());
                } else {
                    diagnostics.push(OdcsDiagnostic {
                        path: format!("{path}.pattern"),
                        message: "`pattern` must be a string".to_owned(),
                    });
                }
            }
            "enum" => {
                if let Some(items) = v.as_seq() {
                    let vals = items
                        .iter()
                        .filter_map(YamlValue::scalar_to_string)
                        .collect::<Vec<_>>();
                    col.allowed_values = Some(vals);
                } else {
                    diagnostics.push(OdcsDiagnostic {
                        path: format!("{path}.enum"),
                        message: "`enum` must be a sequence".to_owned(),
                    });
                }
            }
            other => {
                diagnostics.push(OdcsDiagnostic {
                    path: format!("{path}.{other}"),
                    message: format!("unconsumed logicalTypeOptions key `{other}`"),
                });
            }
        }
    }

    Ok(())
}

fn translate_table_quality_rule(
    rule: &YamlValue,
    q_path: &str,
    contract: &mut Contract,
    diagnostics: &mut Vec<OdcsDiagnostic>,
) -> Result<()> {
    let Some(rule_map) = rule.as_map() else {
        return Err(LakeDiffError::InvalidContract(format!(
            "ODCS `{q_path}` must be a mapping"
        )));
    };
    warn_unconsumed_quality_keys(rule_map, q_path, diagnostics);

    let Some(metric) = rule.get("metric").and_then(YamlValue::as_str) else {
        diagnostics.push(OdcsDiagnostic {
            path: q_path.to_owned(),
            message: "quality rule has no `metric` (e.g. SQL/custom rule)".to_owned(),
        });
        return Ok(());
    };

    match metric {
        "rowCount" => {
            if let Some(unit) = rule.get("unit").and_then(YamlValue::as_str)
                && unit != "rows"
            {
                diagnostics.push(OdcsDiagnostic {
                    path: format!("{q_path}.unit"),
                    message: format!("rowCount with `unit: {unit}` is not supported"),
                });
            }
            if let Some(v) = rule.get("mustBeGreaterThan") {
                if let Some(n) = v.as_u64() {
                    contract.table.row_count_min = Some(n.saturating_add(1));
                } else {
                    diagnostics.push(OdcsDiagnostic {
                        path: format!("{q_path}.mustBeGreaterThan"),
                        message: "rowCount `mustBeGreaterThan` must be a non-negative integer"
                            .to_owned(),
                    });
                }
            }
            if let Some(v) = rule.get("mustBeGreaterThanOrEqual") {
                if let Some(n) = v.as_u64() {
                    contract.table.row_count_min = Some(n);
                } else {
                    diagnostics.push(OdcsDiagnostic {
                        path: format!("{q_path}.mustBeGreaterThanOrEqual"),
                        message:
                            "rowCount `mustBeGreaterThanOrEqual` must be a non-negative integer"
                                .to_owned(),
                    });
                }
            }
            if let Some(v) = rule.get("mustBeLessThan") {
                if let Some(n) = v.as_u64()
                    && n > 0
                {
                    contract.table.row_count_max = Some(n - 1);
                } else {
                    diagnostics.push(OdcsDiagnostic {
                        path: format!("{q_path}.mustBeLessThan"),
                        message: "rowCount `mustBeLessThan` must be a positive integer".to_owned(),
                    });
                }
            }
            if let Some(v) = rule.get("mustBeLessThanOrEqual") {
                if let Some(n) = v.as_u64() {
                    contract.table.row_count_max = Some(n);
                } else {
                    diagnostics.push(OdcsDiagnostic {
                        path: format!("{q_path}.mustBeLessThanOrEqual"),
                        message: "rowCount `mustBeLessThanOrEqual` must be a non-negative integer"
                            .to_owned(),
                    });
                }
            }
            if let Some(v) = rule.get("mustBeBetween") {
                if let Some(pair) = v.as_seq()
                    && pair.len() == 2
                    && let (Some(a), Some(b)) = (pair[0].as_u64(), pair[1].as_u64())
                {
                    contract.table.row_count_min = Some(a);
                    contract.table.row_count_max = Some(b);
                } else {
                    diagnostics.push(OdcsDiagnostic {
                        path: format!("{q_path}.mustBeBetween"),
                        message: "rowCount `mustBeBetween` must be a 2-element integer sequence"
                            .to_owned(),
                    });
                }
            }
            if let Some(v) = rule.get("mustBe") {
                if let Some(n) = v.as_u64() {
                    contract.table.row_count_min = Some(n);
                    contract.table.row_count_max = Some(n);
                } else {
                    diagnostics.push(OdcsDiagnostic {
                        path: format!("{q_path}.mustBe"),
                        message: "rowCount `mustBe` must be a non-negative integer".to_owned(),
                    });
                }
            }
            warn_unrepresentable_comparators(rule, q_path, diagnostics);
        }
        "duplicateValues" => {
            let is_zero_tol = rule
                .get("mustBe")
                .and_then(YamlValue::as_u64)
                .is_some_and(|n| n == 0)
                || rule
                    .get("mustBeLessThanOrEqual")
                    .and_then(YamlValue::as_u64)
                    .is_some_and(|n| n == 0);
            if !is_zero_tol {
                diagnostics.push(OdcsDiagnostic {
                    path: q_path.to_owned(),
                    message: "duplicateValues with non-zero tolerance is not supported".to_owned(),
                });
                return Ok(());
            }
            if let Some(props) = rule
                .get("arguments")
                .and_then(|a| a.get("properties"))
                .and_then(YamlValue::as_seq)
            {
                let cols: Vec<String> = props
                    .iter()
                    .filter_map(YamlValue::as_str)
                    .map(str::to_owned)
                    .collect();
                if !cols.is_empty() {
                    contract.table.composite_unique.push(cols);
                } else {
                    diagnostics.push(OdcsDiagnostic {
                        path: format!("{q_path}.arguments.properties"),
                        message: "duplicateValues `arguments.properties` must contain column names"
                            .to_owned(),
                    });
                }
            } else {
                diagnostics.push(OdcsDiagnostic {
                    path: q_path.to_owned(),
                    message: "duplicateValues requires `arguments.properties`".to_owned(),
                });
            }
        }
        other => {
            diagnostics.push(OdcsDiagnostic {
                path: format!("{q_path}.metric"),
                message: format!("unsupported table-level quality metric `{other}`"),
            });
        }
    }

    Ok(())
}

fn translate_column_quality_rule(
    rule: &YamlValue,
    q_path: &str,
    col: &mut ColumnContract,
    diagnostics: &mut Vec<OdcsDiagnostic>,
) -> Result<()> {
    let Some(rule_map) = rule.as_map() else {
        return Err(LakeDiffError::InvalidContract(format!(
            "ODCS `{q_path}` must be a mapping"
        )));
    };
    warn_unconsumed_quality_keys(rule_map, q_path, diagnostics);

    let Some(metric) = rule.get("metric").and_then(YamlValue::as_str) else {
        diagnostics.push(OdcsDiagnostic {
            path: q_path.to_owned(),
            message: "quality rule has no `metric` (e.g. SQL/custom rule)".to_owned(),
        });
        return Ok(());
    };

    match metric {
        "nullValues" => {
            warn_unrepresentable_comparators(rule, q_path, diagnostics);
            for key in [
                "mustBeGreaterThan",
                "mustBeGreaterThanOrEqual",
                "mustBeLessThan",
                "mustBeBetween",
            ] {
                if rule.get(key).is_some() {
                    diagnostics.push(OdcsDiagnostic {
                        path: format!("{q_path}.{key}"),
                        message: format!("nullValues comparator `{key}` is not supported"),
                    });
                }
            }
            let unit = rule.get("unit").and_then(YamlValue::as_str);
            let bound = rule
                .get("mustBe")
                .or_else(|| rule.get("mustBeLessThanOrEqual"))
                .and_then(YamlValue::as_f64);
            match (unit, bound) {
                (Some("percent"), Some(pct)) => {
                    col.max_null_rate = Some(pct / 100.0);
                }
                (Some("rows"), Some(0.0)) => {
                    col.not_null = true;
                }
                (Some("rows"), _) => {
                    diagnostics.push(OdcsDiagnostic {
                        path: q_path.to_owned(),
                        message:
                            "nullValues with `unit: rows` and non-zero tolerance is not supported"
                                .to_owned(),
                    });
                }
                (None, Some(0.0)) => {
                    col.not_null = true;
                }
                _ => {
                    diagnostics.push(OdcsDiagnostic {
                        path: q_path.to_owned(),
                        message: "unsupported nullValues unit or comparator".to_owned(),
                    });
                }
            }
        }
        "invalidValues" => {
            warn_unrepresentable_comparators(rule, q_path, diagnostics);
            if let Some(unit) = rule.get("unit").and_then(YamlValue::as_str)
                && unit != "rows"
            {
                diagnostics.push(OdcsDiagnostic {
                    path: format!("{q_path}.unit"),
                    message: format!("invalidValues with `unit: {unit}` is not supported"),
                });
            }
            for key in [
                "mustBeGreaterThan",
                "mustBeGreaterThanOrEqual",
                "mustBeLessThan",
                "mustBeBetween",
            ] {
                if rule.get(key).is_some() {
                    diagnostics.push(OdcsDiagnostic {
                        path: format!("{q_path}.{key}"),
                        message: format!("invalidValues comparator `{key}` is not supported"),
                    });
                }
            }
            let is_zero_tol = rule
                .get("mustBe")
                .and_then(YamlValue::as_f64)
                .is_some_and(|v| v == 0.0)
                || rule
                    .get("mustBeLessThanOrEqual")
                    .and_then(YamlValue::as_f64)
                    .is_some_and(|v| v == 0.0);
            if !is_zero_tol {
                diagnostics.push(OdcsDiagnostic {
                    path: q_path.to_owned(),
                    message: "invalidValues with non-zero tolerance is not supported".to_owned(),
                });
                return Ok(());
            }
            if let Some(valid_vals) = rule
                .get("arguments")
                .and_then(|a| a.get("validValues"))
                .and_then(YamlValue::as_seq)
            {
                let vals = valid_vals
                    .iter()
                    .filter_map(YamlValue::scalar_to_string)
                    .collect::<Vec<_>>();
                col.allowed_values = Some(vals);
            } else {
                diagnostics.push(OdcsDiagnostic {
                    path: q_path.to_owned(),
                    message: "invalidValues requires `arguments.validValues`".to_owned(),
                });
            }
        }
        other => {
            diagnostics.push(OdcsDiagnostic {
                path: format!("{q_path}.metric"),
                message: format!("unsupported column-level quality metric `{other}`"),
            });
        }
    }

    Ok(())
}

fn warn_unconsumed_quality_keys(
    rule_map: &[(String, YamlValue)],
    q_path: &str,
    diagnostics: &mut Vec<OdcsDiagnostic>,
) {
    for (k, _) in rule_map {
        if !QUALITY_DESCRIPTIVE_KEYS.contains(&k.as_str())
            && !matches!(
                k.as_str(),
                "metric"
                    | "unit"
                    | "arguments"
                    | "mustBe"
                    | "mustBeGreaterThan"
                    | "mustBeGreaterThanOrEqual"
                    | "mustBeLessThan"
                    | "mustBeLessThanOrEqual"
                    | "mustBeBetween"
                    | "mustNotBe"
                    | "mustNotBeBetween"
            )
        {
            diagnostics.push(OdcsDiagnostic {
                path: format!("{q_path}.{k}"),
                message: format!("unconsumed quality rule key `{k}`"),
            });
        }
    }
}

fn warn_unrepresentable_comparators(
    rule: &YamlValue,
    q_path: &str,
    diagnostics: &mut Vec<OdcsDiagnostic>,
) {
    for key in ["mustNotBe", "mustNotBeBetween"] {
        if rule.get(key).is_some() {
            diagnostics.push(OdcsDiagnostic {
                path: format!("{q_path}.{key}"),
                message: format!("quality comparator `{key}` cannot be represented in Contract"),
            });
        }
    }
}

#[cfg(test)]
#[cfg_attr(test, allow(clippy::unwrap_used))]
mod tests {
    use super::*;

    #[test]
    fn yaml_strict_booleans_and_scalars() {
        let yaml = r#"
b_true: true
b_false: false
s_yes: yes
s_no: no
s_on: on
s_off: off
n_int: -42
n_float: 3.25
s_null: null
s_tilde: ~
quoted: "line1\nline2"
single: 'it''s ok'
flow_list: [a, b, 10]
flow_map: {k: v, flag: true}
"#;
        let val = parse_yaml_str(yaml).unwrap();
        assert_eq!(val.get("b_true"), Some(&YamlValue::Bool(true)));
        assert_eq!(val.get("b_false"), Some(&YamlValue::Bool(false)));
        assert_eq!(val.get("s_yes"), Some(&YamlValue::Str("yes".to_owned())));
        assert_eq!(val.get("s_no"), Some(&YamlValue::Str("no".to_owned())));
        assert_eq!(val.get("s_on"), Some(&YamlValue::Str("on".to_owned())));
        assert_eq!(val.get("s_off"), Some(&YamlValue::Str("off".to_owned())));
        assert_eq!(val.get("n_int"), Some(&YamlValue::Int(-42)));
        assert_eq!(val.get("n_float"), Some(&YamlValue::Float(3.25)));
        assert_eq!(val.get("s_null"), Some(&YamlValue::Null));
        assert_eq!(val.get("s_tilde"), Some(&YamlValue::Null));
        assert_eq!(
            val.get("quoted"),
            Some(&YamlValue::Str("line1\nline2".to_owned()))
        );
        assert_eq!(
            val.get("single"),
            Some(&YamlValue::Str("it's ok".to_owned()))
        );
        assert_eq!(
            val.get("flow_list"),
            Some(&YamlValue::Seq(vec![
                YamlValue::Str("a".to_owned()),
                YamlValue::Str("b".to_owned()),
                YamlValue::Int(10),
            ]))
        );
        assert_eq!(
            val.get("flow_map").and_then(|m| m.get("flag")),
            Some(&YamlValue::Bool(true))
        );
    }

    #[test]
    fn yaml_rejects_duplicate_keys_and_multi_doc() {
        let dup = "a: 1\na: 2\n";
        assert!(matches!(
            parse_yaml_str(dup),
            Err(LakeDiffError::InvalidContract(_))
        ));

        let multi = "---\na: 1\n---\nb: 2\n";
        assert!(matches!(
            parse_yaml_str(multi),
            Err(LakeDiffError::InvalidContract(_))
        ));

        let leading_single = "---\na: 1\n...\n";
        let v = parse_yaml_str(leading_single).unwrap();
        assert_eq!(v.get("a"), Some(&YamlValue::Int(1)));
    }

    #[test]
    fn odcs_multi_object_selection_and_translation() {
        let yaml = r#"
apiVersion: v3.2.0
kind: DataContract
name: MultiObj
version: 1.0.0
schema:
  - name: users
    physicalName: users_tbl
    properties:
      - name: user_id
        required: true
        unique: true
  - name: orders
    physicalName: orders_tbl
    quality:
      - metric: rowCount
        mustBeGreaterThan: 0
      - metric: duplicateValues
        arguments:
          properties: [tenant_id, order_id]
        mustBe: 0
    properties:
      - name: tenant
        physicalName: tenant_id
        primaryKey: true
        primaryKeyPosition: 1
      - name: order
        physicalName: order_id
        primaryKey: true
        primaryKeyPosition: 2
      - name: amount
        logicalTypeOptions:
          minimum: 0
          exclusiveMinimum: true
          maximum: 1000
      - name: discount
        logicalTypeOptions:
          exclusiveMinimum: 0.0
          exclusiveMaximum: 100.0
      - name: status
        logicalTypeOptions:
          pattern: "^(open|closed)$"
        quality:
          - metric: nullValues
            unit: percent
            mustBe: 2.5
          - metric: invalidValues
            arguments:
              validValues: [open, closed]
            mustBe: 0
      - name: email
        quality:
          - metric: nullValues
            unit: rows
            mustBe: 0
"#;
        assert!(matches!(
            parse_odcs_yaml_str(yaml, None),
            Err(LakeDiffError::InvalidContract(_))
        ));
        assert!(matches!(
            parse_odcs_yaml_str(yaml, Some("missing")),
            Err(LakeDiffError::InvalidContract(_))
        ));

        let (contract, diags) = parse_odcs_yaml_str(yaml, Some("orders_tbl")).unwrap();
        assert!(diags.is_empty(), "unexpected diagnostics: {diags:?}");
        assert_eq!(contract.table.row_count_min, Some(1));
        assert_eq!(
            contract.table.composite_unique,
            vec![
                vec!["tenant_id".to_owned(), "order_id".to_owned()],
                vec!["tenant_id".to_owned(), "order_id".to_owned()],
            ]
        );
        assert_eq!(contract.columns["amount"].min, None);
        assert_eq!(
            contract.columns["amount"].exclusive_min,
            Some(NumericBound::Int(0))
        );
        assert_eq!(
            contract.columns["amount"].max,
            Some(NumericBound::Int(1000))
        );
        assert_eq!(
            contract.columns["discount"].exclusive_min,
            Some(NumericBound::Int(0))
        );
        assert_eq!(
            contract.columns["discount"].exclusive_max,
            Some(NumericBound::Int(100))
        );
        assert_eq!(contract.columns["status"].max_null_rate, Some(0.025));
        assert_eq!(
            contract.columns["status"].allowed_values,
            Some(vec!["open".to_owned(), "closed".to_owned()])
        );
        assert_eq!(
            contract.columns["status"].regex.as_deref(),
            Some("^(open|closed)$")
        );
        assert!(contract.columns["email"].not_null);
    }

    #[test]
    fn odcs_emits_loud_diagnostics_for_unconsumed_and_unrepresentable() {
        let yaml = r#"
apiVersion: v3.2.0
kind: DataContract
unknownTop: 123
schema:
  - name: events
    quality:
      - metric: rowCount
        mustNotBe: 0
      - metric: missingValues
        mustBe: 0
      - type: sql
        query: "SELECT count(*) FROM events"
    properties:
      - name: id
        primaryKey: true
        mysteryProp: true
        quality:
          - metric: nullValues
            unit: rows
            mustBe: 5
"#;
        let (contract, diags) = parse_odcs_yaml_str(yaml, None).unwrap();
        assert!(contract.columns["id"].unique);
        assert!(diags.iter().any(|d| d.path == "unknownTop"));
        assert!(diags.iter().any(|d| d.path.contains("mustNotBe")));
        assert!(diags.iter().any(|d| d.message.contains("missingValues")));
        assert!(diags.iter().any(|d| d.path.contains("mysteryProp")));
        assert!(diags.iter().any(|d| d.message.contains("non-zero")));
    }

    #[test]
    fn odcs_yaml12_hardening_alias_bomb_booleans_flow_and_bounds() {
        let mut bomb = String::from("a0: &a0 [1, 2]\n");
        for i in 1..=25 {
            bomb.push_str(&format!("a{i}: &a{i} [*a{}, *a{}]\n", i - 1, i - 1));
        }
        let err = parse_odcs_yaml_str(&bomb, None).unwrap_err();
        assert!(err.to_string().contains("budget"), "unexpected err: {err}");

        let yaml = r#"%YAML 1.2
---
apiVersion: v3.2.0
kind: DataContract
schema:
  - { name: orders, properties: [
      { name: id, required: True, unique: TRUE },
      { name: score, logicalTypeOptions: { minimum: 10, exclusiveMinimum: 5 },
        quality: [{ metric: nullValues, mustBeGreaterThan: 1 }] }
    ] }
  - name: notes
    properties:
      - name: code
        logicalTypeOptions:
          pattern: |-
            ^a #b$
            ---
"#;
        let (contract, diags) = parse_odcs_yaml_str(yaml, Some("orders")).unwrap();
        assert!(contract.columns["id"].not_null);
        assert!(contract.columns["id"].unique);
        assert_eq!(contract.columns["score"].min, Some(NumericBound::Int(10)));
        assert_eq!(contract.columns["score"].exclusive_min, None);
        assert!(diags.iter().any(|d| d.path.contains("mustBeGreaterThan")));

        let (notes_c, _) = parse_odcs_yaml_str(yaml, Some("notes")).unwrap();
        assert_eq!(
            notes_c.columns["code"].regex.as_deref(),
            Some("^a #b$\n---")
        );
    }
}
