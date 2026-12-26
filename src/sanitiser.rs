//! Deterministic reversible sanitisation vault for privacy-preserving RAG.
//!
//! Unlike one-way redaction (`[REDACTED]`), consistent pseudonymisation maps identical
//! sensitive values across the query and every retrieved chunk to the same placeholder
//! token (e.g. `[[EMAIL_1]]`, `[[IBAN_1]]`, `[[AHV_1]]`). That allows a frontier LLM
//! to correlate entities accurately without ever receiving raw PII or credentials,
//! while allowing authorised local callers to optionally re-hydrate the final answer.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum SanitisationMode {
    /// No sanitisation (strictly disallowed for frontier providers by default policy).
    Off,
    /// Consistent reversible placeholders (`[[IBAN_1]]`, `[[EMAIL_1]]`).
    Pseudonymise,
    /// Irreversible type-only masks (`[REDACTED_IBAN]`, `[REDACTED_EMAIL]`).
    Redact,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct VaultStats {
    pub total_replacements: usize,
    pub unique_entities: usize,
    pub counts_by_kind: BTreeMap<String, usize>,
}

/// Request-scoped reversible mapping from sensitive values to safe placeholder tokens.
///
/// Intentionally does not implement `Serialize` so raw secrets are never accidentally
/// dumped into audit logs or HTTP responses.
#[derive(Debug, Clone)]
pub struct SanitisationVault {
    mode: SanitisationMode,
    custom_terms: Vec<String>,
    forward: HashMap<String, String>,
    reverse: HashMap<String, String>,
    kind_counters: HashMap<&'static str, usize>,
    counts_by_kind: BTreeMap<String, usize>,
    total_replacements: usize,
}

impl SanitisationVault {
    pub fn new(mode: SanitisationMode, custom_terms: Vec<String>) -> Self {
        let mut cleaned_terms: Vec<String> = custom_terms
            .into_iter()
            .map(|t| t.trim().to_string())
            .filter(|t| t.len() >= 2)
            .collect();
        // Match longer phrases first (e.g. "Project Helvetia" before "Helvetia").
        cleaned_terms.sort_by_key(|b| std::cmp::Reverse(b.len()));
        cleaned_terms.dedup_by(|a, b| a.eq_ignore_ascii_case(b));

        Self {
            mode,
            custom_terms: cleaned_terms,
            forward: HashMap::new(),
            reverse: HashMap::new(),
            kind_counters: HashMap::new(),
            counts_by_kind: BTreeMap::new(),
            total_replacements: 0,
        }
    }

    pub fn mode(&self) -> SanitisationMode {
        self.mode
    }

    /// Sanitises `input`, updating the consistent token table across calls.
    pub fn sanitise(&mut self, input: &str) -> String {
        if self.mode == SanitisationMode::Off || input.is_empty() {
            return input.to_string();
        }

        let mut text = input.to_string();
        text = self.replace_secrets(&text);
        text = self.replace_swiss_ahv(&text);
        text = self.replace_ibans(&text);
        text = self.replace_emails(&text);
        text = self.replace_cards(&text);
        text = self.replace_phones(&text);
        text = self.replace_custom_terms(&text);
        text
    }

    /// Re-hydrates consistent placeholder tokens back to their original local values.
    /// No-op in `Redact` or `Off` modes.
    pub fn rehydrate(&self, text: &str) -> String {
        if self.mode != SanitisationMode::Pseudonymise || self.reverse.is_empty() {
            return text.to_string();
        }
        let mut out = text.to_string();
        // Sort longest tokens first to avoid partial prefix replacement (e.g. _1 vs _10).
        let mut pairs: Vec<(&String, &String)> = self.reverse.iter().collect();
        pairs.sort_by_key(|b| std::cmp::Reverse(b.0.len()));
        for (token, original) in pairs {
            out = out.replace(token, original);
        }
        out
    }

    /// Defence-in-depth egress check verifying no raw vaulted secret appears in `outbound`.
    pub fn verify_clean_for_egress(&self, outbound: &str) -> Result<(), Vec<String>> {
        let mut leaked_kinds = Vec::new();
        for (original, token) in &self.forward {
            if !original.is_empty() && outbound.contains(original.as_str()) {
                leaked_kinds.push(token.clone());
            }
        }
        if leaked_kinds.is_empty() {
            Ok(())
        } else {
            Err(leaked_kinds)
        }
    }

    pub fn stats(&self) -> VaultStats {
        VaultStats {
            total_replacements: self.total_replacements,
            unique_entities: self.forward.len(),
            counts_by_kind: self.counts_by_kind.clone(),
        }
    }

    /// Returns safe placeholder tokens (never raw values) for inspection in audit/UI panels.
    pub fn issued_tokens(&self) -> Vec<String> {
        let mut tokens: Vec<String> = self.reverse.keys().cloned().collect();
        tokens.sort();
        tokens
    }

    fn token_for(&mut self, kind: &'static str, prefix: &'static str, original: &str) -> String {
        self.total_replacements += 1;
        *self.counts_by_kind.entry(kind.to_string()).or_insert(0) += 1;

        if self.mode == SanitisationMode::Redact {
            return format!("[REDACTED_{prefix}]");
        }

        // Normalise key so spaced IBANs and case-insensitive emails share one consistent token.
        let key = normalise_key(kind, original);
        if let Some(existing) = self.forward.get(&key) {
            return existing.clone();
        }

        let next = self.kind_counters.entry(kind).or_insert(0);
        *next += 1;
        let token = format!("[[{prefix}_{next}]]");
        self.forward.insert(key, token.clone());
        self.forward.insert(original.to_string(), token.clone());
        self.reverse.insert(token.clone(), original.to_string());
        token
    }

    fn replace_secrets(&mut self, input: &str) -> String {
        let mut out = String::with_capacity(input.len());
        let mut start = 0;
        let is_tok = |c: char| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.');

        for (pos, ch) in input.char_indices() {
            if !is_tok(ch) {
                self.flush_secret_token(&input[start..pos], &mut out);
                out.push(ch);
                start = pos + ch.len_utf8();
            }
        }
        self.flush_secret_token(&input[start..], &mut out);
        out
    }

    fn flush_secret_token(&mut self, token: &str, out: &mut String) {
        let trimmed = token.trim_end_matches('.');
        let trailing = &token[trimmed.len()..];
        if looks_like_secret(trimmed) {
            let placeholder = self.token_for("secret", "SECRET", trimmed);
            out.push_str(&placeholder);
            out.push_str(trailing);
        } else {
            out.push_str(token);
        }
    }

    fn replace_swiss_ahv(&mut self, input: &str) -> String {
        let bytes = input.as_bytes();
        let mut out = String::with_capacity(input.len());
        let mut i = 0;

        while i < bytes.len() {
            if i + 16 <= bytes.len()
                && input.is_char_boundary(i)
                && input.is_char_boundary(i + 16)
                && bytes[i..].starts_with(b"756.")
            {
                let slice = &input[i..i + 16];
                let shape_ok = bytes[i + 3] == b'.'
                    && bytes[i + 8] == b'.'
                    && bytes[i + 13] == b'.'
                    && [0, 1, 2, 4, 5, 6, 7, 9, 10, 11, 12, 14, 15]
                        .iter()
                        .all(|off| bytes[i + off].is_ascii_digit());
                let prev_ok = i == 0 || !bytes[i - 1].is_ascii_alphanumeric();
                let next_ok = i + 16 == bytes.len() || !bytes[i + 16].is_ascii_alphanumeric();
                if shape_ok && prev_ok && next_ok && is_valid_swiss_ahv(slice) {
                    let placeholder = self.token_for("swiss_ahv", "AHV", slice);
                    out.push_str(&placeholder);
                    i += 16;
                    continue;
                }
            }
            let ch = input[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
        out
    }

    fn replace_ibans(&mut self, input: &str) -> String {
        let chars: Vec<(usize, char)> = input.char_indices().collect();
        let mut out = String::with_capacity(input.len());
        let mut idx = 0;

        while idx < chars.len() {
            let (byte_pos, ch) = chars[idx];
            let prev_ok = idx == 0 || !chars[idx - 1].1.is_ascii_alphanumeric();

            if prev_ok
                && ch.is_ascii_uppercase()
                && idx + 4 < chars.len()
                && chars[idx + 1].1.is_ascii_uppercase()
                && chars[idx + 2].1.is_ascii_digit()
                && chars[idx + 3].1.is_ascii_digit()
            {
                let is_iban_char = |c: char| c.is_ascii_uppercase() || c.is_ascii_digit();
                let mut end = idx + 4;
                let mut compact_len = 4;
                let mut last_valid_end: Option<usize> = None;

                while end < chars.len() && compact_len <= 34 {
                    let c = chars[end].1;
                    if is_iban_char(c) {
                        compact_len += 1;
                        end += 1;
                        if compact_len >= 15 {
                            let next_ok =
                                end == chars.len() || !chars[end].1.is_ascii_alphanumeric();
                            if next_ok {
                                let end_byte = if end < chars.len() {
                                    chars[end].0
                                } else {
                                    input.len()
                                };
                                if is_valid_iban(&input[byte_pos..end_byte]) {
                                    last_valid_end = Some(end);
                                }
                            }
                        }
                    } else if c == ' ' && end + 1 < chars.len() && is_iban_char(chars[end + 1].1) {
                        let mut look = end + 1;
                        let mut group = 0;
                        while look < chars.len() && is_iban_char(chars[look].1) && group < 5 {
                            look += 1;
                            group += 1;
                        }
                        let group_bounded =
                            look == chars.len() || !chars[look].1.is_ascii_alphanumeric();
                        if group > 0 && group <= 4 && group_bounded && compact_len + group <= 34 {
                            end += 1;
                        } else {
                            break;
                        }
                    } else {
                        break;
                    }
                }

                if let Some(valid_end) = last_valid_end {
                    let end_byte = if valid_end < chars.len() {
                        chars[valid_end].0
                    } else {
                        input.len()
                    };
                    let candidate = &input[byte_pos..end_byte];
                    let placeholder = self.token_for("iban", "IBAN", candidate);
                    out.push_str(&placeholder);
                    idx = valid_end;
                    continue;
                }
            }
            out.push(ch);
            idx += 1;
        }
        out
    }

    fn replace_emails(&mut self, input: &str) -> String {
        let mut out = String::with_capacity(input.len());
        let mut start = 0;
        let is_email_char = |c: char| c.is_ascii_alphanumeric() || "._%+-@".contains(c);

        for (pos, ch) in input.char_indices() {
            if !is_email_char(ch) {
                self.flush_email_token(&input[start..pos], &mut out);
                out.push(ch);
                start = pos + ch.len_utf8();
            }
        }
        self.flush_email_token(&input[start..], &mut out);
        out
    }

    fn flush_email_token(&mut self, token: &str, out: &mut String) {
        let trimmed = token.trim_end_matches('.');
        let trailing = &token[trimmed.len()..];
        if looks_like_email(trimmed) {
            let placeholder = self.token_for("email", "EMAIL", trimmed);
            out.push_str(&placeholder);
            out.push_str(trailing);
        } else {
            out.push_str(token);
        }
    }

    fn replace_cards(&mut self, input: &str) -> String {
        let chars: Vec<(usize, char)> = input.char_indices().collect();
        let mut out = String::with_capacity(input.len());
        let mut idx = 0;

        while idx < chars.len() {
            let (byte_pos, ch) = chars[idx];
            let prev_ok = idx == 0 || !chars[idx - 1].1.is_ascii_alphanumeric();
            if prev_ok && ch.is_ascii_digit() {
                let mut end = idx;
                let mut digits = 0;
                while end < chars.len() && digits <= 19 {
                    let c = chars[end].1;
                    if c.is_ascii_digit() {
                        digits += 1;
                        end += 1;
                    } else if (c == ' ' || c == '-')
                        && end + 1 < chars.len()
                        && chars[end + 1].1.is_ascii_digit()
                    {
                        end += 1;
                    } else {
                        break;
                    }
                }
                let next_ok = end == chars.len() || !chars[end].1.is_ascii_alphanumeric();
                if next_ok && (13..=19).contains(&digits) {
                    let end_byte = if end < chars.len() {
                        chars[end].0
                    } else {
                        input.len()
                    };
                    let candidate = &input[byte_pos..end_byte];
                    if is_valid_luhn(candidate) {
                        let placeholder = self.token_for("payment_card", "CARD", candidate);
                        out.push_str(&placeholder);
                        idx = end;
                        continue;
                    }
                }
            }
            out.push(ch);
            idx += 1;
        }
        out
    }

    fn replace_phones(&mut self, input: &str) -> String {
        let chars: Vec<(usize, char)> = input.char_indices().collect();
        let mut out = String::with_capacity(input.len());
        let mut idx = 0;

        while idx < chars.len() {
            let (byte_pos, ch) = chars[idx];
            let prev_ok = idx == 0 || !chars[idx - 1].1.is_ascii_alphanumeric();
            if prev_ok && ch == '+' && idx + 1 < chars.len() && chars[idx + 1].1.is_ascii_digit() {
                let mut end = idx + 1;
                let mut digits = 0;
                while end < chars.len() {
                    let c = chars[end].1;
                    if c.is_ascii_digit() {
                        digits += 1;
                        end += 1;
                    } else if (c == ' ' || c == '-')
                        && end + 1 < chars.len()
                        && chars[end + 1].1.is_ascii_digit()
                    {
                        end += 1;
                    } else {
                        break;
                    }
                }
                if (9..=15).contains(&digits) {
                    let end_byte = if end < chars.len() {
                        chars[end].0
                    } else {
                        input.len()
                    };
                    let candidate = &input[byte_pos..end_byte];
                    let placeholder = self.token_for("phone", "PHONE", candidate);
                    out.push_str(&placeholder);
                    idx = end;
                    continue;
                }
            }
            out.push(ch);
            idx += 1;
        }
        out
    }

    fn replace_custom_terms(&mut self, input: &str) -> String {
        if self.custom_terms.is_empty() {
            return input.to_string();
        }
        let terms = self.custom_terms.clone();
        let mut current = input.to_string();

        for term in terms {
            let term_lower = term.to_ascii_lowercase();
            let mut out = String::with_capacity(current.len());
            let mut search_pos = 0;
            let current_lower = current.to_ascii_lowercase();

            while search_pos < current.len() {
                if let Some(rel) = current_lower[search_pos..].find(&term_lower) {
                    let abs = search_pos + rel;
                    let end = abs + term.len();
                    let prev_ok = abs == 0
                        || !current[..abs]
                            .chars()
                            .next_back()
                            .map(|c| c.is_alphanumeric())
                            .unwrap_or(false);
                    let next_ok = end >= current.len()
                        || !current[end..]
                            .chars()
                            .next()
                            .map(|c| c.is_alphanumeric())
                            .unwrap_or(false);

                    out.push_str(&current[search_pos..abs]);
                    if prev_ok
                        && next_ok
                        && current.is_char_boundary(abs)
                        && current.is_char_boundary(end)
                    {
                        let matched = &current[abs..end];
                        let placeholder = self.token_for("custom_term", "TERM", matched);
                        out.push_str(&placeholder);
                    } else {
                        out.push_str(&current[abs..end]);
                    }
                    search_pos = end;
                } else {
                    out.push_str(&current[search_pos..]);
                    break;
                }
            }
            current = out;
        }

        current
    }
}

fn normalise_key(kind: &str, value: &str) -> String {
    match kind {
        "iban" | "payment_card" | "phone" | "swiss_ahv" => value
            .chars()
            .filter(|c| c.is_ascii_alphanumeric())
            .map(|c| c.to_ascii_uppercase())
            .collect(),
        "email" | "custom_term" => value.to_ascii_lowercase(),
        _ => value.to_string(),
    }
}

/// Validates an IBAN using ISO 7064 mod-97.
pub fn is_valid_iban(raw: &str) -> bool {
    let cleaned: String = raw
        .chars()
        .filter(|c| !c.is_whitespace() && *c != '-')
        .map(|c| c.to_ascii_uppercase())
        .collect();
    if !(15..=34).contains(&cleaned.len()) {
        return false;
    }
    let bytes = cleaned.as_bytes();
    if !bytes[0].is_ascii_uppercase()
        || !bytes[1].is_ascii_uppercase()
        || !bytes[2].is_ascii_digit()
        || !bytes[3].is_ascii_digit()
        || !bytes[4..].iter().all(|b| b.is_ascii_alphanumeric())
    {
        return false;
    }

    let mut rem: u32 = 0;
    for &b in bytes[4..].iter().chain(bytes[..4].iter()) {
        if b.is_ascii_digit() {
            rem = (rem * 10 + (b - b'0') as u32) % 97;
        } else {
            let val = (b - b'A' + 10) as u32;
            rem = (rem * 100 + val) % 97;
        }
    }
    rem == 1
}

/// Validates a Swiss 13-digit AHV/AVS number (`756.XXXX.XXXX.XX`) via EAN-13 check digit.
pub fn is_valid_swiss_ahv(raw: &str) -> bool {
    let digits: Vec<u32> = raw
        .chars()
        .filter(|c| c.is_ascii_digit())
        .map(|c| (c as u8 - b'0') as u32)
        .collect();
    if digits.len() != 13 || digits[0..3] != [7, 5, 6] {
        return false;
    }
    let sum: u32 = digits[..12]
        .iter()
        .enumerate()
        .map(|(idx, d)| if idx % 2 == 0 { *d } else { d * 3 })
        .sum();
    let expected = (10 - (sum % 10)) % 10;
    digits[12] == expected
}

/// Validates a payment card number via the Luhn mod-10 checksum.
pub fn is_valid_luhn(raw: &str) -> bool {
    let digits: Vec<u32> = raw
        .chars()
        .filter(|c| c.is_ascii_digit())
        .map(|c| (c as u8 - b'0') as u32)
        .collect();
    if !(13..=19).contains(&digits.len()) {
        return false;
    }
    let sum: u32 = digits
        .iter()
        .rev()
        .enumerate()
        .map(|(i, &d)| {
            if i % 2 == 1 {
                let doubled = d * 2;
                if doubled > 9 {
                    doubled - 9
                } else {
                    doubled
                }
            } else {
                d
            }
        })
        .sum();
    sum.is_multiple_of(10)
}

fn looks_like_email(tok: &str) -> bool {
    let mut parts = tok.split('@');
    let (Some(local), Some(domain), None) = (parts.next(), parts.next(), parts.next()) else {
        return false;
    };
    !local.is_empty()
        && !domain.is_empty()
        && domain.contains('.')
        && !domain.starts_with('.')
        && !domain.ends_with('.')
        && domain
            .rsplit('.')
            .next()
            .map(|tld| tld.len() >= 2)
            .unwrap_or(false)
}

fn looks_like_secret(tok: &str) -> bool {
    if tok.len() < 16 {
        return false;
    }
    if tok.starts_with("sk-")
        || tok.starts_with("ghp_")
        || tok.starts_with("gho_")
        || tok.starts_with("github_pat_")
        || tok.starts_with("AIza")
        || tok.starts_with("AKIA")
    {
        return true;
    }
    // JWT shape: header.payload.signature starting with eyJ
    if tok.starts_with("eyJ") && tok.matches('.').count() == 2 && tok.len() >= 30 {
        return true;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pseudonymises_consistently_across_documents_and_rehydrates_locally() {
        let mut vault = SanitisationVault::new(
            SanitisationMode::Pseudonymise,
            vec!["Project Helvetia".to_string()],
        );

        let doc1 = vault.sanitise(
            "Contact anna.meier@helvetia-example.ch regarding Project Helvetia account CH93 0076 2011 6238 5295 7 and AHV 756.9217.0769.85.",
        );
        let doc2 = vault.sanitise(
            "Follow-up: ANNA.MEIER@helvetia-example.ch confirmed CH9300762011623852957 for project helvetia with token sk-proj-9f8e7d6c5b4a32109876543210abcdef.",
        );

        assert!(doc1.contains("[[EMAIL_1]]"));
        assert!(
            doc2.contains("[[EMAIL_1]]"),
            "email must share consistent token: {doc2}"
        );
        assert!(doc1.contains("[[IBAN_1]]"));
        assert!(
            doc2.contains("[[IBAN_1]]"),
            "spaced and compact IBAN must share token: {doc2}"
        );
        assert!(doc1.contains("[[AHV_1]]"));
        assert!(doc1.contains("[[TERM_1]]"));
        assert!(doc2.contains("[[TERM_1]]"));
        assert!(doc2.contains("[[SECRET_1]]"));

        assert!(vault
            .verify_clean_for_egress(&format!("{doc1}\n{doc2}"))
            .is_ok());

        let llm_reply = "Ask [[EMAIL_1]] to reconcile [[IBAN_1]] for [[TERM_1]].";
        let restored = vault.rehydrate(llm_reply);
        assert!(restored.contains("anna.meier@helvetia-example.ch"));
        assert!(restored.contains("CH93 0076 2011 6238 5295 7"));
        assert!(restored.contains("Project Helvetia"));
    }

    #[test]
    fn validates_luhn_and_ignores_invalid_checksums() {
        let mut vault = SanitisationVault::new(SanitisationMode::Pseudonymise, vec![]);
        let text = "Bad IBAN CH93 0076 2011 6238 5295 8, bad AHV 756.9217.0769.84, order 10004921.";
        let out = vault.sanitise(text);
        assert_eq!(out, text);
        assert_eq!(vault.stats().total_replacements, 0);
    }
}
