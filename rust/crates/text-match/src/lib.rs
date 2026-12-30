use std::collections::HashSet;
use std::sync::OnceLock;

use rapidfuzz::distance::indel;
use regex::Regex;

pub const STOPWORDS: &[&str] = &[
    "a", "an", "and", "are", "be", "but", "do", "dont", "for", "go", "got", "have", "he", "her",
    "him", "i", "im", "in", "is", "it", "its", "just", "know", "like", "me", "my", "no", "not",
    "of", "oh", "ok", "okay", "on", "or", "really", "right", "she", "so", "that", "thats", "the",
    "then", "there", "they", "this", "to", "um", "uh", "was", "we", "well", "what", "with",
    "yeah", "yes", "you", "your", "youre",
];

pub const GENERIC_SPEAKER_ROLES: &[&str] = &[
    "big brother",
    "bb",
    "narrator",
    "announcer",
    "audience",
    "housemates",
    "housemate",
    "all",
    "others",
    "man",
    "woman",
    "unknown",
];

pub const COMMON_NON_NAME_WORDS: &[&str] = &[
    "heat", "health", "healthy", "aussie", "aussies", "marsh",
];

const ONE_PRONOUN_PREFIXES: &[&str] = &[
    "no", "some", "any", "every", "that", "this", "the", "which", "another", "each", "either",
    "neither", "only", "someone", "anyone", "everyone",
];

pub fn is_stopword(word: &str) -> bool {
    STOPWORDS.contains(&word)
}

pub fn is_generic_speaker_role(role: &str) -> bool {
    GENERIC_SPEAKER_ROLES.contains(&role)
}

pub fn is_common_non_name(word: &str) -> bool {
    COMMON_NON_NAME_WORDS.contains(&word)
}

pub fn canonical_spelling(word: &str) -> &str {
    match word {
        "centimetre" => "centimeter",
        "centimetres" => "centimeters",
        "metre" => "meter",
        "metres" => "meters",
        "kilometre" => "kilometer",
        "kilometres" => "kilometers",
        "colour" => "color",
        "colours" => "colors",
        "coloured" => "colored",
        "favourite" => "favorite",
        "favourites" => "favorites",
        "behaviour" => "behavior",
        "behaviours" => "behaviors",
        "rumour" => "rumor",
        "rumours" => "rumors",
        "humour" => "humor",
        "honour" => "honor",
        "neighbour" => "neighbor",
        "neighbours" => "neighbors",
        "centre" => "center",
        "centres" => "centers",
        "theatre" => "theater",
        "realise" => "realize",
        "realised" => "realized",
        "realising" => "realizing",
        "apologise" => "apologize",
        "apologised" => "apologized",
        "apologising" => "apologizing",
        "organise" => "organize",
        "organised" => "organized",
        "recognise" => "recognize",
        "recognised" => "recognized",
        "travelling" => "traveling",
        "cancelled" => "canceled",
        "defence" => "defense",
        "offence" => "offense",
        "practise" => "practice",
        "licence" => "license",
        _ => word,
    }
}

fn number_word_value(word: &str) -> Option<u64> {
    Some(match word {
        "zero" => 0,
        "one" | "first" => 1,
        "two" | "second" => 2,
        "three" | "third" => 3,
        "four" | "fourth" => 4,
        "five" | "fifth" => 5,
        "six" | "sixth" => 6,
        "seven" | "seventh" => 7,
        "eight" | "eighth" => 8,
        "nine" | "ninth" => 9,
        "ten" | "tenth" => 10,
        "eleven" => 11,
        "twelve" => 12,
        "thirteen" => 13,
        "fourteen" => 14,
        "fifteen" => 15,
        "sixteen" => 16,
        "seventeen" => 17,
        "eighteen" => 18,
        "nineteen" => 19,
        "twenty" => 20,
        "thirty" => 30,
        "forty" => 40,
        "fifty" => 50,
        "sixty" => 60,
        "seventy" => 70,
        "eighty" => 80,
        "ninety" => 90,
        _ => return None,
    })
}

fn is_tens_word(word: &str) -> bool {
    matches!(
        word,
        "twenty" | "thirty" | "forty" | "fifty" | "sixty" | "seventy" | "eighty" | "ninety"
    )
}

fn is_ones_word(word: &str) -> bool {
    matches!(
        word,
        "one" | "two" | "three" | "four" | "five" | "six" | "seven" | "eight" | "nine"
    )
}

fn multiplier_value(word: &str) -> Option<u64> {
    Some(match word {
        "hundred" => 100,
        "thousand" => 1_000,
        "million" => 1_000_000,
        _ => return None,
    })
}

fn tag_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"<[^>]+>|\{[^}]+\}|\[[^\]]+\]").unwrap())
}

fn punct_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"[^\w\s]").unwrap())
}

fn spaced_thousands_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\b(\d{1,3}(?:\s+\d{3})+)\b").unwrap())
}

fn k_suffix_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\b(\d+)k\b").unwrap())
}

fn num_alpha_split_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\b(\d+)([a-z])").unwrap())
}

/// Strips HTML/ASS/speaker tags, apostrophes, and punctuation, then canonicalizes AU/US spellings.
pub fn normalize_text(text: &str) -> String {
    let no_tags = tag_re().replace_all(text, " ");
    let lowered: String = no_tags
        .to_lowercase()
        .chars()
        .filter(|&c| c != '\'' && c != '\u{2019}')
        .collect();
    let no_punct = punct_re().replace_all(&lowered, " ");
    no_punct
        .split_whitespace()
        .map(canonical_spelling)
        .collect::<Vec<_>>()
        .join(" ")
}

/// Extracts canonical integer quantities so '30 centimeters' vs 'five centimetres'
/// resolves to {30} vs {5}, while '50 000' vs '50,000' resolves to {50000}.
pub fn extract_numbers(norm_text: &str) -> HashSet<u64> {
    let collapsed = spaced_thousands_re().replace_all(norm_text, |caps: &regex::Captures<'_>| {
        caps[1].replace(' ', "")
    });
    let collapsed = k_suffix_re().replace_all(&collapsed, |caps: &regex::Captures<'_>| {
        caps[1]
            .parse::<u64>()
            .map_or_else(|_| caps[0].to_string(), |v| v.saturating_mul(1000).to_string())
    });
    let collapsed = num_alpha_split_re().replace_all(&collapsed, "$1 $2");
    let toks: Vec<&str> = collapsed.split_whitespace().collect();
    let mut nums = HashSet::new();
    let mut i = 0;
    let n = toks.len();

    while i < n {
        let tok = toks[i];
        if tok.chars().all(|c| c.is_ascii_digit())
            && let Ok(mut val) = tok.parse::<u64>()
        {
            if i + 1 < n
                && let Some(mult) = multiplier_value(toks[i + 1])
            {
                val = val.saturating_mul(mult);
                i += 1;
            }
            nums.insert(val);
            i += 1;
            continue;
        }

        if let Some(mut val) = number_word_value(tok) {
            if tok == "one" && i > 0 && ONE_PRONOUN_PREFIXES.contains(&toks[i - 1]) {
                i += 1;
                continue;
            }
            if is_tens_word(tok)
                && i + 1 < n
                && is_ones_word(toks[i + 1])
                && let Some(ones) = number_word_value(toks[i + 1])
            {
                val += ones;
                i += 1;
            }
            if i + 1 < n
                && let Some(mult) = multiplier_value(toks[i + 1])
            {
                val = val.saturating_mul(mult);
                i += 1;
                if mult == 100 && i + 1 < n {
                    let mut j = i + 1;
                    if toks[j] == "and" && j + 1 < n {
                        j += 1;
                    }
                    if let Some(rem) = number_word_value(toks[j]) {
                        val += rem;
                        i = j;
                        if is_tens_word(toks[j])
                            && i + 1 < n
                            && is_ones_word(toks[i + 1])
                            && let Some(ones) = number_word_value(toks[i + 1])
                        {
                            val += ones;
                            i += 1;
                        }
                    }
                }
            }
            nums.insert(val);
            i += 1;
            continue;
        }

        i += 1;
    }

    nums
}

pub fn has_number_conflict(norm_a: &str, norm_b: &str) -> bool {
    let na = extract_numbers(norm_a);
    let nb = extract_numbers(norm_b);
    !na.is_empty() && !nb.is_empty() && na.is_disjoint(&nb)
}

fn edit_dist_le2(a: &str, b: &str) -> bool {
    let ac: Vec<char> = a.chars().collect();
    let bc: Vec<char> = b.chars().collect();
    if ac.len().abs_diff(bc.len()) > 2 {
        return false;
    }
    let mut prev: Vec<usize> = (0..=bc.len()).collect();
    let mut curr = vec![0; bc.len() + 1];
    for (i, &ca) in ac.iter().enumerate() {
        curr[0] = i + 1;
        for (j, &cb) in bc.iter().enumerate() {
            let cost = usize::from(ca != cb);
            curr[j + 1] = (prev[j + 1] + 1)
                .min(curr[j] + 1)
                .min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[bc.len()] <= 2
}

/// Whisper-tolerant housemate name matching (e.g. Tahlia/Talia, Kyrah/Kyra, Pheobe/Phoebe).
pub fn names_equivalent(a: &str, b: &str) -> bool {
    let a_l = a.to_lowercase();
    let b_l = b.to_lowercase();
    if a_l == b_l {
        return true;
    }
    let a_len = a_l.chars().count();
    let b_len = b_l.chars().count();
    // Require same starting letter and length >= 4 for fuzzy matching (prevents ran->ryan, death->heath)
    if a_len < 4 || b_len < 4 || a_l.chars().next() != b_l.chars().next() {
        return false;
    }
    if indel::normalized_similarity(a_l.chars(), b_l.chars()) >= 0.82 {
        return true;
    }
    a_len == b_len && a_len >= 6 && edit_dist_le2(&a_l, &b_l)
}

/// Finds known cast names (including Whisper spelling variants) mentioned inside normalized text,
/// skipping common English words and any caller-supplied `extra_ignored` terms.
pub fn extract_mentioned_cast_with_ignored(
    norm_text: &str,
    cast_names: &HashSet<String>,
    extra_ignored: &[&str],
) -> HashSet<String> {
    let mut mentioned = HashSet::new();
    if cast_names.is_empty() {
        return mentioned;
    }

    let is_ignored =
        |w: &str| is_stopword(w) || is_common_non_name(w) || extra_ignored.contains(&w);

    for tok in norm_text.split_whitespace() {
        if tok.chars().count() < 3 || is_ignored(tok) {
            continue;
        }
        let base = if tok.ends_with('s') && tok.chars().count() >= 4 && !cast_names.contains(tok) {
            &tok[..tok.len() - 1]
        } else {
            tok
        };
        if is_ignored(base) {
            continue;
        }

        let candidates = if base != tok {
            [Some(tok), Some(base)]
        } else {
            [Some(tok), None]
        };

        'cand: for cand in candidates.into_iter().flatten() {
            if cast_names.contains(cand) {
                mentioned.insert(cand.to_string());
                break 'cand;
            }
            for cn in cast_names {
                if names_equivalent(cand, cn) {
                    mentioned.insert(cn.clone());
                    break 'cand;
                }
            }
        }
    }

    mentioned
}

pub fn extract_mentioned_cast(norm_text: &str, cast_names: &HashSet<String>) -> HashSet<String> {
    extract_mentioned_cast_with_ignored(norm_text, cast_names, &[])
}

pub fn has_cast_name_conflict_with_ignored(
    norm_a: &str,
    norm_b: &str,
    cast_names: &HashSet<String>,
    extra_ignored: &[&str],
) -> bool {
    if cast_names.is_empty() {
        return false;
    }
    let na = extract_mentioned_cast_with_ignored(norm_a, cast_names, extra_ignored);
    let nb = extract_mentioned_cast_with_ignored(norm_b, cast_names, extra_ignored);
    if na.is_empty() || nb.is_empty() {
        return false;
    }
    !na.iter()
        .any(|x| nb.iter().any(|y| names_equivalent(x, y)))
}

pub fn has_cast_name_conflict(
    norm_a: &str,
    norm_b: &str,
    cast_names: &HashSet<String>,
) -> bool {
    has_cast_name_conflict_with_ignored(norm_a, norm_b, cast_names, &[])
}

/// Equivalent to Python `rapidfuzz.fuzz.ratio(a, b, score_cutoff=threshold*100) / 100.0`.
pub fn indel_similarity(a: &str, b: &str, threshold: f64) -> f64 {
    if a == b {
        return 1.0;
    }
    let la = a.chars().count();
    let lb = b.chars().count();
    if la + lb == 0 {
        return 0.0;
    }
    if ((2 * la.min(lb)) as f64 / (la + lb) as f64) < threshold {
        return 0.0;
    }
    let sim = indel::normalized_similarity(a.chars(), b.chars());
    if sim >= threshold { sim } else { 0.0 }
}

/// Equivalent to Python `rapidfuzz.fuzz.token_set_ratio(a, b)` on a 0.0..=100.0 scale.
pub fn token_set_ratio(a: &str, b: &str) -> f64 {
    let ta: std::collections::BTreeSet<&str> = a.split_whitespace().collect();
    let tb: std::collections::BTreeSet<&str> = b.split_whitespace().collect();
    if ta.is_empty() || tb.is_empty() {
        return 0.0;
    }

    let sect: Vec<&str> = ta.intersection(&tb).copied().collect();
    let diff_a: Vec<&str> = ta.difference(&tb).copied().collect();
    let diff_b: Vec<&str> = tb.difference(&ta).copied().collect();

    let sect_str = sect.join(" ");
    let comb_a = if sect_str.is_empty() {
        diff_a.join(" ")
    } else if diff_a.is_empty() {
        sect_str.clone()
    } else {
        format!("{sect_str} {}", diff_a.join(" "))
    };
    let comb_b = if sect_str.is_empty() {
        diff_b.join(" ")
    } else if diff_b.is_empty() {
        sect_str.clone()
    } else {
        format!("{sect_str} {}", diff_b.join(" "))
    };

    let ratio100 = |x: &str, y: &str| -> f64 {
        if x.is_empty() && y.is_empty() {
            100.0
        } else {
            indel::normalized_similarity(x.chars(), y.chars()) * 100.0
        }
    };

    let mut best = ratio100(&comb_a, &comb_b);
    if !sect_str.is_empty() {
        best = best
            .max(ratio100(&sect_str, &comb_a))
            .max(ratio100(&sect_str, &comb_b));
    }
    best
}

/// Equivalent to `episode_align.py`'s `0.65 * token_set_ratio + 0.35 * ratio` (0.0..=100.0).
pub fn fuzzy_score(a: &str, b: &str) -> f64 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let tsr = token_set_ratio(a, b);
    let r = indel::normalized_similarity(a.chars(), b.chars()) * 100.0;
    0.65 * tsr + 0.35 * r
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_apostrophes_and_au_us_spelling() {
        assert_eq!(
            normalize_text("Don't worry, they’re not going."),
            normalize_text("Dont worry, theyre not going.")
        );
        assert_eq!(
            normalize_text("Cut it to five centimetres with favourite colour"),
            "cut it to five centimeters with favorite color"
        );
    }

    #[test]
    fn number_conflict_handles_digits_words_and_pronoun_one() {
        assert!(has_number_conflict(
            &normalize_text("would like it cut down to 30 centimeters high"),
            &normalize_text("would like it cut down to five centimetres high"),
        ));
        assert!(!has_number_conflict(
            &normalize_text("we just won 50 000 today"),
            &normalize_text("We just won ¤50,000 today"),
        ));
        assert!(!has_number_conflict(
            &normalize_text("No one will know about 5 biscuits"),
            &normalize_text("five biscuits under the pillow"),
        ));
    }

    #[test]
    fn cast_name_matching_tolerates_whisper_variants() {
        let cast: HashSet<String> = ["austin", "anita", "tahlia", "matthew"]
            .into_iter()
            .map(String::from)
            .collect();
        assert!(names_equivalent("Talia", "tahlia"));
        assert!(has_cast_name_conflict("austin and anita", "talia and matthew", &cast));
        assert!(!has_cast_name_conflict("talia and matthew", "tahlia and matthew", &cast));
    }
	
	#[test]
    fn tightened_name_and_unit_number_rules() {
        assert_eq!(extract_numbers("won 50k today"), HashSet::from([50_000]));
        assert_eq!(extract_numbers("cut to 30cm high"), HashSet::from([30]));
        assert!(has_number_conflict("cut to 30cm high", "cut to 5cm high"));
        assert!(!has_number_conflict("won 50k today", "won 50 000 today"));

        // Tightened fuzzy name rules block short/different-initial false positives
        assert!(!names_equivalent("ran", "ryan"));
        assert!(!names_equivalent("death", "heath"));
        assert!(names_equivalent("pheobe", "phoebe"));
        assert!(names_equivalent("kyra", "kyrah"));

        let cast: HashSet<String> = ["heath", "austin", "marshy", "charity"]
            .into_iter()
            .map(String::from)
            .collect();
        // Common non-name words should not register as cast mentions
        assert!(extract_mentioned_cast("the heat and health in the marsh", &cast).is_empty());
        // Extra ignored list supports duplicates.py ignoring "charity" while episode_align keeps it
        assert!(extract_mentioned_cast("donate to charity", &cast).contains("charity"));
        assert!(extract_mentioned_cast_with_ignored("donate to charity", &cast, &["charity"]).is_empty());
    }
}