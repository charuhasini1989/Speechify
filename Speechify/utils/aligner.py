import re
from difflib import SequenceMatcher
from typing import List, Dict

def clean_text(text: str) -> List[str]:
    """Lowercase, strip punctuation, split into words."""
    text = text.lower()
    text = re.sub(r"[^\w\s']", "", text)
    return text.split()

def levenshtein_distance(s1: str, s2: str) -> int:
    """Character-level Levenshtein distance between two words."""
    m, n = len(s1), len(s2)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1): dp[i][0] = i
    for j in range(n + 1): dp[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = 0 if s1[i-1] == s2[j-1] else 1
            dp[i][j] = min(dp[i-1][j] + 1, dp[i][j-1] + 1, dp[i-1][j-1] + cost)
    return dp[m][n]

def word_similarity(ref_word: str, usr_word: str) -> float:
    """
    Returns 0–100 similarity between two words.
    Combines exact match, Levenshtein, and SequenceMatcher ratio.
    """
    if ref_word == usr_word:
        return 100.0
    max_len = max(len(ref_word), len(usr_word), 1)
    lev = levenshtein_distance(ref_word, usr_word)
    lev_score = max(0, 1 - lev / max_len)
    seq_score = SequenceMatcher(None, ref_word, usr_word).ratio()
    return round((lev_score * 0.5 + seq_score * 0.5) * 100, 1)

def align_texts(ref_text: str, usr_text: str) -> List[Dict]:
    """
    Align reference words to user words using SequenceMatcher
    (similar to DTW but on token sequences).
    Returns list of {ref_word, usr_word, score}.
    """
    ref_words = clean_text(ref_text)
    usr_words = clean_text(usr_text)

    matcher = SequenceMatcher(None, ref_words, usr_words, autojunk=False)
    alignment = []

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        ref_chunk = ref_words[i1:i2]
        usr_chunk = usr_words[j1:j2]

        if tag == "equal":
            for w in ref_chunk:
                alignment.append({"ref_word": w, "usr_word": w, "score": 100.0})

        elif tag == "replace":
            # Pair them up as best we can
            for k in range(max(len(ref_chunk), len(usr_chunk))):
                rw = ref_chunk[k] if k < len(ref_chunk) else ""
                uw = usr_chunk[k] if k < len(usr_chunk) else ""
                score = word_similarity(rw, uw) if rw and uw else 0.0
                alignment.append({"ref_word": rw or f"[{uw}?]", "usr_word": uw, "score": score})

        elif tag == "delete":
            for w in ref_chunk:
                alignment.append({"ref_word": w, "usr_word": "—", "score": 0.0})

        elif tag == "insert":
            # Extra words spoken — mild penalty, show as bonus
            for w in usr_chunk:
                alignment.append({"ref_word": f"+{w}", "usr_word": w, "score": 50.0})

    return alignment

def compute_word_scores(alignment: List[Dict]) -> Dict:
    """
    Summarise alignment into per-word scores + overall accuracy.
    """
    scored_words = [
        {"word": item["ref_word"], "score": item["score"]}
        for item in alignment
        if not item["ref_word"].startswith("+")  # exclude extra words
    ]
    if not scored_words:
        return {"words": [], "overall_accuracy": 0.0}

    overall = sum(w["score"] for w in scored_words) / len(scored_words)
    return {
        "words": scored_words,
        "overall_accuracy": round(overall, 1)
    }
