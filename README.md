# 🎯 Close_Call — Fuzzy String Matching & Near-Duplicate Detection
![CI](https://github.com/realMNohgee/Close_Call/actions/workflows/ci.yml/badge.svg) ![Python](https://img.shields.io/badge/python-3.9%2B-blue.svg) ![License](https://img.shields.io/badge/license-MIT-blue.svg)

**"How close is close?"** A zero-dependency CLI that scores string similarity with Levenshtein edit distance, Jaccard n-gram overlap, and a weighted combined signal — then ranks and groups near-duplicates. Pure Python standard library. No pip installs, no third-party imports.

## One tool, many domains

| Domain | What Close_Call does for you |
|---|---|
| 🧹 **Data cleaning** | Collapse "John Smith" / "Jon Smith" / "John Smth" in CRMs, email lists, and spreadsheets |
| 🔍 **Record linkage** | Fuzzy-match names, addresses, and product SKUs across messy joins |
| 🛡️ **Security** | Spot typosquatting and lookalike domains ("paypaI.com" vs "paypal.com") |
| 📇 **Search & autocorrect** | Rank candidate completions and "did you mean…?" suggestions |
| 🧾 **Log analysis** | Fold near-identical error lines into one representative line |
| 🗳️ **Feedback & surveys** | Cluster free-text answers that are almost — but not quite — the same |

## Agentic AI framing

Autonomous agents drown in *near*-duplicates: two RAG chunks that say the same thing, two tool names that differ by a typo, a hallucinated entity that's one substitution away from the real one. **Close_Call** gives an agent a dependency-free `score`/`top`/`dedupe` primitive it can call as a pipeline gate — `--format json` for structured consumption, nonzero exit codes for CI — so it can dedupe retrieved context, fuzzy-match actions to tool names, and collapse redundant work *before* it spends tokens reasoning over the same fact twice. One tool, wired into any agent loop via a single stdlib script.

## Install

```bash
git clone git@github.com:realMNohgee/Close_Call.git
cd Close_Call
# That's it. Zero dependencies. Pure Python stdlib.
```

## Usage

```bash
# Score two strings (combined algorithm is the default)
python3 Close_Call.py score "kitten" "sitting"
python3 Close_Call.py score "kitten" "sitting" --algo levenshtein
python3 Close_Call.py score "John Smith" "john smith" --normalize

# Rank the lines of a file (or stdin) by similarity to a needle
python3 Close_Call.py top "John Smith" names.txt --top 5
cat names.txt | python3 Close_Call.py top "John Smith" --threshold 0

# Group near-duplicate lines, printing canonical + duplicates
python3 Close_Call.py dedupe names.txt --threshold 85
cat emails.txt | python3 Close_Call.py dedupe --algo jaccard

# Structured output for agents / pipelines
python3 Close_Call.py score "a" "b" --format json
python3 Close_Call.py dedupe names.txt --format json
```

## Algorithms

- **levenshtein** — `1 - (edit_distance / max(len(a), len(b)))`, scaled to 0–100. Edit distance implemented from scratch (two-row DP, O(n·m) time).
- **jaccard** — Jaccard index `|A∩B| / |A∪B|` over character 2-grams and 3-grams (averaged), scaled to 0–100.
- **ngram** — Sørensen–Dice coefficient `2|A∩B| / (|A|+|B|)` over character 2-grams and 3-grams (averaged), scaled to 0–100.
- **combined** (default) — weighted blend: `0.5·levenshtein + 0.3·bigram_jaccard + 0.2·trigram_jaccard`.

`dedupe` sorts lines longest-first and greedily assigns each string to the first group whose canonical representative scores above `--threshold`.

## Requirements

- Python 3.9+
- That's literally it

## License

MIT — see [LICENSE](LICENSE).

---

🧰 **[Tool on Hermtica Marketplace](https://hermtica.com/marketplace)**
