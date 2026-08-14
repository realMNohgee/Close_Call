from __future__ import annotations

# Close_Call — zero-dependency fuzzy string matching & near-duplicate detection.
# Pure Python standard library only. No third-party dependencies.
#
# Subcommands:
#   score   A B                  -> similarity (0..100) between two strings
#   top     NEEDLE [FILE|-]      -> rank lines by similarity to a needle
#   dedupe  [FILE|-]             -> group near-duplicate lines above a threshold

import argparse
import json
import sys

VERSION = "1.0.0"

# ---------------------------------------------------------------------------
# Similarity primitives (pure stdlib, no third-party deps)
# ---------------------------------------------------------------------------


def levenshtein_distance(a: str, b: str) -> int:
    """Compute the Levenshtein (edit) distance between `a` and `b`.

    The distance is the minimum number of single-character insertions,
    deletions, or substitutions needed to turn `a` into `b`. Implemented from
    scratch with a two-row dynamic-programming table: O(len(a)*len(b)) time,
    O(len(b)) memory.
    """
    if a == b:
        return 0  # identical strings cost nothing
    if not a:
        return len(b)  # every char of b must be inserted
    if not b:
        return len(a)  # every char of a must be deleted
    # Keep `b` as the shorter string so the working row stays small.
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))  # distances when `a` prefix is empty
    for i, ca in enumerate(a, 1):   # iterate over a's characters, 1-indexed
        curr = [i]                  # delete everything in a[:i] to match empty b
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1  # substitution cost (0 if equal)
            # min of: insert (curr[j-1]+1), delete (prev[j]+1), substitute
            curr.append(min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr                 # advance the previous row
    return prev[-1]                 # final cell holds the full edit distance


def _ngrams(s: str, n: int) -> set:
    """Return the set of character n-grams of `s`.

    For strings shorter than `n`, the whole string is returned as a single
    gram so that two identical short strings still score 100%.
    """
    if len(s) < n:
        return {s}                  # short string: treat the whole thing as one gram
    return {s[i:i + n] for i in range(len(s) - n + 1)}


def _jaccard(a_set: set, b_set: set) -> float:
    """Jaccard coefficient |A∩B| / |A∪B|, scaled to 0..100."""
    union = a_set | b_set
    if not union:
        return 100.0                # both empty -> identical
    return len(a_set & b_set) / len(union) * 100.0


def _dice(a_set: set, b_set: set) -> float:
    """Sørensen–Dice coefficient 2|A∩B| / (|A|+|B|), scaled to 0..100."""
    total = len(a_set) + len(b_set)
    if total == 0:
        return 100.0                # both empty -> identical
    return 2.0 * len(a_set & b_set) / total * 100.0


def levenshtein_similarity(a: str, b: str) -> float:
    """Levenshtein similarity = 1 - distance/max(len(a), len(b)), scaled 0..100."""
    if not a and not b:
        return 100.0                # guard against division by zero
    dist = levenshtein_distance(a, b)
    return (1.0 - dist / max(len(a), len(b))) * 100.0


def _jaccard_ngram(a: str, b: str, n: int) -> float:
    """Jaccard similarity over character n-grams (0..100)."""
    return _jaccard(_ngrams(a, n), _ngrams(b, n))


def _dice_ngram(a: str, b: str, n: int) -> float:
    """Dice (n-gram) similarity over character n-grams (0..100)."""
    return _dice(_ngrams(a, n), _ngrams(b, n))


def _all_metrics(a: str, b: str) -> dict:
    """Compute every similarity metric between `a` and `b`, each scaled 0..100."""
    lev = levenshtein_similarity(a, b)          # edit-distance based
    bigram = _jaccard_ngram(a, b, 2)            # 2-gram Jaccard
    trigram = _jaccard_ngram(a, b, 3)           # 3-gram Jaccard
    jac = (bigram + trigram) / 2.0              # combined n-gram Jaccard
    ng = (_dice_ngram(a, b, 2) + _dice_ngram(a, b, 3)) / 2.0  # combined Dice
    # Weighted blend favouring the edit-distance signal.
    combined = 0.5 * lev + 0.3 * bigram + 0.2 * trigram
    return {
        "levenshtein": lev,
        "bigram_jaccard": bigram,
        "trigram_jaccard": trigram,
        "jaccard": jac,
        "ngram": ng,
        "combined": combined,
    }


def _score_by_algo(a: str, b: str, algo: str) -> float:
    """Return the similarity (0..100) for the requested algorithm."""
    m = _all_metrics(a, b)
    return m[algo]                 # keys match the --algo choices exactly


def _prep(s: str, normalize: bool) -> str:
    """Optionally normalize a string (strip + lowercase) before matching."""
    return s.strip().lower() if normalize else s


# ---------------------------------------------------------------------------
# Input helpers
# ---------------------------------------------------------------------------


def _read_lines(source: str) -> list:
    """Return the non-blank lines from a file path, '-' (stdin), or piped stdin.

    Exits with a nonzero status when no input is available, so the CLI can act
    as a CI/pipeline gate.
    """
    if source and source != "-":           # explicit file path
        try:
            with open(source, "r", encoding="utf-8") as fh:
                raw = fh.read()
        except OSError as exc:
            print(f"Error: cannot read file '{source}': {exc}", file=sys.stderr)
            sys.exit(2)
    else:                                  # stdin
        if sys.stdin.isatty():             # nothing piped in
            print("Error: no input provided — pipe data on stdin or pass a file path.",
                  file=sys.stderr)
            sys.exit(2)
        raw = sys.stdin.read()
    lines = [ln.rstrip("\r\n") for ln in raw.splitlines()]  # drop line endings only
    lines = [ln for ln in lines if ln.strip()]              # drop blank lines
    if not lines:
        print("Error: input contained no non-empty lines.", file=sys.stderr)
        sys.exit(2)
    return lines


# ---------------------------------------------------------------------------
# Subcommand handlers
# ---------------------------------------------------------------------------


def cmd_score(args: argparse.Namespace) -> int:
    """Score the similarity between two strings (score A B)."""
    a = _prep(args.a, args.normalize)      # apply optional normalization
    b = _prep(args.b, args.normalize)
    m = _all_metrics(a, b)                 # all metrics, for the breakdown
    score = _score_by_algo(a, b, args.algo)
    dist = levenshtein_distance(a, b)

    if args.format == "json":
        payload = {
            "a": args.a,
            "b": args.b,
            "algorithm": args.algo,
            "normalized": args.normalize,
            "similarity": round(score, 2),
            "levenshtein_distance": dist,
            "metrics": {k: round(v, 2) for k, v in m.items()},
        }
        print(json.dumps(payload, indent=2))
    else:
        print(f"{args.a} vs {args.b}")
        print(f"similarity ({args.algo}): {score:.2f}%")
        # Always surface the component signals so the Levenshtein score is visible.
        print(f"  levenshtein={m['levenshtein']:.2f}%  "
              f"bigram_jaccard={m['bigram_jaccard']:.2f}%  "
              f"trigram_jaccard={m['trigram_jaccard']:.2f}%")
    return 0


def cmd_top(args: argparse.Namespace) -> int:
    """Rank lines by similarity to a needle and print the top N (top NEEDLE [FILE])."""
    needle = _prep(args.needle, args.normalize)
    lines = _read_lines(args.source)       # may exit nonzero on empty input
    scored = []                            # (score, original_line) pairs
    for ln in lines:
        candidate = _prep(ln, args.normalize)
        s = _score_by_algo(needle, candidate, args.algo)
        if s >= args.threshold:            # --threshold acts as a minimum-similarity floor
            scored.append((s, ln))
    # Rank descending by score, ties broken alphabetically for determinism.
    scored.sort(key=lambda t: (-t[0], t[1]))
    top = scored[:args.top_n]

    if args.format == "json":
        payload = {
            "needle": args.needle,
            "algorithm": args.algo,
            "threshold": args.threshold,
            "total_lines": len(lines),
            "results": [{"line": ln, "similarity": round(s, 2)} for s, ln in top],
        }
        print(json.dumps(payload, indent=2))
    else:
        if not top:
            print(f"No lines matched at or above threshold {args.threshold:g}.")
        for s, ln in top:
            print(f"{s:6.2f}%  {ln}")
    return 0


def cmd_dedupe(args: argparse.Namespace) -> int:
    """Group near-duplicate lines; print each group's canonical + duplicates."""
    lines = _read_lines(args.source)       # may exit nonzero on empty input
    # Sort by length descending (stable on original index) so the longest
    # string becomes the canonical representative of each group.
    indexed = sorted(enumerate(lines), key=lambda t: (-len(t[1]), t[0]))

    groups = []                            # [{canonical, members: [..]}]
    for idx, ln in indexed:
        prep = _prep(ln, args.normalize)
        assigned = False
        for g in groups:                   # greedily join the FIRST close group
            rep = _prep(g["canonical"], args.normalize)
            if _score_by_algo(rep, prep, args.algo) >= args.threshold:
                g["members"].append(ln)    # append duplicate to that group
                assigned = True
                break
        if not assigned:                   # start a fresh group with this string
            groups.append({"canonical": ln, "members": []})

    dup_groups = [g for g in groups if g["members"]]   # only groups with dupes
    singletons = sum(1 for g in groups if not g["members"])

    if args.format == "json":
        payload = {
            "algorithm": args.algo,
            "threshold": args.threshold,
            "total_lines": len(lines),
            "groups": [
                {"canonical": g["canonical"],
                 "duplicates": g["members"],
                 "size": 1 + len(g["members"])}
                for g in dup_groups
            ],
            "singleton_count": singletons,
            "group_count": len(dup_groups),
        }
        print(json.dumps(payload, indent=2))
    else:
        for g in dup_groups:               # print canonical + indented duplicates
            print(f'Canonical: {g["canonical"]}')
            for dup in g["members"]:
                print(f'  - {dup}')
            print()                        # blank line between groups
        print(f"{len(dup_groups)} near-duplicate group(s); "
              f"{len(groups)} unique string(s); {singletons} singleton(s).")
    return 0


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    """Construct the argparse parser with shared flags available before/after subcommands.

    Shared options live on a parent parser with `default=argparse.SUPPRESS` so
    the flag can be given either BEFORE the subcommand or AFTER it without the
    subparser resetting an earlier value (the argparse double-default footgun).
    """
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--format", choices=["text", "json"],
                        default=argparse.SUPPRESS,
                        help="Output format (default: text).")
    common.add_argument("--algo",
                        choices=["levenshtein", "jaccard", "ngram", "combined"],
                        default=argparse.SUPPRESS,
                        help="Similarity algorithm (default: combined).")
    common.add_argument("--threshold", type=float, default=argparse.SUPPRESS,
                        help="Similarity threshold 0..100 (default: 85).")
    case = common.add_mutually_exclusive_group()
    case.add_argument("--case-sensitive", action="store_true", dest="case_sensitive",
                      default=argparse.SUPPRESS,
                      help="Match case-sensitively (default).")
    case.add_argument("--normalize", action="store_true", dest="normalize",
                      default=argparse.SUPPRESS,
                      help="Normalize inputs (lowercase + strip whitespace).")

    parser = argparse.ArgumentParser(
        prog="Close_Call",
        description=("Close_Call — zero-dependency fuzzy string matching and "
                     "near-duplicate detection (Levenshtein, Jaccard n-gram, combined)."),
        parents=[common],                  # so shared flags also work before subcommand
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # score A B
    sp = sub.add_parser("score", parents=[common],
                        help="Score similarity between two strings.")
    sp.add_argument("a", help="First string.")
    sp.add_argument("b", help="Second string.")
    sp.set_defaults(func=cmd_score)

    # top NEEDLE [FILE|-]
    tp = sub.add_parser("top", parents=[common],
                        help="Rank lines by similarity to a needle.")
    tp.add_argument("needle", help="The string to match against.")
    tp.add_argument("source", nargs="?", default="-",
                    help="File path or '-' for stdin (default: stdin).")
    tp.add_argument("--top", type=int, dest="top_n", default=10,
                    help="Number of results to print (default: 10).")
    tp.set_defaults(func=cmd_top)

    # dedupe [FILE|-]
    dp = sub.add_parser("dedupe", parents=[common],
                        help="Group near-duplicate lines above a threshold.")
    dp.add_argument("source", nargs="?", default="-",
                    help="File path or '-' for stdin (default: stdin).")
    dp.set_defaults(func=cmd_dedupe)

    return parser


def main(argv=None) -> int:
    """Parse args once, resolve shared-flag defaults, then dispatch to the handler."""
    args = build_parser().parse_args(argv)

    # SUPPRESS keeps shared flags unset unless explicitly provided; resolve them.
    args.format = getattr(args, "format", None) or "text"
    args.algo = getattr(args, "algo", None) or "combined"
    args.threshold = getattr(args, "threshold", None)
    if args.threshold is None:
        args.threshold = 85.0
    args.normalize = bool(getattr(args, "normalize", False))
    args.top_n = getattr(args, "top_n", 10)

    # Validate ranges so bad flags fail loudly (nonzero) rather than silently.
    if not (0.0 <= args.threshold <= 100.0):
        print("Error: --threshold must be between 0 and 100.", file=sys.stderr)
        return 2
    if args.top_n < 1:
        print("Error: --top must be at least 1.", file=sys.stderr)
        return 2

    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
