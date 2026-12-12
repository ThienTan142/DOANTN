"""Corpus gloss WER with explicit S/D/I accounting."""
from __future__ import annotations


def edit_counts(ref: list[str | int], hyp: list[str | int]) -> dict[str, int]:
    n, m = len(ref), len(hyp)
    dp = [[(0, 0, 0, 0) for _ in range(m + 1)] for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = (i, 0, i, 0)
    for j in range(1, m + 1):
        dp[0][j] = (j, 0, 0, j)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if ref[i - 1] == hyp[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                a = dp[i - 1][j - 1]
                b = dp[i - 1][j]
                c = dp[i][j - 1]
                dp[i][j] = min((a[0] + 1, a[1] + 1, a[2], a[3]),
                               (b[0] + 1, b[1], b[2] + 1, b[3]),
                               (c[0] + 1, c[1], c[2], c[3] + 1))
    _, s, d, ins = dp[n][m]
    return {"S": s, "D": d, "I": ins, "N": n, "exact": int(ref == hyp)}


def corpus_wer(pairs: list[tuple[list[str | int], list[str | int]]]) -> dict[str, float | int]:
    total = {key: 0 for key in ("S", "D", "I", "N", "exact")}
    for ref, hyp in pairs:
        row = edit_counts(ref, hyp)
        for key in total:
            total[key] += row[key]
    if not total["N"]:
        raise ValueError("no reference tokens")
    total["WER"] = (total["S"] + total["D"] + total["I"]) / total["N"]
    total["exact_accuracy"] = total["exact"] / len(pairs)
    return total
