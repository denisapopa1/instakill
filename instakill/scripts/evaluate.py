"""Temporal offline evaluation for InstaKill Week 7.

Run after `python -m scripts.seed_eval_db`:
    python -m scripts.evaluate
"""
from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import json
import math
import sqlite3
import statistics
import tempfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from app.db import database
from app.repositories.feed_repository import FeedRepository
from app.services.feed_service import FeedService
from scripts.seed_eval_db import DB_PATH as DEFAULT_DB

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
STRATEGIES = ("chronological", "popularity", "for_you", "learned")
BOOTSTRAP_SEED = 20261116
N_BOOTSTRAP = 4000


def parse_utc(value: str | datetime) -> datetime:
    parsed = datetime.fromisoformat(value) if isinstance(value, str) else value
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def choose_cutoff(like_timestamps: list[str]) -> datetime:
    if not like_timestamps:
        raise ValueError("Cannot evaluate a database with no likes")
    ordered = sorted(parse_utc(value) for value in like_timestamps)
    index = max(0, math.ceil(0.80 * len(ordered)) - 1)
    return ordered[index]


def ndcg_at_k(recommended_ids: Iterable[int], relevant_ids: set[int], k: int = 10) -> float:
    if k < 1:
        raise ValueError("k must be at least 1")
    recommended = list(recommended_ids)[:k]
    dcg = sum((1.0 / math.log2(rank + 2)) for rank, post_id in enumerate(recommended)
              if int(post_id) in relevant_ids)
    ideal_hits = min(len(relevant_ids), k)
    if ideal_hits == 0:
        return 0.0
    ideal = sum(1.0 / math.log2(rank + 2) for rank in range(ideal_hits))
    return dcg / ideal


def bootstrap_mean_ci(values: list[float], *, seed: int = BOOTSTRAP_SEED,
                      n_bootstrap: int = N_BOOTSTRAP) -> tuple[float, float, float]:
    if not values:
        return (0.0, 0.0, 0.0)
    import random
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_bootstrap))
    return (statistics.fmean(values), means[int(0.025 * n_bootstrap)], means[min(n_bootstrap - 1, int(0.975 * n_bootstrap))])


def paired_bootstrap_ci(differences: list[float], *, seed: int = BOOTSTRAP_SEED + 1,
                        n_bootstrap: int = N_BOOTSTRAP) -> tuple[float, float, float]:
    return bootstrap_mean_ci(differences, seed=seed, n_bootstrap=n_bootstrap)


def activity_group(pre_cutoff_likes: int) -> str:
    if pre_cutoff_likes < 10:
        return "new"
    if pre_cutoff_likes < 50:
        return "casual"
    if pre_cutoff_likes < 200:
        return "regular"
    return "power"


def _snapshot_database(source_path: Path, snapshot_path: Path, cutoff: datetime) -> dict[str, int]:
    source = sqlite3.connect(source_path)
    target = sqlite3.connect(snapshot_path)
    try:
        source.backup(target)
    finally:
        target.close()
        source.close()
    cutoff_text = cutoff.strftime("%Y-%m-%d %H:%M:%S")
    conn = sqlite3.connect(snapshot_path)
    try:
        before = {table: int(conn.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0])
                  for table in ("user", "post", "follow", "like")}
        conn.execute('''DELETE FROM "like" WHERE created_at >= ? OR post_id IN
                        (SELECT id FROM post WHERE created_at >= ?)''', (cutoff_text, cutoff_text))
        conn.execute("DELETE FROM follow WHERE created_at >= ?", (cutoff_text,))
        conn.execute("DELETE FROM post WHERE created_at >= ?", (cutoff_text,))
        conn.commit()
        after = {table: int(conn.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0])
                 for table in ("user", "post", "follow", "like")}
        # Guard against any accidental temporal leakage in the materialized snapshot.
        for table in ("post", "follow", "like"):
            column = "created_at"
            leaked = conn.execute(f'SELECT COUNT(*) FROM "{table}" WHERE {column} >= ?', (cutoff_text,)).fetchone()[0]
            if leaked:
                raise AssertionError(f"Temporal leakage: {leaked} future rows remain in {table}")
        return {f"{key}_before": value for key, value in before.items()} | {
            f"{key}_snapshot": value for key, value in after.items()}
    finally:
        conn.close()


def _popularity_feed(repository: FeedRepository, user_id: int, limit: int) -> list[dict]:
    candidates, signals = repository.get_feed_data(user_id)
    counts = signals["post_like_counts"]
    candidates.sort(key=lambda post: (-int(counts.get(int(post["post_id"]), 0)), int(post["post_id"])))
    return candidates[:limit]


def _make_dashboard(summary: dict, slice_summary: dict[str, dict[str, float]],
                    delta_values: list[float], output_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import io

    images = []
    # Chart 1: overall strategy comparison and bootstrap intervals.
    fig, ax = plt.subplots(figsize=(8, 4.5))
    names = list(STRATEGIES)
    means = [summary[name][0] for name in names]
    lower = [summary[name][0] - summary[name][1] for name in names]
    upper = [summary[name][2] - summary[name][0] for name in names]
    ax.bar(names, means, yerr=[lower, upper], capsize=5)
    ax.set_ylabel("NDCG@10")
    ax.set_title("Overall test performance (95% bootstrap CI)")
    ax.set_ylim(bottom=0)
    fig.tight_layout()
    images.append(_figure_data(fig))

    # Chart 2: strategy means within pre-cutoff activity groups.
    fig, ax = plt.subplots(figsize=(9, 4.8))
    groups = ["new", "casual", "regular", "power"]
    x = list(range(len(groups)))
    width = 0.19
    for index, strategy in enumerate(STRATEGIES):
        vals = [slice_summary[group].get(strategy, 0.0) for group in groups]
        ax.bar([v + (index - 1.5) * width for v in x], vals, width, label=strategy)
    ax.set_xticks(x, groups)
    ax.set_ylabel("Mean NDCG@10")
    ax.set_title("Performance by user activity")
    ax.legend()
    ax.set_ylim(bottom=0)
    fig.tight_layout()
    images.append(_figure_data(fig))

    # Chart 3: paired user-level advantage of learned over strongest baseline.
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(delta_values, bins=16)
    ax.axvline(0, linestyle="--")
    ax.set_xlabel("Learned NDCG@10 − best baseline NDCG@10")
    ax.set_ylabel("Number of users")
    ax.set_title("Paired per-user improvement")
    fig.tight_layout()
    images.append(_figure_data(fig))

    table_rows = "".join(
        f"<tr><td>{name}</td><td>{summary[name][0]:.3f}</td>"
        f"<td>[{summary[name][1]:.3f}, {summary[name][2]:.3f}]</td></tr>"
        for name in STRATEGIES
    )
    best_baseline = max(("chronological", "popularity", "for_you"), key=lambda s: summary[s][0])
    diff_mean, diff_low, diff_high = summary["learned_minus_best_baseline"]
    chart_html = "".join(f'<section><h2>{heading}</h2><img alt="{heading}" src="{data}" /></section>'
                         for heading, data in zip(("Overall", "Activity slices", "Paired improvement"), images))
    html = f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>InstaKill Week 7 Offline Evaluation</title><style>
body{{font:16px/1.5 system-ui,sans-serif;max-width:1100px;margin:32px auto;padding:0 18px;color:#20242a;background:#fafafa}}
h1,h2{{line-height:1.2}}table{{border-collapse:collapse;width:100%;background:white}}th,td{{padding:10px;border:1px solid #ddd;text-align:left}}img{{max-width:100%;height:auto;background:white;border:1px solid #ddd}}section{{margin:28px 0}}.meta{{color:#555}}
</style></head><body><h1>InstaKill — Week 7 Offline Evaluation</h1>
<p class="meta">Generated reproducibly by scripts/evaluate.py. Cutoff: {summary['cutoff']} UTC · Users evaluated: {summary['n_users']} · NDCG@10 · 95% user-level bootstrap intervals.</p>
<h2>Baseline comparison</h2><table><thead><tr><th>Strategy</th><th>Mean NDCG@10</th><th>95% bootstrap CI</th></tr></thead><tbody>{table_rows}</tbody></table>
<p>Best baseline: <strong>{best_baseline}</strong>. Learned minus best baseline: <strong>{diff_mean:.3f}</strong> [{diff_low:.3f}, {diff_high:.3f}].</p>
{chart_html}<h2>Protocol notes</h2><p>The database was snapshotted at T. Likes, follows and posts at or after T were excluded from the snapshot. Relevance labels use only post-T likes on posts already present in that snapshot. All three application strategies are called through FeedService.get_feed, the same service used by GET /feed. Popularity is an evaluation-only baseline.</p>
</body></html>'''
    output_path.write_text(html, encoding="utf-8")


def _figure_data(fig) -> str:
    import base64
    import io
    import matplotlib.pyplot as plt
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def run_evaluation(db_path: str | Path = DEFAULT_DB, output_dir: str | Path = REPORTS) -> dict:
    db_path, output_dir = Path(db_path), Path(output_dir)
    if not db_path.is_file():
        raise FileNotFoundError(f"Evaluation database not found: {db_path}. Run python -m scripts.seed_eval_db first.")
    output_dir.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    try:
        all_likes = conn.execute('SELECT user_id, post_id, created_at FROM "like" ORDER BY created_at, id').fetchall()
        post_rows = conn.execute("SELECT id, created_at FROM post").fetchall()
    finally:
        conn.close()
    cutoff = choose_cutoff([row[2] for row in all_likes])
    cutoff_text = cutoff.strftime("%Y-%m-%d %H:%M:%S")
    pre_counts: dict[int, int] = defaultdict(int)
    relevant: dict[int, set[int]] = defaultdict(set)
    snapshot_post_ids = {int(post_id) for post_id, created in post_rows if parse_utc(created) < cutoff}
    for user_id, post_id, created_at in all_likes:
        if parse_utc(created_at) < cutoff:
            pre_counts[int(user_id)] += 1
        elif int(post_id) in snapshot_post_ids:
            relevant[int(user_id)].add(int(post_id))

    eligible_users = sorted(user_id for user_id in pre_counts
                            if pre_counts[user_id] >= 3 and relevant.get(user_id))
    if not eligible_users:
        raise ValueError("No eligible users: need >=3 pre-cutoff likes and >=1 post-cutoff like on a snapshot post")

    with tempfile.TemporaryDirectory(prefix="instakill-week7-") as temp_dir:
        snapshot_path = Path(temp_dir) / "snapshot.db"
        snapshot_counts = _snapshot_database(db_path, snapshot_path, cutoff)
        original_db_path = database.DB_PATH
        database.DB_PATH = snapshot_path
        try:
            repository = FeedRepository()
            service = FeedService(repository)
            user_metrics: dict[int, dict[str, float]] = {}
            rows = []
            for user_id in eligible_users:
                group = activity_group(pre_counts[user_id])
                labels = relevant[user_id]
                scores = {}
                for strategy in STRATEGIES:
                    if strategy == "popularity":
                        recommendations = _popularity_feed(repository, user_id, 10)
                    else:
                        # Same service method used by GET /feed; pass historical time T.
                        recommendations = service.get_feed(user_id, 10, strategy, now=cutoff)
                    score = ndcg_at_k([post["post_id"] for post in recommendations], labels, k=10)
                    scores[strategy] = score
                    rows.append({"user_id": user_id, "activity_group": group, "strategy": strategy,
                                 "ndcg_at_10": f"{score:.12f}", "relevant_count": len(labels),
                                 "recommended_relevant_count": sum(int(p["post_id"]) in labels for p in recommendations),
                                 "cutoff_utc": cutoff_text})
                user_metrics[user_id] = scores
        finally:
            database.DB_PATH = original_db_path

    summary: dict[str, tuple[float, float, float]] = {}
    for strategy in STRATEGIES:
        values = [user_metrics[user][strategy] for user in eligible_users]
        summary[strategy] = bootstrap_mean_ci(values, seed=BOOTSTRAP_SEED + STRATEGIES.index(strategy))
    best_baseline = max(("chronological", "popularity", "for_you"), key=lambda name: summary[name][0])
    paired = [user_metrics[user]["learned"] - user_metrics[user][best_baseline] for user in eligible_users]
    summary["learned_minus_best_baseline"] = paired_bootstrap_ci(paired)

    with (output_dir / "eval_results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    markdown = ["# InstaKill Week 7 — Baseline table", "",
                f"- Cutoff T: `{cutoff_text} UTC` (80th-percentile like timestamp)",
                f"- Eligible users: **{len(eligible_users)}**", "- Metric: NDCG@10; 95% percentile bootstrap CI over users.", "",
                "| Strategy | Mean NDCG@10 | 95% CI |", "|---|---:|---:|"]
    for strategy in STRATEGIES:
        mean, low, high = summary[strategy]
        markdown.append(f"| {strategy} | {mean:.3f} | [{low:.3f}, {high:.3f}] |")
    markdown.extend(["", f"Best baseline: **{best_baseline}**.",
                     f"Learned − best baseline: **{summary['learned_minus_best_baseline'][0]:.3f}** "
                     f"[{summary['learned_minus_best_baseline'][1]:.3f}, {summary['learned_minus_best_baseline'][2]:.3f}].", ""])
    (output_dir / "baseline_table.md").write_text("\n".join(markdown), encoding="utf-8")

    slice_summary: dict[str, dict[str, float]] = {}
    for group in ("new", "casual", "regular", "power"):
        ids = [user for user in eligible_users if activity_group(pre_counts[user]) == group]
        slice_summary[group] = {strategy: statistics.fmean(user_metrics[user][strategy] for user in ids)
                                if ids else 0.0 for strategy in STRATEGIES}
    serial_summary = {name: list(value) for name, value in summary.items()}
    serial_summary.update({"cutoff": cutoff_text, "n_users": len(eligible_users),
                           "best_baseline": best_baseline, "snapshot_counts": snapshot_counts})
    (output_dir / "evaluation_metadata.json").write_text(json.dumps(serial_summary, indent=2), encoding="utf-8")
    _make_dashboard(serial_summary, slice_summary, paired, output_dir / "dashboard.html")

    fingerprint = hashlib.sha256((output_dir / "eval_results.csv").read_bytes()).hexdigest()[:16]
    print(f"RESULTS\nfingerprint: {fingerprint}")
    for strategy in STRATEGIES:
        mean, low, high = summary[strategy]
        print(f"{strategy}: {mean:.3f} [{low:.3f}, {high:.3f}]")
    mean, low, high = summary["learned_minus_best_baseline"]
    print(f"learned - best baseline ({best_baseline}): {mean:.3f} [{low:.3f}, {high:.3f}]")
    print(f"eligible users: {len(eligible_users)}; cutoff: {cutoff_text} UTC")
    print(f"reports: {output_dir}")
    return {"summary": summary, "slice_summary": slice_summary, "eligible_users": eligible_users,
            "cutoff": cutoff_text, "best_baseline": best_baseline, "fingerprint": fingerprint}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--output", type=Path, default=REPORTS)
    args = parser.parse_args()
    run_evaluation(args.db, args.output)


if __name__ == "__main__":
    main()
