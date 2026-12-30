"""Noticetrail: a versioned, measured record of Indian apps' privacy notices."""

from __future__ import annotations

import datetime as dt
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any

import typer

from . import __version__, registry

if TYPE_CHECKING:
    from .ask import Desk

app = typer.Typer(no_args_is_help=True, add_completion=False, help=__doc__)
registry_app = typer.Typer(no_args_is_help=True, help="Check the app panel.")
app.add_typer(registry_app, name="registry")

DATA = Path("data")
RegistryOpt = Annotated[Path, typer.Option(help="Panel CSV.")]
DbOpt = Annotated[Path, typer.Option(help="SQLite database.")]
RawOpt = Annotated[Path, typer.Option(help="Raw page store.")]
OnlyOpt = Annotated[list[str] | None, typer.Option("--only", help="Limit to these app_ids.")]


def _version(value: bool) -> None:
    if value:
        typer.echo(__version__)
        raise typer.Exit()


@app.callback()
def main(
    version: Annotated[bool, typer.Option("--version", callback=_version, is_eager=True)] = False,
) -> None:
    pass


def _load_panel(path: Path, only: list[str] | None = None) -> list[registry.App]:
    apps = registry.load(path)
    problems = registry.validate(apps)
    if problems:
        for p in problems:
            typer.echo(f"error: {p}", err=True)
        raise typer.Exit(1)
    if only:
        unknown = set(only) - {a.app_id for a in apps}
        if unknown:
            typer.echo(f"error: unknown app_id(s): {', '.join(sorted(unknown))}", err=True)
            raise typer.Exit(1)
        apps = [a for a in apps if a.app_id in only]
    return apps


@registry_app.command("check")
def registry_check(
    path: RegistryOpt = DATA / "registry" / "apps.csv",
    robots: Annotated[bool, typer.Option(help="Also read each domain's robots.txt.")] = False,
) -> None:
    """Validate the panel: columns, ids, sectors, URLs; optionally robots.txt per app."""
    apps = _load_panel(path)
    groups = len({a.policy_group for a in apps})
    typer.echo(f"{len(apps)} apps, {groups} policy groups")
    for sector, n in registry.sector_counts(apps).items():
        typer.echo(f"  {sector:<20} {n}")
    if robots:
        from .net import PoliteClient

        client = PoliteClient(delay=2.0)
        try:
            tally: Counter[str] = Counter()
            for a in apps:
                v = client.robots(a.policy_url)
                tally[v.reason.split(":")[0]] += 1
                if not v.allowed:
                    typer.echo(f"  {a.app_id}: {v.reason}")
            typer.echo("robots: " + ", ".join(f"{k} {n}" for k, n in sorted(tally.items())))
        finally:
            client.close()


@app.command()
def collect(
    wayback: Annotated[
        bool, typer.Option(help="Fetch the pre-Rules capture from the Internet Archive.")
    ] = False,
    browser: Annotated[
        bool, typer.Option(help="Re-fetch pages with too little text in headless Chromium.")
    ] = True,
    only: OnlyOpt = None,
    path: RegistryOpt = DATA / "registry" / "apps.csv",
    db: DbOpt = DATA / "noticetrail.db",
    raw: RawOpt = DATA / "raw",
) -> None:
    """Fetch every app's policy once and record the outcome."""
    from . import collect as col
    from .db import connect
    from .net import PoliteClient
    from .store import BlobStore

    apps = _load_panel(path, only)
    fetcher = None
    if browser and not wayback:
        try:
            from .browser import BrowserFetcher

            fetcher = BrowserFetcher()
        except ImportError:
            typer.echo("playwright not installed: no browser fallback this run", err=True)
    conn = connect(db)
    # Archive guidance is about one request a second; live sites get one per 10 s per host.
    client = PoliteClient(delay=1.5 if wayback else 10.0)
    tally: Counter[str] = Counter()

    def show(a: registry.App, outcome: str) -> None:
        tally[outcome] += 1
        typer.echo(f"{a.app_id:<22} {outcome}")

    try:
        run_id = col.collect(
            conn, BlobStore(raw), client, apps, wayback=wayback, browser=fetcher, progress=show
        )
    finally:
        client.close()
        conn.close()
        if fetcher is not None:
            fetcher.close()
    typer.echo(f"run {run_id}: " + ", ".join(f"{k} {n}" for k, n in sorted(tally.items())))
    # About 12 of 148 sites are unreachable in a normal run; over half means our own
    # connection was down, and exit 0 would hide that from the scheduled task.
    unreached = tally["network_error"] + tally["robots_unreachable"]
    if unreached * 2 > len(apps):
        typer.echo(f"error: {unreached} of {len(apps)} sites could not be reached", err=True)
        raise typer.Exit(1)


@app.command()
def status(
    wayback: Annotated[bool, typer.Option(help="Report the archive backfill.")] = False,
    verbose: Annotated[bool, typer.Option("-v", help="List every app not in 'policy'.")] = False,
    path: RegistryOpt = DATA / "registry" / "apps.csv",
    db: DbOpt = DATA / "noticetrail.db",
) -> None:
    """Each app's state after its latest fetch, with a count per state."""
    from .db import connect
    from .pipeline import app_status

    apps = _load_panel(path)
    conn = connect(db)
    try:
        st = app_status(conn, [a.app_id for a in apps], "wayback" if wayback else "live")
    finally:
        conn.close()
    if verbose:
        for a in apps:
            if st[a.app_id] != "policy":
                typer.echo(f"{a.app_id:<22} {a.sector:<20} {st[a.app_id]}")
    counts = Counter(st.values())
    typer.echo(", ".join(f"{k} {n}" for k, n in counts.most_common()) + f" (of {len(apps)})")


ModelOpt = Annotated[str, typer.Option(help="Ollama model.")]
KindOpt = Annotated[str, typer.Option(help="Snapshot source: live or wayback.")]


@app.command()
def extract(
    model: ModelOpt = "gemma3:4b",
    kind: KindOpt = "live",
    num_ctx: Annotated[int, typer.Option(help="Context window passed to Ollama.")] = 8192,
    limit: Annotated[int, typer.Option(help="Only the first N apps (for a trial run).")] = 0,
    path: RegistryOpt = DATA / "registry" / "apps.csv",
    db: DbOpt = DATA / "noticetrail.db",
) -> None:
    """Extract fields from every section of the latest policy version of each app."""
    from .db import connect
    from .extract import extract_pending
    from .llm import OllamaModel
    from .pipeline import snapshot

    apps = _load_panel(path)
    conn = connect(db)
    try:
        versions = snapshot(conn, [a.app_id for a in apps], kind)
        # Unique versions in panel order, so --limit takes the first N apps' policies.
        hashes = list(dict.fromkeys(versions[a.app_id] for a in apps if a.app_id in versions))
        if limit:
            hashes = hashes[:limit]
        typer.echo(f"{len(versions)} apps with a policy, {len(hashes)} versions to cover")

        def show(i: int, n: int) -> None:
            if i % 25 == 0 or i == n:
                typer.echo(f"  {i}/{n} sections")

        s = extract_pending(
            conn, OllamaModel(model, num_ctx=num_ctx), num_ctx, hashes, progress=show
        )
    finally:
        conn.close()
    typer.echo(
        f"sections new {s.sections} (model calls {s.called}, no fields {s.no_fields}, "
        f"too long {s.too_long}, errors {s.errors}); already cached {s.cached}"
    )


@app.command()
def fields(
    model: ModelOpt = "gemma3:4b",
    kind: KindOpt = "live",
    num_ctx: Annotated[int, typer.Option(help="Must match the extraction run.")] = 8192,
    path: RegistryOpt = DATA / "registry" / "apps.csv",
    db: DbOpt = DATA / "noticetrail.db",
    out: Annotated[Path | None, typer.Option(help="Write one row per app to this CSV.")] = None,
) -> None:
    """Share of apps (one per policy group) whose latest policy states each field."""
    import csv

    from .db import connect
    from .extract import FIELD_NAMES, fingerprint, policy_fields
    from .llm import OllamaModel
    from .pipeline import snapshot
    from .stats import wilson

    apps = _load_panel(path)
    conn = connect(db)
    try:
        fp = fingerprint(OllamaModel(model, num_ctx=num_ctx).identity())
        versions = snapshot(conn, [a.app_id for a in apps if a.sector != "government"], kind)
        # One app per policy group, so a shared policy is counted once.
        groups: dict[str, str] = {}
        for a in apps:
            if a.app_id in versions:
                groups.setdefault(a.policy_group, a.app_id)
        rows = {app_id: policy_fields(conn, versions[app_id], fp) for app_id in groups.values()}
    finally:
        conn.close()
    n = len(rows)
    typer.echo(f"{n} policies (non-government, one per policy group), fingerprint {fp}")
    for name in FIELD_NAMES:
        k = sum(r[name].present for r in rows.values())
        e = wilson(k, n)
        typer.echo(f"  {name:<26} {k:>4}/{n}  {e.value:6.1%}  [{e.low:.1%}, {e.high:.1%}]")
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["app_id", *FIELD_NAMES])
            for app_id, r in rows.items():
                w.writerow([app_id, *(int(r[name].present) for name in FIELD_NAMES)])
        typer.echo(f"wrote {out}")


label_app = typer.Typer(no_args_is_help=True, help="Human labels for measuring the extractor.")
app.add_typer(label_app, name="label")
LABELS = DATA / "labels"


@label_app.command("sample")
def label_sample(
    path: RegistryOpt = DATA / "registry" / "apps.csv",
    db: DbOpt = DATA / "noticetrail.db",
    out: Annotated[Path, typer.Option(help="Sample file.")] = LABELS / "sample.csv",
) -> None:
    """Draw the fixed labelling sample (10 dev, 30 test) from the live snapshot. Run once."""
    import csv

    from .db import connect
    from .labels import draw_sample
    from .pipeline import snapshot

    if out.exists():
        typer.echo(f"error: {out} exists; the sample is fixed once drawn", err=True)
        raise typer.Exit(1)
    apps = _load_panel(path)
    conn = connect(db)
    try:
        versions = snapshot(conn, [a.app_id for a in apps], "live")
    finally:
        conn.close()
    sample = draw_sample(apps, set(versions))
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["app_id", "split", "version_hash"])
        for app_id, split in sample:
            w.writerow([app_id, split, versions[app_id]])
    typer.echo(f"wrote {out}: {len(sample)} policies")


def _read_sample(path: Path) -> list[dict[str, str]]:
    import csv

    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


@label_app.command("next")
def label_next(
    labeller: Annotated[str, typer.Option(help="Your name or initials.")],
    db: DbOpt = DATA / "noticetrail.db",
    sample: Annotated[Path, typer.Option(help="Sample file.")] = LABELS / "sample.csv",
    labels_file: Annotated[Path, typer.Option(help="Label file.")] = LABELS / "labels.csv",
) -> None:
    """Label the next sample policy: its text is written to data/labels/text/ to read in an
    editor; answer each field with y or n, and paste the supporting sentence for y."""
    from .db import connect
    from .extract import FIELDS
    from .labels import append_label, latest, make_label, read_labels

    done = latest(read_labels(labels_file), labeller)
    todo = [
        r for r in _read_sample(sample)
        if any((r["app_id"], f.name) not in done for f in FIELDS)
    ]  # fmt: skip
    if not todo:
        typer.echo("every sample policy is labelled")
        return
    row = todo[0]
    conn = connect(db)
    try:
        text = conn.execute(
            "SELECT text FROM version WHERE version_hash = ?", (row["version_hash"],)
        ).fetchone()[0]
    finally:
        conn.close()
    text_path = LABELS / "text" / f"{row['app_id']}.md"
    text_path.parent.mkdir(parents=True, exist_ok=True)
    text_path.write_text(text, encoding="utf-8")
    typer.echo(f"{row['app_id']} ({row['split']}): read {text_path}  [{len(todo)} left]")
    for f in FIELDS:
        if (row["app_id"], f.name) in done:
            continue
        typer.echo(f"\n{f.name}: {f.definition}")
        while True:
            answer = typer.prompt("present? [y/n/q]").strip().lower()
            if answer == "q":
                raise typer.Exit()
            if answer not in ("y", "n"):
                continue
            quote = typer.prompt("supporting sentence") if answer == "y" else ""
            try:
                lab = make_label(
                    row["app_id"], row["version_hash"], f.name, answer == "y", quote,
                    labeller, text,
                )  # fmt: skip
            except ValueError as e:
                typer.echo(f"  {e}")
                continue
            append_label(labels_file, lab)
            break


@label_app.command("score")
def label_score(
    split: Annotated[str, typer.Option(help="dev or test.")] = "test",
    labeller: Annotated[str | None, typer.Option(help="Score against one labeller.")] = None,
    model: ModelOpt = "gemma3:4b",
    num_ctx: Annotated[int, typer.Option(help="Must match the extraction run.")] = 8192,
    db: DbOpt = DATA / "noticetrail.db",
    sample: Annotated[Path, typer.Option(help="Sample file.")] = LABELS / "sample.csv",
    labels_file: Annotated[Path, typer.Option(help="Label file.")] = LABELS / "labels.csv",
    out_dir: Annotated[Path, typer.Option(help="Metrics folder.")] = DATA / "metrics",
) -> None:
    """Policy-level sensitivity, specificity and F1 per field against human labels."""
    import json

    from .db import connect
    from .extract import extract_pending, fingerprint, policy_fields
    from .labels import latest, read_labels, score_fields
    from .llm import OllamaModel

    rows = {r["app_id"]: r for r in _read_sample(sample) if r["split"] == split}
    labs = {k: v for k, v in latest(read_labels(labels_file), labeller).items() if k[0] in rows}
    if not labs:
        typer.echo(f"no labels yet for the {split} split")
        raise typer.Exit(1)
    m = OllamaModel(model, num_ctx=num_ctx)
    conn = connect(db)
    try:
        hashes = sorted({rows[a]["version_hash"] for a, _ in labs})
        extract_pending(conn, m, num_ctx, hashes)  # no-op when already extracted
        fp = fingerprint(m.identity())
        fields_by_app = {
            a: policy_fields(conn, rows[a]["version_hash"], fp) for a in {a for a, _ in labs}
        }
    finally:
        conn.close()
    gold = {k: v.value for k, v in labs.items()}
    pred = {(a, f): fv.present for a, fs in fields_by_app.items() for f, fv in fs.items()}
    scores = score_fields(gold, pred)
    typer.echo(f"{'field':<26} {'n':>3} {'sens':>6} {'spec':>6} {'F1':>6}")
    for s in scores:
        typer.echo(f"{s.field:<26} {s.n:>3} {s.sensitivity:6.2f} {s.specificity:6.2f} {s.f1:6.2f}")
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"extractor-{split}-{model.replace(':', '_')}.json"
    out.write_text(
        json.dumps(
            {
                "split": split,
                "model": model,
                "fingerprint": fp,
                "policies": len(fields_by_app),
                "fields": {
                    s.field: {"n": s.n, "tp": s.tp, "fp": s.fp, "fn": s.fn, "tn": s.tn}
                    for s in scores
                },
            },
            indent=2,
        )
    )
    typer.echo(f"wrote {out}")


@app.command()
def compare(
    model: ModelOpt = "gemma3:4b",
    num_ctx: Annotated[int, typer.Option(help="Must match the extraction run.")] = 8192,
    path: RegistryOpt = DATA / "registry" / "apps.csv",
    db: DbOpt = DATA / "noticetrail.db",
    metrics: Annotated[Path, typer.Option(help="Extractor error rates, if measured.")] = (
        DATA / "metrics" / "extractor-test-gemma3_4b.json"
    ),
    out: Annotated[Path, typer.Option(help="Markdown report.")] = (
        DATA / "reports" / "before-vs-now.md"
    ),
) -> None:
    """Pre-Rules archive copies vs the latest live policies, on the same apps."""
    from collections import Counter as C

    from .changes import policy_lines
    from .db import connect
    from .extract import DONE_SQL, fingerprint
    from .llm import OllamaModel
    from .pipeline import app_status, snapshot
    from .report import compare as do_compare
    from .report import load_metrics, render

    apps = _load_panel(path)
    ids = [a.app_id for a in apps]
    fp = fingerprint(OllamaModel(model, num_ctx=num_ctx).identity())
    conn = connect(db)
    try:
        before, after = snapshot(conn, ids, "wayback"), snapshot(conn, ids, "live")
        coverage = {
            f"live {k}": v for k, v in C(app_status(conn, ids, "live").values()).most_common()
        } | {
            f"archive {k}": v for k, v in C(app_status(conn, ids, "wayback").values()).most_common()
        }
        hashes = sorted(set(before.values()) | set(after.values()))
        missing = 0
        if hashes:
            # DONE_SQL's parameter (the fingerprint) comes first in its subquery.
            missing = conn.execute(
                f"""SELECT COUNT(DISTINCT s.section_hash) FROM section s
                    WHERE NOT EXISTS ({DONE_SQL})
                    AND s.version_hash IN ({",".join("?" * len(hashes))})""",
                [fp, *hashes],
            ).fetchone()[0]
        if missing:
            typer.echo(f"error: {missing} sections not extracted or failed; run `noticetrail "
                       "extract` for live and --kind wayback", err=True)  # fmt: skip
            raise typer.Exit(1)
        rates = load_metrics(metrics, fp)
        if metrics.exists() and rates is None:
            typer.echo(f"warning: {metrics} was measured under another fingerprint; rerun "
                       "`noticetrail label score`. Shares stay raw.", err=True)  # fmt: skip
        panel, rows = do_compare(conn, apps, before, after, fp, rates)

        def version_text(vhash: str) -> str:
            row = conn.execute("SELECT text FROM version WHERE version_hash = ?", (vhash,))
            return str(row.fetchone()[0])

        policy_changed = sum(
            before[a.app_id] != after[a.app_id]
            and bool(policy_lines(version_text(before[a.app_id]), version_text(after[a.app_id])))
            for a in panel
        )
    finally:
        conn.close()
    text = render(
        panel, rows, "Privacy notices before the DPDP Rules and now",
        "the Internet Archive copy closest to 1 Oct 2025 (1 Aug – 12 Nov 2025)",
        "the latest live fetch", coverage, fp, model,
        unchanged=sum(before[a.app_id] == after[a.app_id] for a in panel),
        policy_changed=policy_changed,
    )  # fmt: skip
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    typer.echo(text)


@app.command("bench-opp115")
def bench_opp115(
    split: Annotated[str, typer.Option(help="dev (prompt work) or test (held out).")] = "dev",
    model: ModelOpt = "gemma3:4b",
    corpus: Annotated[Path, typer.Option(help="OPP-115 zip.")] = (
        DATA / "external" / "opp115" / "OPP-115_v1_0.zip"
    ),
    db: Annotated[Path, typer.Option(help="Benchmark cache.")] = DATA / "bench.db",
    out_dir: Annotated[Path, typer.Option(help="Metrics folder.")] = DATA / "metrics",
) -> None:
    """Score Group A category labels against OPP-115's expert labels."""
    import json
    import sqlite3

    from . import categorize, opp115
    from .llm import OllamaModel

    if split not in ("dev", "test"):
        raise typer.BadParameter("split must be dev or test")
    policies = opp115.load(corpus)
    dev, test = opp115.split(list(policies))
    segments = [s for pid in (dev if split == "dev" else test) for s in policies[pid] if s.text]
    typer.echo(f"{split}: {len({s.policy for s in segments})} policies, {len(segments)} segments")
    conn = sqlite3.connect(db)
    m = OllamaModel(model)

    def show(i: int, n: int) -> None:
        if i % 100 == 0 or i == n:
            typer.echo(f"  {i}/{n} new segments")

    try:
        labels = categorize.label_all(conn, m, [s.text for s in segments], progress=show)
        fp = categorize.fingerprint(m.identity())
    finally:
        conn.close()
    gold, pred = [], []
    for s in segments:
        p = labels[s.text]
        if p is not None:
            gold.append(s.labels)
            pred.append(p)
    failed = len(segments) - len(pred)
    scores = categorize.score(gold, pred)
    typer.echo(f"{'category':<38} {'support':>7} {'P':>6} {'R':>6} {'F1':>6}")
    for sc in scores:
        typer.echo(
            f"{sc.category:<38} {sc.support:>7} {sc.precision:6.2f} {sc.recall:6.2f} {sc.f1:6.2f}"
        )
    macro = sum(sc.f1 for sc in scores) / len(scores)
    typer.echo(f"macro F1 {macro:.3f}; failed calls {failed}")
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"opp115-{split}-{model.replace(':', '_')}.json"
    out.write_text(
        json.dumps(
            {
                "split": split,
                "model": model,
                "fingerprint": fp,
                "threshold": "0.75",
                "segments": len(segments),
                "failed_calls": failed,
                "macro_f1": macro,
                "per_category": [sc.__dict__ for sc in scores],
            },
            indent=2,
        )
    )
    typer.echo(f"wrote {out}")


@app.command()
def parse(db: DbOpt = DATA / "noticetrail.db", raw: RawOpt = DATA / "raw") -> None:
    """Turn stored pages into versions and sections (only pages not parsed yet)."""
    from .db import connect
    from .pipeline import SHORT_TEXT, parse_pending
    from .store import BlobStore

    conn = connect(db)
    try:
        s = parse_pending(conn, BlobStore(raw))
    finally:
        conn.close()
    typer.echo(
        f"parsed {s.parsed} (under {SHORT_TEXT} chars: {s.short}, failed: {s.failed}), "
        f"already parsed {s.skipped}"
    )


ask_app = typer.Typer(no_args_is_help=True, help="Score search and answers on question sets.")
app.add_typer(ask_app, name="exam")
ASK = DATA / "ask"
AnswererOpt = Annotated[str, typer.Option("--answerer", help="Ollama model that answers.")]
CpuOpt = Annotated[bool, typer.Option("--cpu", help="Keep the models off the graphics card.")]
SplitOpt = Annotated[str, typer.Option(help="dev or test. Settle everything on dev first.")]


@contextmanager
def _desk(
    db: Path, path: Path, answerer: str, cpu: bool, day: str, second_look: bool = True
) -> Iterator[Desk]:
    """The database, the facts as the extractor recorded them, and the model."""
    from .ask import Desk
    from .db import connect
    from .extract import fingerprint
    from .facts import load, snapshots
    from .llm import OllamaModel
    from .search import history

    apps = _load_panel(path)
    conn = connect(db)
    try:
        seen = history(conn)
        fp = fingerprint(OllamaModel("gemma3:4b").identity())
        yield Desk(
            conn,
            apps,
            seen,
            load(conn, apps, snapshots(conn, seen, day, fp), fp),
            # Only qwen3 thinks aloud, and that would come before the JSON.
            OllamaModel(answerer, gpu=not cpu, think=False if "qwen3" in answerer else None),
            second_look=second_look,
        )
    finally:
        conn.close()


@app.command()
def ask(
    question: str,
    as_of: Annotated[str, typer.Option(help="Read the policy as it stood on this day.")] = "",
    answerer: AnswererOpt = "qwen3:4b",
    cpu: CpuOpt = False,
    path: RegistryOpt = DATA / "registry" / "apps.csv",
    db: DbOpt = DATA / "noticetrail.db",
) -> None:
    """Answer a question from one app's policy, with its quote, or from the table of facts."""
    day = as_of or dt.date.today().isoformat()
    try:
        dt.date.fromisoformat(day)
    except ValueError:
        typer.echo("error: --as-of must be a date like 2025-12-31", err=True)
        raise typer.Exit(1) from None
    with _desk(db, path, answerer, cpu, day) as desk:
        a = desk.ask(question, day)
    if a.table is not None:
        typer.echo(f"{', '.join(a.table.columns)}\n{a.text}")
    else:
        typer.echo(a.text or f"No answer. {a.refused}")
    for q in a.quotes:
        typer.echo(f'\n  "{q.text}"\n  {q.heading or "(no heading)"} [{q.section_hash[:12]}]')
    if a.seen_on:
        typer.echo(f"  {a.app_id}, policy seen on {a.seen_on}")
    if a.sql:
        typer.echo(f"\nSQL: {a.sql}")
        typer.echo("Facts were read out of the policies by a small model; some are wrong.")


@app.command()
def serve(
    cpu: CpuOpt = False,
    path: RegistryOpt = DATA / "registry" / "apps.csv",
    db: DbOpt = DATA / "noticetrail.db",
) -> None:
    """Offer the policies and the facts to an assistant as two read-only tools (MCP, stdio)."""
    from .server import build

    with _desk(db, path, "gemma3:4b", cpu, dt.date.today().isoformat()) as desk:
        build(desk).run()


@ask_app.command("search")
def exam_search(
    split: SplitOpt = "dev",
    cpu: CpuOpt = False,
    path: RegistryOpt = DATA / "registry" / "apps.csv",
    db: DbOpt = DATA / "noticetrail.db",
) -> None:
    """How often the section with the answer is among the first k found."""
    from .recall import measure, read_questions
    from .search import ollama_embedder

    asked = [q for q in read_questions(ASK / "questions.csv") if q.split == split]
    with _desk(db, path, "gemma3:4b", cpu, dt.date.today().isoformat()) as desk:
        rows = measure(desk.conn, desk.seen, asked, ollama_embedder(gpu=not cpu))
    ks = list(rows[0].hits)
    typer.echo(f"{rows[0].n} questions of {split}\n| where | ranked by | " + " | ".join(
        f"top {k}" for k in ks) + " |\n|---|---|" + "---|" * len(ks))  # fmt: skip
    for r in rows:
        shares = " | ".join(f"{r.at(k):.0%}" for k in ks)
        typer.echo(f"| {r.scope} | {r.method} | {shares} |")


@ask_app.command("answers")
def exam_answers(
    kind: Annotated[str, typer.Argument(help="policy or facts")],
    split: SplitOpt = "dev",
    answerer: AnswererOpt = "qwen3:4b",
    cpu: CpuOpt = False,
    second_look: Annotated[bool, typer.Option(help="Ask whether the quote is enough.")] = True,
    limit: Annotated[int, typer.Option(help="Only the first n questions.")] = 0,
    path: RegistryOpt = DATA / "registry" / "apps.csv",
    db: DbOpt = DATA / "noticetrail.db",
) -> None:
    """Answer every question of a set and grade the answers. Stops and goes on safely."""
    from . import exam
    from .recall import read_questions

    if kind not in ("policy", "facts") or split not in ("dev", "test"):
        typer.echo("error: use policy or facts, and dev or test", err=True)
        raise typer.Exit(1)
    # The counting answers hold for the facts as they stood on this day.
    with _desk(db, path, answerer, cpu, "2026-11-17", second_look) as desk:
        asked: list[Any]
        if kind == "policy":
            asked = [q for q in read_questions(ASK / "questions.csv") if q.split == split]
            answer: Any = exam.policy_answerer(desk)
        else:
            asked = [q for q in exam.read_counting(ASK / "counting.csv") if q.split == split]
            answer = exam.facts_answerer(desk.facts, desk.model)
        look = "" if second_look or kind == "facts" else "-one-look"
        out = ASK / "results" / f"{kind}-{split}-{answerer.replace(':', '_')}{look}.jsonl"
        rows = exam.sit(
            out,
            asked[: limit or None],
            answer,
            exam.setup_of(desk.model, kind, desk.top, second_look),
            lambda i, id, grade: typer.echo(f"{i}/{len(asked)} {id} {grade}", err=True),
        )
    typer.echo(exam.summary(rows))
