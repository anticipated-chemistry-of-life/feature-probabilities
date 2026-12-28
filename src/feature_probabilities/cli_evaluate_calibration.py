"""``evaluate-calibration``: held-out comparison of ways to weight a Feature's candidates.

Fetches the Training molecules first (`training_molecules`, a download on the
first run only), so a problem with them shows before the long part. Then reads
the ground-truth rows `fit-kde` reads (`cli_fit_kde.ground_truth_select`) with
the inputs only the conditional logit needs, cross-validates the likelihood
ratio, the conditional logit and the reduced logit
(`calibration_eval.evaluate_calibration`, issues #38 and #82) and prints them
side by side to stdout, per Ionization mode and for seen and unseen Features
apart, with the fitted rho (the likelihood ratio's unknown weight per
candidate) and where each unseen held-out truth sits under the likelihood ratio
and the conditional logit (above, on or below y = x). It ends with whether the
conditional logit passes the two checks for switching calibration to it, which
does not change the exit status. Everything is fitted on
unseen Features only. The DB is opened read-only, and no artifact or
`kde_models` row is written. The only files written are the cached training
structures and, with `--plot PATH`, that one file: the truth points of each
Ionization mode against the identity line, in the format named by the file
extension (:func:`truth_points_figure`).

Exits non-zero with a clear message if the DB holds no ground truth yet,
telling the operator to run `generate-groundtruth` first, or if a Feature lacks
an input of the conditional logit, naming the Feature.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path

import click
from matplotlib.backend_bases import FigureCanvasBase
from matplotlib.figure import Figure
from sqlalchemy.orm import Session
from tqdm import tqdm

from feature_probabilities.calibration_eval import (
    BOOTSTRAP_RESAMPLES,
    FOLDS,
    RANK_1_TOLERANCE,
    CalibrationReport,
    EvaluationRow,
    IdentityShares,
    MassBandStats,
    MethodReport,
    ModeReport,
    NoUsableUnseenFeaturesError,
    PopulationReport,
    ReliabilityBin,
    TooFewMoleculesError,
    TruthPoint,
    eval_features,
    evaluate_calibration,
)
from feature_probabilities.cli_fit_kde import (
    NoGroundTruthDataError,
    ground_truth_select,
)
from feature_probabilities.config import (
    DEFAULT_CONFIG_PATH,
    ConfigError,
    load_config,
    training_structure_checksums,
)
from feature_probabilities.kde import IONIZATION_MODES
from feature_probabilities.logit import LogitNotConvergedError, MissingLogitInputError
from feature_probabilities.schema import (
    FormulaCandidate,
    OutdatedDatabaseError,
    open_database_read_only,
)
from feature_probabilities.training_molecules import (
    TRAINING_STRUCTURES_CACHE_DIR,
    TrainingStructuresError,
    fetch_training_molecules,
)

#: Every error this CLI's `main` treats as a clean, actionable failure
#: rather than a raw traceback.
_CLICK_EXCEPTION_ERRORS = (
    ConfigError,
    LogitNotConvergedError,
    MissingLogitInputError,
    NoGroundTruthDataError,
    NoUsableUnseenFeaturesError,
    OutdatedDatabaseError,
    TooFewMoleculesError,
    TrainingStructuresError,
)

_NO_GROUND_TRUTH = (
    "No ground-truth rows found in the database. "
    "Run generate-groundtruth first to populate ground-truth data."
)

_LABEL_WIDTH = 36
_COLUMN_WIDTH = 28
_SHARES_COLUMN_WIDTH = 12


def _read_evaluation_rows(session: Session) -> list[EvaluationRow]:
    """The rows `fit-kde` reads, each with the conditional logit's inputs."""
    stmt = ground_truth_select().add_columns(FormulaCandidate.sirius_score_normalized)
    return [
        EvaluationRow(
            feature_id=feature.feature_id,
            candidate_inchikey=molecule.inchikey,
            true_inchikey=feature.true_inchikey,
            adduct=adduct,
            ionization_mode=sirius_run.ionization_mode,
            ion_mass=feature.ion_mass,
            csi_score=annotation.csi_score,
            rank=annotation.rank,
            formula_candidate_score=formula_candidate_score,
            confidence_score_exact=feature.confidence_score_exact,
            confidence_score_approximate=feature.confidence_score_approximate,
            expansive_search_state=feature.expansive_search_state,
        )
        for (
            feature,
            annotation,
            molecule,
            sirius_run,
            adduct,
            formula_candidate_score,
        ) in session.execute(stmt).all()
    ]


def _read_ground_truth(db_path: str) -> list[EvaluationRow]:
    """The ground-truth rows of the DB at `db_path`, opened read-only.

    Raises:
        NoGroundTruthDataError: the DB file does not exist.
        OutdatedDatabaseError: the DB does not have the current layout.
    """
    if not Path(db_path).exists():
        raise NoGroundTruthDataError(_NO_GROUND_TRUTH)
    engine = open_database_read_only(db_path)
    try:
        with Session(engine) as session:
            return _read_evaluation_rows(session)
    finally:
        engine.dispose()


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def _row(label: str, *cells: str, width: int = _COLUMN_WIDTH) -> str:
    """`label` then each cell in its own column, always separated by a space."""
    return (
        f"{label:<{_LABEL_WIDTH}}" + "".join(f"{cell:<{width}}" for cell in cells)
    ).rstrip()


def _weightings(report: PopulationReport) -> dict[str, MethodReport]:
    """The methods that yield posteriors by column header, in column order."""
    return {
        "likelihood ratio": report.likelihood_ratio,
        "conditional logit": report.conditional_logit,
        "reduced logit": report.reduced_logit,
    }


def _metric_rows(report: PopulationReport) -> list[str]:
    sirius = report.sirius
    methods = _weightings(report).values()

    def each(label: str, field: str, *, sirius_value: float | None = None) -> str:
        return _row(
            label,
            *(_fmt(getattr(method, field)) for method in methods),
            _fmt(sirius_value),
        )

    return [
        each("top-1 accuracy", "top_1", sirius_value=sirius.top_1),
        each("top-5 accuracy", "top_5", sirius_value=sirius.top_5),
        each("rank-1 candidate, mean posterior", "mean_rank_1_posterior"),
        _row(
            "rank-1 candidate, fraction correct",
            *[_fmt(sirius.rank_1_correct)] * (len(methods) + 1),
        ),
        each("mean Unknown-molecule posterior", "mean_unknown_posterior"),
        each("median Unknown-molecule posterior", "median_unknown_posterior"),
        each("held-out log-loss", "log_loss"),
    ]


def _reliability_cell(bin_: ReliabilityBin) -> str:
    if bin_.count == 0:
        return "0"
    return f"{bin_.count} / {_fmt(bin_.mean_posterior)} / {_fmt(bin_.fraction_correct)}"


def _reliability_rows(methods: Iterable[MethodReport]) -> list[str]:
    return [
        _row(
            f"[{bins[0].lower:.1f}, {bins[0].upper:.1f}"
            + ("]" if bins[0].upper == 1.0 else ")"),
            *(_reliability_cell(bin_) for bin_ in bins),
        )
        for bins in zip(*(method.reliability for method in methods), strict=True)
    ]


def _shares_rows(shares: dict[str, IdentityShares]) -> list[str]:
    return [
        _row(
            key,
            str(row.n),
            str(row.n_non_finite),
            _fmt(row.above),
            _fmt(row.on),
            _fmt(row.below),
            width=_SHARES_COLUMN_WIDTH,
        )
        for key, row in shares.items()
    ]


def _band_label(band: MassBandStats) -> str:
    if band.lower is None:
        return f"<{band.upper:g}"
    if band.upper is None:
        return f">={band.lower:g}"
    return f"{band.lower:g}-{band.upper:g}"


def _mass_band_lines(bands: Sequence[MassBandStats]) -> list[str]:
    """One table per Ionization mode, in the order `bands` first names them."""
    lines: list[str] = []
    for mode in dict.fromkeys(band.ionization_mode for band in bands):
        lines += [
            "",
            f"Mass bands, {mode} mode:",
            _row(
                "band (Da)",
                "n",
                "mean g1/g0",
                "max ln(g1/g0)",
                width=_SHARES_COLUMN_WIDTH + 2,
            ),
            *(
                _row(
                    _band_label(band),
                    str(band.n),
                    _fmt(band.mean_ratio),
                    _fmt(band.max_log_ratio),
                    width=_SHARES_COLUMN_WIDTH + 2,
                )
                for band in bands
                if band.ionization_mode == mode
            ),
        ]
    return lines


def _population_lines(name: str, mode: str, report: PopulationReport) -> list[str]:
    """One population's metrics and reliability table."""
    share = report.unlisted_share
    weightings = _weightings(report)
    return [
        (
            f"{name} Features, {mode} mode: {report.n_features} ({report.n_listed} "
            f"with a correct assignment, {report.n_unlisted} without)"
        ),
        (
            "Features without a correct assignment (truth not in Top-k): "
            + ("n/a" if share is None else f"{100 * share:.1f} %")
        ),
        "",
        _row("", *weightings, "SIRIUS ranking"),
        *_metric_rows(report),
        "",
        (
            "Reliability over held-out candidate rows "
            "(count / mean posterior / fraction correct):"
        ),
        _row("posterior bin", *weightings),
        *_reliability_rows(weightings.values()),
        "",
    ]


def _mode_lines(report: ModeReport) -> list[str]:
    """One Ionization mode's fitted rho, then its unseen and its seen Features."""
    mode = report.ionization_mode
    return [
        f"Ionization mode: {mode}",
        "",
        "The likelihood ratio's rho, fitted on the unseen training Features of each fold:",
        *(
            _row(f"fold {fold}", f"rho {rho:.4g}")
            for fold, rho in enumerate(report.fold_rho, start=1)
        ),
        "",
        *_population_lines("Unseen", mode, report.unseen),
        *_population_lines("Seen", mode, report.seen),
    ]


def _rho_lines(report: CalibrationReport) -> list[str]:
    return [
        (
            "Fitted rho: the likelihood ratio weighs the Unknown molecule as rho times "
            "the number of the Feature's candidates."
        ),
        *(
            _row(f"rho, {mode.ionization_mode} mode", f"{mode.rho:.4g}")
            for mode in report.modes
        ),
        _row("rho, both modes", f"{report.pooled_rho:.4g}"),
        (
            "These are fitted on all unseen held-out Features and are not used in the "
            "comparison, which uses each mode's rho per fold above. The value for both "
            "modes is for the MRF. Read it as a lower bound for field data, not an "
            "estimate: ground truth structures are library compounds, which SIRIUS's "
            "structure databases are more likely to contain."
        ),
        "",
    ]


def _mode_check_rows(report: ModeReport) -> list[str]:
    """Both checks of one Ionization mode: pass or FAIL, then the numbers behind it."""

    def row(check: int, passes: bool, numbers: str) -> str:
        label = f"check {check}, {report.ionization_mode} mode"
        return _row(label, f"{'pass' if passes else 'FAIL'}  {numbers}")

    difference = report.log_loss_difference
    unseen = report.unseen
    return [
        row(
            1,
            report.log_loss_check_passes,
            f"difference {difference.mean:.4g}, 95% interval "
            f"[{difference.lower:.4g}, {difference.upper:.4g}]",
        ),
        row(
            2,
            report.rank_1_check_passes,
            f"mean posterior {_fmt(unseen.conditional_logit.mean_rank_1_posterior)}, "
            f"fraction correct {_fmt(unseen.sirius.rank_1_correct)}, "
            f"gap {report.rank_1_gap:+.4g}",
        ),
    ]


def _check_lines(report: CalibrationReport) -> list[str]:
    """Both checks for switching calibration, per Ionization mode, and the verdict."""
    return [
        (
            "Checks for switching calibration from the likelihood ratio to the "
            "conditional logit, over unseen held-out Features:"
        ),
        (
            "Check 1: the 95% interval of the log-loss difference (conditional logit "
            f"minus likelihood ratio), from {BOOTSTRAP_RESAMPLES} bootstrap resamples "
            "of the true InChIKeys, lies entirely below zero."
        ),
        (
            "Check 2: the conditional logit's mean rank-1 posterior is within "
            f"{RANK_1_TOLERANCE:g} of the fraction of rank-1 candidates that is correct."
        ),
        *(row for mode in report.modes for row in _mode_check_rows(mode)),
        (
            "The conditional logit wins: both checks pass in both Ionization modes."
            if report.conditional_logit_wins
            else "The conditional logit does not win: that takes both checks passing "
            "in both Ionization modes."
        ),
        "Whether to switch calibration stays a human decision.",
    ]


def format_report(report: CalibrationReport, *, seed: int) -> str:
    """Every method side by side, per Ionization mode and population, then what spans the modes."""
    return "\n".join(
        [
            f"Held-out evaluation, {report.folds} folds, seed {seed}.",
            (
                "A Feature is seen when its true structure is a Training molecule "
                "(on one of SIRIUS's published lists of CSI:FingerID training "
                "structures), unseen otherwise. Nothing is fitted on seen Features."
            ),
            "",
            *(line for mode in report.modes for line in _mode_lines(mode)),
            *_rho_lines(report),
            (
                "Truth position over unseen Features, conditional logit against "
                "likelihood ratio (above y = x: the conditional logit puts the truth "
                "closer to the top):"
            ),
            _row(
                "Ionization mode",
                "n",
                "non-finite",
                "above",
                "on",
                "below",
                width=_SHARES_COLUMN_WIDTH,
            ),
            *_shares_rows(report.identity_shares),
            "",
            (
                "Held-out incorrect rows of unseen Features by ion-mass band "
                "(the mean of g1/g0 should be about 1):"
            ),
            *_mass_band_lines(report.mass_bands),
            "",
            *_check_lines(report),
        ]
    )


#: Axis limits when no truth point is finite.
_EMPTY_AXIS_LIMITS = (-1.0, 0.0)
#: Share of the finite points' span added on each side of the axes.
_AXIS_PAD_SHARE = 0.05
#: Padding when every finite coordinate is equal, so the span is 0.
_ZERO_SPAN_PAD = 0.5


def _axis_limits(points: Sequence[TruthPoint]) -> tuple[float, float]:
    """Shared limits over every finite point's coordinates, padded on each side."""
    values = [v for p in points if p.is_finite for v in (p.x, p.y)]
    if not values:
        return _EMPTY_AXIS_LIMITS
    low, high = min(values), max(values)
    pad = _AXIS_PAD_SHARE * (high - low) or _ZERO_SPAN_PAD
    return low - pad, high + pad


def truth_points_figure(points: Sequence[TruthPoint]) -> Figure:
    """One panel per Ionization mode: each truth point against the identity line y = x.

    Both axes of every panel are linear with the same limits, set from the
    finite points of all modes; non-finite points are left out. A mode with no
    finite point gets an empty panel titled "no data". Built on a bare
    :class:`~matplotlib.figure.Figure`, so no interactive backend is involved.
    """
    low, high = _axis_limits(points)
    figure = Figure(figsize=(5 * len(IONIZATION_MODES), 5), layout="constrained")
    for ax, mode in zip(
        figure.subplots(1, len(IONIZATION_MODES)), IONIZATION_MODES, strict=True
    ):
        finite = [p for p in points if p.ionization_mode == mode and p.is_finite]
        ax.plot([low, high], [low, high], color="grey", linewidth=1, label="y = x")
        if finite:
            ax.scatter([p.x for p in finite], [p.y for p in finite], s=8, alpha=0.5)
            ax.set_title(f"{mode}, unseen Features (n = {len(finite)})")
        else:
            ax.set_title(f"{mode}: no data")
        ax.set_xlim(low, high)
        ax.set_ylim(low, high)
        ax.set_aspect("equal")
        ax.set_xlabel("ln(likelihood ratio / best likelihood ratio)")
        ax.set_ylabel("conditional logit: score less the best score")
        ax.legend(loc="upper left")
    return figure


def _plot_format(path: Path) -> str:
    """The figure format `path`'s extension names, e.g. ``png``."""
    return path.suffix[1:].lower()


def _check_plot_path(
    _ctx: click.Context, _param: click.Parameter, value: Path | None
) -> Path | None:
    """Reject, before any work, a path whose extension names no figure format."""
    if value is None:
        return None
    formats = FigureCanvasBase.get_supported_filetypes()
    if _plot_format(value) not in formats:
        raise click.BadParameter(
            f"{value} needs a figure format extension, one of: "
            + ", ".join(f".{ext}" for ext in sorted(formats))
        )
    return value


@click.command()
@click.option(
    "--config",
    "config_path",
    type=click.Path(path_type=Path),
    default=None,
    help=f"Path to the TOML config file (default: {DEFAULT_CONFIG_PATH}).",
)
@click.option(
    "--db",
    "db_path",
    type=str,
    default=None,
    help="Override the config's db_path.",
)
@click.option(
    "--seed",
    type=int,
    default=0,
    show_default=True,
    help="Seed of the fold assignment, the incorrect-row subsample and the bootstrap.",
)
@click.option(
    "--plot",
    "plot_path",
    type=click.Path(path_type=Path, dir_okay=False),
    default=None,
    callback=_check_plot_path,
    help=(
        "Write the unseen Features' truth points against y = x, one panel per Ionization mode, "
        "to this file; the extension sets the format (.png, .pdf, .svg, ...)."
    ),
)
def main(
    config_path: Path | None, db_path: str | None, seed: int, plot_path: Path | None
) -> None:
    """Compare the likelihood ratio with the conditional and the reduced logit on held-out ground truth.

    Ends with whether the conditional logit passes the two checks for
    switching calibration to it; the exit status does not depend on it.
    """
    try:
        config = load_config(
            config_path if config_path is not None else DEFAULT_CONFIG_PATH,
            overrides={"db_path": db_path},
        )
        training_molecules = fetch_training_molecules(
            training_structure_checksums(config), TRAINING_STRUCTURES_CACHE_DIR
        )
        features = eval_features(_read_ground_truth(config.db_path), training_molecules)
        if not features:
            raise NoGroundTruthDataError(_NO_GROUND_TRUTH)
        total_rows = FOLDS * sum(len(f.candidates) for f in features)
        with tqdm(total=total_rows, unit="row", desc="Scoring candidates") as bar:
            report = evaluate_calibration(features, seed=seed, progress=bar.update)
    except _CLICK_EXCEPTION_ERRORS as exc:
        raise click.ClickException(str(exc)) from exc

    click.echo(format_report(report, seed=seed))
    if plot_path is not None:
        try:
            truth_points_figure(report.truth_points).savefig(
                plot_path, format=_plot_format(plot_path)
            )
        except OSError as exc:
            raise click.ClickException(
                f"Cannot write --plot {plot_path}: {exc}"
            ) from exc


if __name__ == "__main__":
    main()
