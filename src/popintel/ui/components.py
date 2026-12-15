"""Shared UI constants, formatting helpers, provenance strips, and pure Plotly chart builders.

All Plotly figures use ``template="plotly_white"`` with a bright, high-contrast
palette so estimated (solid, <= 2023) vs. projected/simulated (dashed + shaded, >= 2024)
distinctions, age-sex pyramids, and momentum bars are immediately legible.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from popintel.ui.api_client import ApiClientError

# ---------------------------------------------------------------------------
# UI-local constants mirrored from configs/modeling.yaml & docs/UI_SPEC.md
# (Zero imports from popintel.config / popintel.simulation to keep UI decoupled)
# ---------------------------------------------------------------------------

HISTORICAL_CUTOFF_YEAR = 2023
PROJECTION_START_YEAR = 2024
DATA_MIN_YEAR = 1950
DATA_MAX_YEAR = 2100

PLOTLY_TEMPLATE = "plotly_white"

PALETTE: dict[str, str] = {
    "navy": "#1B365D",
    "teal": "#0F766E",
    "amber": "#D95F02",
    "crimson": "#B91C1C",
    "indigo": "#4338CA",
    "slate": "#475569",
    "ink": "#0F172A",
    "muted_ink": "#475569",
    "grid": "#E2E8F0",
    "projection_band": "rgba(217, 95, 2, 0.09)",
    "simulation_band": "rgba(15, 118, 110, 0.08)",
    "female_fill": "#0F766E",
    "male_fill": "#1B365D",
    "female_proj_fill": "rgba(15, 118, 110, 0.35)",
    "male_proj_fill": "rgba(27, 54, 93, 0.35)",
}


@dataclass(frozen=True)
class SimulatorBounds:
    """Simulator control bounds matching configs/modeling.yaml cohort_simulator.input_bounds."""

    horizon_min: int = 1
    horizon_max: int = 75
    horizon_default: int = 30
    tfr_min: float = 0.5
    tfr_max: float = 8.0
    convergence_min: int = 1
    convergence_max: int = 50
    convergence_default: int = 15
    e0_delta_min: float = -10.0
    e0_delta_max: float = 15.0
    e0_delta_default: float = 0.0
    migration_mult_min: float = -2.0
    migration_mult_max: float = 5.0
    migration_mult_default: float = 1.0
    migration_shock_min: float = -5_000_000.0
    migration_shock_max: float = 5_000_000.0
    migration_shock_default: float = 0.0


SIM_BOUNDS = SimulatorBounds()

SOURCE_BADGE_LABELS: dict[str, str] = {
    "un_wpp_2024": "UN WPP 2024",
    "world_bank_wdi": "World Bank WDI",
    "leslie_cohort_sim": "Leslie Cohort Sim",
    "popintel_ml": "PopIntel ML",
    "popintel_rag": "PopIntel RAG",
    "popintel_agent": "PopIntel Agent",
}

INDICATOR_LABELS: dict[str, tuple[str, str]] = {
    "population_total": ("Total Population", "persons"),
    "population_jan1": ("Total Population (Jan 1)", "persons"),
    "tfr": ("Total Fertility Rate (TFR)", "births per woman"),
    "median_age": ("Median Age", "years"),
    "life_expectancy_both": ("Life Expectancy at Birth", "years"),
    "dependency_ratio_total": ("Total Dependency Ratio", "per 100 working-age (15-64)"),
    "crude_birth_rate": ("Crude Birth Rate", "per 1,000 population"),
    "crude_death_rate": ("Crude Death Rate", "per 1,000 population"),
    "net_migration_rate_per_1000": ("Net Migration Rate", "per 1,000 population"),
    "urban_population_pct": ("Urban Population Share (WB)", "% of total population"),
    "gdp_per_capita_ppp_const": ("GDP per Capita PPP (WB)", "constant 2021 int$"),
    "under5_mortality_per_1000": ("Under-5 Mortality (WB)", "per 1,000 live births"),
    "wb_population_total": ("WB Total Population (UN-derived)", "persons"),
    "wb_tfr": ("WB Total Fertility Rate (UN-derived)", "births per woman"),
}


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------


def format_population(value: float | None) -> str:
    """Format a person count cleanly (e.g., 247.50M, 1.43B, 845,200)."""
    if value is None:
        return "N/A"
    abs_val = abs(value)
    sign = "-" if value < 0 else ""
    if abs_val >= 1_000_000_000:
        return f"{sign}{abs_val / 1_000_000_000:.2f}B"
    if abs_val >= 1_000_000:
        return f"{sign}{abs_val / 1_000_000:.2f}M"
    if abs_val >= 10_000:
        return f"{sign}{abs_val / 1_000:.1f}K"
    return f"{value:,.0f}"


def format_signed_population(value: float | None) -> str:
    """Format a signed person delta with explicit '+' for positive values."""
    if value is None:
        return "N/A"
    prefix = "+" if value > 0 else ""
    return f"{prefix}{format_population(value)}"


def format_number(value: float | None, *, decimals: int = 2, suffix: str = "") -> str:
    """Format a scalar indicator value cleanly."""
    if value is None:
        return "N/A"
    return f"{value:,.{decimals}f}{suffix}"


def format_source_badges(source_ids: list[str] | tuple[str, ...]) -> list[str]:
    """Translate raw source_id tokens into human-readable provenance badges."""
    badges: list[str] = []
    for sid in source_ids:
        label = SOURCE_BADGE_LABELS.get(sid, sid)
        if label not in badges:
            badges.append(label)
    return badges


def country_option_label(country: dict[str, Any]) -> str:
    """Render a consistent country selectbox label: 'Pakistan (PAK)'."""
    return f"{country.get('country_name', 'Unknown')} ({country.get('iso3', '???')})"


# ---------------------------------------------------------------------------
# Streamlit error & provenance banners
# ---------------------------------------------------------------------------


def render_api_error(exc: ApiClientError) -> None:
    """Display a typed API error with actionable guidance (never a raw traceback)."""
    st.error(f"API error `{exc.code}`: {exc.message}")
    if exc.code == "not_ready":
        msg_upper = exc.message.upper()
        is_llm_config = (
            "provider" in exc.details
            or "API_KEY" in msg_upper
            or "OLLAMA" in msg_upper
            or "LLM" in msg_upper
        )
        if is_llm_config:
            st.info(
                "Configure your LLM provider credentials (e.g., `GEMINI_API_KEY` or local "
                "`OLLAMA_BASE_URL`) in `.env` and retry."
            )
        else:
            st.info(
                "The PopIntel database is not populated yet. Run `popintel ingest --sample` "
                "(or full UN WPP ingest) and then reload this page."
            )
    elif exc.code == "api_unreachable":
        st.info(
            "Start the PopIntel FastAPI server locally with `popintel serve` "
            "and ensure `POPINTEL_API_URL` points to it (default `http://127.0.0.1:8000`)."
        )
    elif exc.code == "input_out_of_bounds":
        st.warning("Adjust the scenario inputs so all parameters stay within configured bounds.")


def render_empty_indicator_state(indicator_name: str, *, context: str = "") -> None:
    """Display a clear empty-data banner naming the missing indicator (docs/UI_SPEC.md)."""
    suffix = f" ({context})" if context else ""
    st.info(f"No observations available for missing indicator `{indicator_name}`{suffix}.")


def render_provenance_strip(provenance: dict[str, Any] | None) -> None:
    """Render the mandatory provenance strip (year range, source badges, dataset version)."""
    if not provenance:
        return
    source_ids = provenance.get("source_ids") or []
    badges = format_source_badges(list(source_ids))
    badge_text = " | ".join(f"**{b}**" for b in badges) if badges else "**Unknown source**"

    year_range = provenance.get("year_range") or []
    if isinstance(year_range, (list, tuple)) and len(year_range) == 2:
        year_text = f"{year_range[0]}-{year_range[1]}"
    else:
        year_text = "N/A"

    dataset_version = provenance.get("dataset_version", "unknown")
    ingest_mode = provenance.get("ingest_mode", "unknown")
    obs_types = provenance.get("observation_types") or []
    obs_text = ", ".join(str(o) for o in obs_types) if obs_types else "N/A"

    st.divider()
    st.caption(
        f"Provenance: {badge_text} | Years: `{year_text}` | "
        f"Types: `{obs_text}` | Dataset: `{dataset_version}` (`{ingest_mode}`)"
    )

    warnings = provenance.get("lineage_warnings") or []
    for warning in warnings:
        st.warning(str(warning))


# ---------------------------------------------------------------------------
# Pure Plotly figure builders (template="plotly_white", high-contrast palette)
# ---------------------------------------------------------------------------


def _apply_clean_layout(
    fig: go.Figure,
    *,
    title: str,
    subtitle: str | None = None,
    height: int = 380,
) -> go.Figure:
    """Apply consistent bright white layout, high-contrast typography, and visible legend."""
    full_title = (
        f"<b>{title}</b><br><span style='font-size:12px;color:{PALETTE['muted_ink']}'>"
        f"{subtitle}</span>"
        if subtitle
        else f"<b>{title}</b>"
    )
    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        title={
            "text": full_title,
            "x": 0.01,
            "xanchor": "left",
            "font": {"size": 16, "color": PALETTE["ink"]},
        },
        height=height,
        showlegend=True,
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1.0,
            "bgcolor": "rgba(255,255,255,0.85)",
            "bordercolor": PALETTE["grid"],
            "borderwidth": 1,
            "font": {"size": 11, "color": PALETTE["ink"]},
        },
        margin={"l": 60, "r": 24, "t": 84, "b": 48},
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font={"color": PALETTE["ink"], "size": 12},
        hovermode="x unified",
    )
    fig.update_xaxes(
        showgrid=True,
        gridcolor=PALETTE["grid"],
        linecolor="#CBD5E1",
        zeroline=False,
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor=PALETTE["grid"],
        linecolor="#CBD5E1",
        zeroline=False,
    )
    return fig


def build_trend_figure(
    series: dict[str, Any],
    *,
    title: str,
    y_label: str | None = None,
    source_badge: str = "UN WPP 2024",
    cutoff_year: int = HISTORICAL_CUTOFF_YEAR,
) -> go.Figure:
    """Build a solid (estimated <= 2023) vs. dashed + shaded (projected >= 2024) trend figure."""
    points = [p for p in (series.get("points") or []) if p.get("value") is not None]
    unit = str(series.get("unit") or "")
    resolved_y_label = y_label or (unit if unit else "Value")

    hist_pts = [
        p
        for p in points
        if str(p.get("observation_type", "")) in ("observed", "estimated")
        and int(p["year"]) <= cutoff_year
    ]
    proj_pts = [
        p
        for p in points
        if str(p.get("observation_type", "")) in ("projected", "simulated")
        or int(p["year"]) > cutoff_year
    ]

    fig = go.Figure()

    if hist_pts:
        fig.add_trace(
            go.Scatter(
                x=[int(p["year"]) for p in hist_pts],
                y=[float(p["value"]) for p in hist_pts],
                mode="lines+markers",
                name=f"Estimated (<= {cutoff_year})",
                line={"color": PALETTE["navy"], "width": 2.8, "dash": "solid"},
                marker={"color": PALETTE["navy"], "size": 5, "symbol": "circle"},
                hovertemplate="Year %{x}<br>Estimated: %{y:,.2f}<extra></extra>",
            )
        )

    if proj_pts:
        proj_x = [int(p["year"]) for p in proj_pts]
        proj_y = [float(p["value"]) for p in proj_pts]
        # Anchor the dashed projected trace to the final historical point to avoid a visual gap
        if hist_pts and int(hist_pts[-1]["year"]) < proj_x[0]:
            proj_x = [int(hist_pts[-1]["year"]), *proj_x]
            proj_y = [float(hist_pts[-1]["value"]), *proj_y]

        fig.add_trace(
            go.Scatter(
                x=proj_x,
                y=proj_y,
                mode="lines+markers",
                name=f"Projected (>= {cutoff_year + 1})",
                line={"color": PALETTE["amber"], "width": 2.6, "dash": "dash"},
                marker={
                    "color": PALETTE["amber"],
                    "size": 5,
                    "symbol": "diamond-open",
                    "line": {"width": 1.5, "color": PALETTE["amber"]},
                },
                hovertemplate="Year %{x}<br>Projected: %{y:,.2f}<extra></extra>",
            )
        )
        max_proj_year = max(int(p["year"]) for p in proj_pts)
        fig.add_vrect(
            x0=cutoff_year + 0.5,
            x1=max_proj_year + 0.5,
            fillcolor=PALETTE["projection_band"],
            line_width=0,
            layer="below",
            annotation_text=f"Projected (>= {cutoff_year + 1})",
            annotation_position="top left",
            annotation_font={"size": 11, "color": PALETTE["amber"]},
        )
        fig.add_vline(
            x=cutoff_year,
            line_width=1.4,
            line_dash="dot",
            line_color=PALETTE["slate"],
        )

    years = [int(p["year"]) for p in points]
    year_span = f"{min(years)}-{max(years)}" if years else "no data"
    subtitle = f"Source: {source_badge} | Years: {year_span} | Unit: {unit or 'N/A'}"
    _apply_clean_layout(fig, title=title, subtitle=subtitle, height=360)
    fig.update_xaxes(title_text="Year")
    fig.update_yaxes(title_text=resolved_y_label)
    return fig


def build_pyramid_figure(
    buckets: list[dict[str, Any]],
    *,
    title: str,
    year: int,
    observation_type: str,
    source_badge: str = "UN WPP 2024",
) -> go.Figure:
    """Build a horizontal 5-year age-sex population pyramid (Male left, Female right)."""
    age_groups = [str(b["age_group"]) for b in buckets]
    male_vals = [float(b["male"]) for b in buckets]
    female_vals = [float(b["female"]) for b in buckets]

    is_projected = observation_type in ("projected", "simulated")
    male_color = PALETTE["male_proj_fill"] if is_projected else PALETTE["male_fill"]
    female_color = PALETTE["female_proj_fill"] if is_projected else PALETTE["female_fill"]
    line_width = 1.6 if is_projected else 0.0

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            y=age_groups,
            x=[-val for val in male_vals],
            orientation="h",
            name=f"Male ({observation_type})",
            customdata=male_vals,
            marker={
                "color": male_color,
                "line": {"color": PALETTE["navy"], "width": line_width},
            },
            hovertemplate="Age %{y}<br>Male: %{customdata:,.0f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            y=age_groups,
            x=female_vals,
            orientation="h",
            name=f"Female ({observation_type})",
            customdata=female_vals,
            marker={
                "color": female_color,
                "line": {"color": PALETTE["teal"], "width": line_width},
            },
            hovertemplate="Age %{y}<br>Female: %{customdata:,.0f}<extra></extra>",
        )
    )

    max_side = max([*male_vals, *female_vals, 1.0])
    step = _nice_axis_step(max_side / 3.0)
    limit = step * 4.0
    tick_vals = [-step * 3, -step * 2, -step, 0.0, step, step * 2, step * 3]
    tick_text = [format_population(abs(v)) if v != 0.0 else "0" for v in tick_vals]

    subtitle = f"Source: {source_badge} | Year: {year} ({observation_type})"
    _apply_clean_layout(fig, title=title, subtitle=subtitle, height=460)
    fig.update_layout(barmode="overlay", bargap=0.12, hovermode="y unified")
    fig.update_xaxes(
        title_text="Population (persons)",
        range=[-limit, limit],
        tickvals=tick_vals,
        ticktext=tick_text,
        zeroline=True,
        zerolinecolor=PALETTE["slate"],
        zerolinewidth=1.4,
    )
    fig.update_yaxes(title_text="Age Group", categoryorder="array", categoryarray=age_groups)
    return fig


def build_animated_pyramid_figure(
    pyramid_snapshots: list[dict[str, Any]],
    *,
    country_name: str,
    iso3: str,
    source_badge: str = "Leslie Cohort Sim",
) -> go.Figure:
    """Build a scale-locked animated 5-year age-sex pyramid across scenario snapshots.

    Computes one global ``max_val`` across all frames so ``xaxis.range`` stays symmetric and
    stable during Play/Pause animation and slider scrubbing; hover tooltips always show positive
    person counts, and every frame explicitly annotates ``estimated (<=2023)`` vs ``simulated``.
    """
    valid_snaps = [s for s in pyramid_snapshots if list(s.get("buckets") or [])]
    if not valid_snaps:
        fig = go.Figure()
        _apply_clean_layout(
            fig,
            title=f"{country_name} ({iso3}) Animated Age-Sex Pyramid",
            subtitle=f"Source: {source_badge} | No pyramid snapshots returned",
            height=420,
        )
        fig.add_annotation(
            text="No pyramid snapshot buckets available for this scenario.",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
        )
        return fig

    # Single global max across every frame locks symmetric xaxis.range cleanly.
    global_max = 1.0
    for snap in valid_snaps:
        for b in list(snap.get("buckets") or []):
            global_max = max(global_max, abs(float(b["male"])), abs(float(b["female"])))

    step = _nice_axis_step(global_max / 3.0)
    limit = step * 4.0
    tick_vals = [-step * 3, -step * 2, -step, 0.0, step, step * 2, step * 3]
    tick_text = [format_population(abs(v)) if v != 0.0 else "0" for v in tick_vals]

    def _frame_traces_and_meta(
        snap: dict[str, Any],
    ) -> tuple[list[go.Bar], str, str, list[str]]:
        yr = int(snap["year"])
        offset = int(snap.get("offset_years", 0))
        obs = str(
            snap.get(
                "observation_type",
                "estimated" if yr <= HISTORICAL_CUTOFF_YEAR else "simulated",
            )
        )
        is_proj = obs in ("projected", "simulated") or yr > HISTORICAL_CUTOFF_YEAR
        tag = "Origin" if offset == 0 else f"+{offset}y"
        label = f"{yr} ({tag})"
        badge = f"{yr} | {obs.upper()} ({tag})"

        buckets = list(snap.get("buckets") or [])
        ages = [str(b["age_group"]) for b in buckets]
        males = [abs(float(b["male"])) for b in buckets]
        females = [abs(float(b["female"])) for b in buckets]

        m_color = PALETTE["male_proj_fill"] if is_proj else PALETTE["male_fill"]
        f_color = PALETTE["female_proj_fill"] if is_proj else PALETTE["female_fill"]
        lw = 1.6 if is_proj else 0.0

        traces = [
            go.Bar(
                y=ages,
                x=[-v for v in males],
                orientation="h",
                name="Male",
                customdata=males,
                marker={"color": m_color, "line": {"color": PALETTE["navy"], "width": lw}},
                hovertemplate="Age %{y}<br>Male: %{customdata:,.0f}<extra></extra>",
            ),
            go.Bar(
                y=ages,
                x=females,
                orientation="h",
                name="Female",
                customdata=females,
                marker={"color": f_color, "line": {"color": PALETTE["teal"], "width": lw}},
                hovertemplate="Age %{y}<br>Female: %{customdata:,.0f}<extra></extra>",
            ),
        ]
        return traces, label, badge, ages

    first_traces, first_label, first_badge, first_ages = _frame_traces_and_meta(valid_snaps[0])
    frames: list[go.Frame] = []
    slider_steps: list[dict[str, Any]] = []

    for snap in valid_snaps:
        f_traces, f_label, f_badge, _ = _frame_traces_and_meta(snap)
        frames.append(
            go.Frame(
                name=f_label,
                data=f_traces,
                layout=go.Layout(
                    annotations=[
                        {
                            "text": f"<b>{f_badge}</b>",
                            "xref": "paper",
                            "yref": "paper",
                            "x": 0.99,
                            "y": 1.04,
                            "xanchor": "right",
                            "showarrow": False,
                            "font": {"size": 12, "color": PALETTE["ink"]},
                        }
                    ]
                ),
            )
        )
        slider_steps.append(
            {
                "label": f_label,
                "method": "animate",
                "args": [
                    [f_label],
                    {
                        "mode": "immediate",
                        "frame": {"duration": 700, "redraw": True},
                        "transition": {"duration": 250},
                    },
                ],
            }
        )

    fig = go.Figure(data=first_traces, frames=frames)
    years_span = f"{int(valid_snaps[0]['year'])}-{int(valid_snaps[-1]['year'])}"
    _apply_clean_layout(
        fig,
        title=f"{country_name} ({iso3}): Animated Age-Sex Pyramid ({years_span})",
        subtitle=(
            f"Source: {source_badge} | Locked symmetric scale across all frames | "
            "Solid = estimated (<=2023), Shaded = simulated (>=2024)"
        ),
        height=520,
    )
    fig.update_layout(
        barmode="overlay",
        bargap=0.12,
        hovermode="y unified",
        annotations=[
            {
                "text": f"<b>{first_badge}</b>",
                "xref": "paper",
                "yref": "paper",
                "x": 0.99,
                "y": 1.04,
                "xanchor": "right",
                "showarrow": False,
                "font": {"size": 12, "color": PALETTE["ink"]},
            }
        ],
        updatemenus=[
            {
                "type": "buttons",
                "direction": "left",
                "x": 0.01,
                "y": -0.14,
                "xanchor": "left",
                "yanchor": "top",
                "showactive": False,
                "buttons": [
                    {
                        "label": "Play",
                        "method": "animate",
                        "args": [
                            None,
                            {
                                "frame": {"duration": 900, "redraw": True},
                                "fromcurrent": True,
                                "transition": {"duration": 300},
                            },
                        ],
                    },
                    {
                        "label": "Pause",
                        "method": "animate",
                        "args": [
                            [None],
                            {
                                "mode": "immediate",
                                "frame": {"duration": 0, "redraw": False},
                                "transition": {"duration": 0},
                            },
                        ],
                    },
                ],
            }
        ],
        sliders=[
            {
                "active": 0,
                "x": 0.18,
                "y": -0.12,
                "len": 0.80,
                "currentvalue": {"prefix": "Snapshot: ", "visible": True},
                "steps": slider_steps,
            }
        ],
    )
    fig.update_xaxes(
        title_text="Population (persons)",
        range=[-limit, limit],
        tickvals=tick_vals,
        ticktext=tick_text,
        zeroline=True,
        zerolinecolor=PALETTE["slate"],
        zerolinewidth=1.4,
    )
    fig.update_yaxes(title_text="Age Group", categoryorder="array", categoryarray=first_ages)
    return fig


def _nice_axis_step(raw_step: float) -> float:
    """Round a positive axis step to a clean 1/2/5 multiple for symmetric pyramid ticks."""
    if raw_step <= 0:
        return 1.0
    exponent = 1.0
    while raw_step / exponent >= 10.0:
        exponent *= 10.0
    while raw_step / exponent < 1.0:
        exponent /= 10.0
    normalized = raw_step / exponent
    if normalized <= 1.5:
        nice = 1.0
    elif normalized <= 3.0:
        nice = 2.0
    elif normalized <= 7.0:
        nice = 5.0
    else:
        nice = 10.0
    return nice * exponent


def build_comparison_figure(
    entries: list[dict[str, Any]],
    *,
    start_year: int,
    end_year: int,
    source_badge: str = "UN WPP 2024",
) -> go.Figure:
    """Build a paired 2-panel comparison figure showing BOTH % growth and absolute change."""
    labels = [f"{e['country_name']} ({e['iso3']})" for e in entries]
    ann_rates = [float(e["annualized_growth_pct"]) for e in entries]
    abs_changes = [float(e["absolute_change_persons"]) for e in entries]

    rate_colors = [PALETTE["navy"] if val >= 0 else PALETTE["crimson"] for val in ann_rates]
    abs_colors = [PALETTE["teal"] if val >= 0 else PALETTE["crimson"] for val in abs_changes]

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Annualized Growth Rate (%/yr)",
            "Absolute Population Change (persons)",
        ),
        horizontal_spacing=0.14,
    )
    fig.add_trace(
        go.Bar(
            x=labels,
            y=ann_rates,
            name="Annualized Growth (%/yr)",
            marker={"color": rate_colors},
            text=[f"{v:+.2f}%" for v in ann_rates],
            textposition="outside",
            hovertemplate="%{x}<br>Annualized growth: %{y:+.3f}%/yr<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            x=labels,
            y=abs_changes,
            name="Absolute Change (persons)",
            marker={"color": abs_colors},
            text=[format_signed_population(v) for v in abs_changes],
            textposition="outside",
            hovertemplate="%{x}<br>Absolute change: %{y:+,.0f} persons<extra></extra>",
        ),
        row=1,
        col=2,
    )

    subtitle = f"Source: {source_badge} | Window: {start_year}-{end_year}"
    _apply_clean_layout(
        fig,
        title="Relative vs. Absolute Population Change",
        subtitle=subtitle,
        height=420,
    )
    fig.update_layout(hovermode="closest")
    fig.update_yaxes(zeroline=True, zerolinecolor=PALETTE["slate"], zerolinewidth=1.2)
    fig.update_yaxes(title_text="%/year", row=1, col=1)
    fig.update_yaxes(title_text="Persons", row=1, col=2)
    return fig


def build_momentum_figure(
    momentum: dict[str, Any],
    *,
    title: str = "Exact Additive Demographic Momentum Decomposition",
    year_range: tuple[int, int] | None = None,
    source_badge: str = "Leslie Cohort Sim",
) -> go.Figure:
    """Build a bar chart showing Momentum, Fertility vs. Replacement, Migration, and Total."""
    categories = [
        "Age-Structure Momentum",
        "Fertility vs. Replacement",
        "Net Migration",
        "Total Change",
    ]
    values = [
        float(momentum["momentum_contribution"]),
        float(momentum["fertility_above_replacement_contribution"]),
        float(momentum["migration_contribution"]),
        float(momentum["total_change"]),
    ]
    shares = [
        momentum.get("momentum_share_pct"),
        momentum.get("fertility_share_pct"),
        momentum.get("migration_share_pct"),
        100.0 if abs(values[3]) > 0 else None,
    ]
    colors = [
        PALETTE["indigo"],
        PALETTE["amber"] if values[1] >= 0 else PALETTE["crimson"],
        PALETTE["teal"] if values[2] >= 0 else PALETTE["crimson"],
        PALETTE["navy"],
    ]
    bar_text = [
        (
            f"{format_signed_population(val)} ({share:.1f}%)"
            if share is not None
            else format_signed_population(val)
        )
        for val, share in zip(values, shares, strict=True)
    ]

    fig = go.Figure(
        data=[
            go.Bar(
                x=categories,
                y=values,
                name="Population Change (persons)",
                marker={"color": colors},
                text=bar_text,
                textposition="outside",
                hovertemplate="%{x}<br>%{y:+,.0f} persons<extra></extra>",
            )
        ]
    )

    tfr_repl = momentum.get("replacement_tfr_used")
    tfr_text = f"TFR_repl = {float(tfr_repl):.3f}" if tfr_repl is not None else "TFR_repl N/A"
    span_text = f"{year_range[0]}-{year_range[1]}" if year_range is not None else "scenario window"
    subtitle = f"Source: {source_badge} | Window: {span_text} | {tfr_text}"
    _apply_clean_layout(fig, title=title, subtitle=subtitle, height=390)
    fig.update_layout(hovermode="closest")
    fig.update_yaxes(
        title_text="Persons",
        zeroline=True,
        zerolinecolor=PALETTE["slate"],
        zerolinewidth=1.4,
    )
    return fig


def build_simulation_trajectory_figure(
    trajectory: list[dict[str, Any]],
    *,
    title: str = "Simulated Total Population Trajectory",
    source_badge: str = "Leslie Cohort Sim",
) -> go.Figure:
    """Build a cohort-simulation trajectory figure (solid origin anchor + dashed simulated path)."""
    fig = go.Figure()
    if not trajectory:
        _apply_clean_layout(fig, title=title, subtitle=f"Source: {source_badge}", height=360)
        return fig

    origin_pt = trajectory[0]
    origin_year = int(origin_pt["year"])
    origin_obs = str(origin_pt.get("observation_type", "estimated"))
    sim_years = [int(pt["year"]) for pt in trajectory]
    sim_pops = [float(pt["total_population"]) for pt in trajectory]

    fig.add_trace(
        go.Scatter(
            x=[origin_year],
            y=[float(origin_pt["total_population"])],
            mode="markers",
            name=f"Origin ({origin_year}, {origin_obs})",
            marker={"color": PALETTE["navy"], "size": 10, "symbol": "circle"},
            hovertemplate="Origin %{x}<br>Population: %{y:,.0f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=sim_years,
            y=sim_pops,
            mode="lines+markers",
            name="Simulated Scenario (dashed)",
            line={"color": PALETTE["teal"], "width": 2.8, "dash": "dash"},
            marker={
                "color": PALETTE["teal"],
                "size": 5,
                "symbol": "diamond-open",
                "line": {"width": 1.4, "color": PALETTE["teal"]},
            },
            hovertemplate="Year %{x}<br>Simulated: %{y:,.0f}<extra></extra>",
        )
    )

    if len(sim_years) > 1:
        fig.add_vrect(
            x0=origin_year + 0.5,
            x1=sim_years[-1] + 0.5,
            fillcolor=PALETTE["simulation_band"],
            line_width=0,
            layer="below",
            annotation_text="Simulated scenario",
            annotation_position="top left",
            annotation_font={"size": 11, "color": PALETTE["teal"]},
        )
        fig.add_vline(
            x=origin_year,
            line_width=1.4,
            line_dash="dot",
            line_color=PALETTE["slate"],
        )

    subtitle = f"Source: {source_badge} | Horizon: {origin_year}-{sim_years[-1]}"
    _apply_clean_layout(fig, title=title, subtitle=subtitle, height=380)
    fig.update_xaxes(title_text="Year")
    fig.update_yaxes(title_text="Total Population (persons)")
    return fig


def build_grouped_shap_figure(
    grouped_attributions: dict[str, float],
    *,
    base_value: float,
    predicted_value: float,
    title: str,
    source_badge: str = "PopIntel ML",
) -> go.Figure:
    """Build a signed horizontal domain-grouped SHAP / linear attribution bar chart."""
    ordered = sorted(
        ((str(k), float(v)) for k, v in grouped_attributions.items()),
        key=lambda kv: abs(kv[1]),
    )
    groups = [k.replace("_", " ").title() for k, _ in ordered]
    values = [v for _, v in ordered]
    colors = [PALETTE["teal"] if v >= 0.0 else PALETTE["crimson"] for v in values]

    fig = go.Figure(
        data=[
            go.Bar(
                y=groups,
                x=values,
                orientation="h",
                name="Domain Contribution (pp)",
                marker={"color": colors},
                text=[f"{v:+.3f} pp" for v in values],
                textposition="outside",
                hovertemplate="%{y}<br>Contribution: %{x:+.4f} pp<extra></extra>",
            )
        ]
    )
    subtitle = (
        f"Source: {source_badge} | Base: {base_value:+.3f} pp -> "
        f"Predicted: {predicted_value:+.3f} pp (non-causal)"
    )
    _apply_clean_layout(fig, title=title, subtitle=subtitle, height=360)
    fig.update_layout(hovermode="y unified")
    fig.update_xaxes(
        title_text="Contribution to 5-Year Annualized Growth (pp)",
        zeroline=True,
        zerolinecolor=PALETTE["slate"],
        zerolinewidth=1.4,
    )
    fig.update_yaxes(title_text="Feature Domain Group")
    return fig


def build_twin_trajectories_figure(
    twin_result: dict[str, Any],
    *,
    source_badge: str = "UN WPP 2024 + World Bank WDI",
) -> go.Figure:
    """Build 2x2 small-multiples comparing target 20-year trajectory vs matched historical twins."""
    panels = (
        ("tfr", "Total Fertility Rate (births/woman)", 1, 1),
        ("median_age", "Median Age (years)", 1, 2),
        ("dependency_ratio_total", "Total Dependency Ratio", 2, 1),
        ("urban_population_pct", "Urban Population (%)", 2, 2),
    )
    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=tuple(lbl for _, lbl, _, _ in panels),
        horizontal_spacing=0.10,
        vertical_spacing=0.16,
    )

    target_pts: list[dict[str, Any]] = list(twin_result.get("target_trajectory") or [])
    target_iso = str(twin_result.get("target_iso3", "TARGET"))
    target_win = twin_result.get("target_window") or [0, 0]
    target_label = f"{target_iso} ({target_win[0]}-{target_win[1]})"
    x_steps = list(range(1, len(target_pts) + 1))

    for col_key, _, row_i, col_i in panels:
        fig.add_trace(
            go.Scatter(
                x=x_steps,
                y=[float(p[col_key]) for p in target_pts],
                mode="lines",
                name=target_label,
                legendgroup=target_label,
                showlegend=(row_i == 1 and col_i == 1),
                line={"color": PALETTE["navy"], "width": 3.0, "dash": "solid"},
                hovertemplate=f"{target_label}<br>Step %{{x}}: %{{y:.2f}}<extra></extra>",
            ),
            row=row_i,
            col=col_i,
        )

    twin_colors = [
        PALETTE["teal"],
        PALETTE["amber"],
        PALETTE["indigo"],
        PALETTE["crimson"],
        PALETTE["slate"],
    ]
    for idx, twin in enumerate(list(twin_result.get("twins") or [])):
        t_pts: list[dict[str, Any]] = list(twin.get("matched_trajectory") or [])
        t_lbl = f"#{twin['rank']} {twin['twin_iso3']} ({twin['window_start']}-{twin['window_end']})"
        color = twin_colors[idx % len(twin_colors)]
        t_steps = list(range(1, len(t_pts) + 1))
        for col_key, _, row_i, col_i in panels:
            fig.add_trace(
                go.Scatter(
                    x=t_steps,
                    y=[float(p[col_key]) for p in t_pts],
                    mode="lines",
                    name=t_lbl,
                    legendgroup=t_lbl,
                    showlegend=(row_i == 1 and col_i == 1),
                    line={"color": color, "width": 2.2, "dash": "dash"},
                    hovertemplate=f"{t_lbl}<br>Step %{{x}}: %{{y:.2f}}<extra></extra>",
                ),
                row=row_i,
                col=col_i,
            )

    subtitle = (
        f"Source: {source_badge} | Aligned 20-year trajectory steps "
        "(descriptive historical analogs, <= 2023 observed)"
    )
    target_display = twin_result.get("target_country_name", target_iso)
    _apply_clean_layout(
        fig,
        title=f"Demographic Twin Trajectories: {target_display}",
        subtitle=subtitle,
        height=560,
    )
    fig.update_layout(hovermode="closest")
    fig.update_xaxes(title_text="Window Year (1..20)", row=2, col=1)
    fig.update_xaxes(title_text="Window Year (1..20)", row=2, col=2)
    return fig


def build_global_choropleth_figure(
    items: list[dict[str, Any]],
    *,
    indicator_label: str,
    unit: str,
    year: int,
    observation_type: str,
    source_badge: str = "UN WPP 2024",
) -> go.Figure:
    """Build a sovereign-country ISO-3 choropleth map with explicit year & observation badge."""
    valid = [it for it in items if it.get("value") is not None]
    locations = [str(it["iso3"]) for it in valid]
    values = [float(it["value"]) for it in valid]
    names = [str(it["country_name"]) for it in valid]

    fig = go.Figure(
        data=[
            go.Choropleth(
                locations=locations,
                z=values,
                text=names,
                locationmode="ISO-3",
                colorscale="YlGnBu",
                marker_line_color="#CBD5E1",
                marker_line_width=0.5,
                colorbar={"title": unit or "Value"},
                name=f"{indicator_label} ({year}, {observation_type})",
                hovertemplate="%{text} (%{location})<br>%{z:,.2f}<extra></extra>",
            )
        ]
    )
    subtitle = (
        f"Source: {source_badge} | Year: {year} ({observation_type}) | "
        f"Sovereign countries plotted: {len(valid)}"
    )
    _apply_clean_layout(
        fig,
        title=f"Global Snapshot: {indicator_label}",
        subtitle=subtitle,
        height=490,
    )
    fig.update_layout(
        geo={
            "showframe": False,
            "showcoastlines": True,
            "coastlinecolor": "#94A3B8",
            "projection_type": "natural earth",
            "bgcolor": "#FFFFFF",
        },
        hovermode="closest",
    )
    return fig


def build_cluster_scatter_figure(
    assignments: list[dict[str, Any]],
    *,
    algorithm: str = "hdbscan",
    reference_year: int = 2023,
    source_badge: str = "PopIntel ML",
) -> go.Figure:
    """Build an exploratory TFR vs. Median Age scatter colored by cluster ID."""
    key_map = {
        "hdbscan": "hdbscan_cluster",
        "gmm": "gmm_cluster",
        "kmeans_baseline": "kmeans_cluster",
    }
    cluster_key = key_map.get(algorithm, "hdbscan_cluster")
    palette_seq = [
        PALETTE["navy"],
        PALETTE["teal"],
        PALETTE["amber"],
        PALETTE["indigo"],
        "#0284C7",
        "#7C3AED",
        "#059669",
        "#CA8A04",
    ]

    grouped: dict[int, list[dict[str, Any]]] = {}
    for row in assignments:
        cid = int(row.get(cluster_key, -1))
        grouped.setdefault(cid, []).append(row)

    fig = go.Figure()
    for cid in sorted(grouped):
        rows = grouped[cid]
        xs: list[float] = []
        ys: list[float] = []
        texts: list[str] = []
        for r in rows:
            feats = r.get("raw_features") or {}
            ma = feats.get("median_age")
            tfr = feats.get("tfr")
            if ma is not None and tfr is not None:
                xs.append(float(ma))
                ys.append(float(tfr))
                texts.append(f"{r['country_name']} ({r['iso3']})")
        is_outlier = cid == -1
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="markers",
                text=texts,
                name="Outlier (-1)" if is_outlier else f"Cluster {cid}",
                marker={
                    "color": PALETTE["crimson"]
                    if is_outlier
                    else palette_seq[cid % len(palette_seq)],
                    "size": 9 if is_outlier else 8,
                    "symbol": "x" if is_outlier else "circle",
                    "opacity": 0.85,
                },
                hovertemplate="%{text}<br>Median Age: %{x:.1f}y | TFR: %{y:.2f}<extra></extra>",
            )
        )

    subtitle = (
        f"Source: {source_badge} | Year: {reference_year} (estimated/observed) | "
        f"Algorithm: {algorithm} (exploratory profile, not causal)"
    )
    _apply_clean_layout(
        fig,
        title="Exploratory Demographic Regime Clusters (TFR vs. Median Age)",
        subtitle=subtitle,
        height=440,
    )
    fig.update_layout(hovermode="closest")
    fig.update_xaxes(title_text="Median Age (years)")
    fig.update_yaxes(title_text="Total Fertility Rate (births per woman)")
    return fig
