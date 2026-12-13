import calendar
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="Clinical Trial Site Performance Intelligence Dashboard",
    page_icon="📊",
    layout="wide",
)


def period_end_date(reporting_month: str) -> pd.Timestamp:
    """Convert 'YYYY-MM' into the last calendar day of that reporting month."""
    try:
        year_str, month_str = str(reporting_month).strip().split("-")
        year, month = int(year_str), int(month_str)
        last_day = calendar.monthrange(year, month)[1]
        return pd.Timestamp(year=year, month=month, day=last_day)
    except Exception:
        return pd.Timestamp("2026-11-30")


@st.cache_data
def load_csv_from_source(uploaded_file, fallback_path: str) -> pd.DataFrame | None:
    if uploaded_file is not None:
        return pd.read_csv(uploaded_file)
    path = Path(fallback_path)
    if path.exists():
        return pd.read_csv(path)
    return None


def enrich_metrics(
    studies_df: pd.DataFrame,
    sites_df: pd.DataFrame,
    metrics_df: pd.DataFrame,
    ramp_up_days: int,
    pace_threshold: float,
    sf_threshold: float,
    min_screens_for_sf: int,
    stalled_months_threshold: int,
    low_exp_years: int,
) -> pd.DataFrame:
    """Join datasets, compute performance metrics, and evaluate configurable risk rules."""
    s_clean = studies_df.copy()
    si_clean = sites_df.copy()
    m_clean = metrics_df.copy()

    for col in ["study_id"]:
        if col in s_clean:
            s_clean[col] = s_clean[col].astype(str).str.strip()
        if col in si_clean:
            si_clean[col] = si_clean[col].astype(str).str.strip()
        if col in m_clean:
            m_clean[col] = m_clean[col].astype(str).str.strip()

    for col in ["site_id"]:
        if col in si_clean:
            si_clean[col] = si_clean[col].astype(str).str.strip()
        if col in m_clean:
            m_clean[col] = m_clean[col].astype(str).str.strip()

    m_clean["reporting_month"] = m_clean["reporting_month"].astype(str).str.strip()
    si_clean["site_activation_dt"] = pd.to_datetime(si_clean["site_activation_date"], errors="coerce")
    m_clean["last_enrollment_dt"] = pd.to_datetime(m_clean["last_enrollment_date"], errors="coerce")

    if "therapeutic_area" in s_clean.columns and "therapeutic_area" in si_clean.columns:
        s_clean = s_clean.rename(columns={"therapeutic_area": "study_therapeutic_area"})

    df = m_clean.merge(si_clean, on=["site_id", "study_id"], how="left")
    df = df.merge(s_clean, on="study_id", how="left")

    if "therapeutic_area" not in df.columns and "study_therapeutic_area" in df.columns:
        df["therapeutic_area"] = df["study_therapeutic_area"]

    df = df.sort_values(["site_id", "reporting_month"]).reset_index(drop=True)

    zero_enroll = (df["patients_enrolled_this_month"] == 0).astype(int)
    consec_zeros = []
    current_site = None
    streak = 0
    for sid, is_zero in zip(df["site_id"], zero_enroll):
        if sid != current_site:
            current_site = sid
            streak = 0
        streak = (streak + 1) if is_zero == 1 else 0
        consec_zeros.append(streak)
    df["consecutive_zero_enroll_months"] = consec_zeros

    df["rolling_3m_enroll_avg"] = (
        df.groupby("site_id")["patients_enrolled_this_month"]
        .transform(lambda x: x.rolling(window=3, min_periods=1).mean())
    )

    df["period_end_dt"] = df["reporting_month"].apply(period_end_date)
    df["days_since_activation"] = (df["period_end_dt"] - df["site_activation_dt"]).dt.days
    df["is_ramp_up"] = df["days_since_activation"].fillna(9999) <= ramp_up_days

    df["enrollment_achievement_pct"] = np.where(
        df["planned_cumulative_enrollment_to_date"] > 0,
        (df["cumulative_patients_enrolled"] / df["planned_cumulative_enrollment_to_date"]) * 100.0,
        np.nan,
    )
    df["target_attainment_pct"] = np.where(
        df["site_enrollment_target"] > 0,
        (df["cumulative_patients_enrolled"] / df["site_enrollment_target"]) * 100.0,
        np.nan,
    )
    df["cum_screen_fail_rate"] = np.where(
        df["cumulative_patients_screened"] > 0,
        (df["cumulative_patients_screened"] - df["cumulative_patients_enrolled"])
        / df["cumulative_patients_screened"],
        np.nan,
    )
    df["monthly_screen_fail_rate"] = np.where(
        df["patients_screened_this_month"] > 0,
        df["screen_failures_this_month"] / df["patients_screened_this_month"],
        np.nan,
    )

    rec_months = df["planned_recruitment_months"].replace(0, np.nan)
    df["required_monthly_rate"] = df["site_enrollment_target"] / rec_months
    df["momentum_ratio"] = np.where(
        df["required_monthly_rate"] > 0,
        df["rolling_3m_enroll_avg"] / df["required_monthly_rate"],
        np.nan,
    )

    flags_list = []
    severities = []
    recommendations = []

    for _, row in df.iterrows():
        flags = []
        is_ramp = bool(row["is_ramp_up"])
        ach_ratio = (
            row["cumulative_patients_enrolled"] / row["planned_cumulative_enrollment_to_date"]
            if pd.notna(row["planned_cumulative_enrollment_to_date"])
            and row["planned_cumulative_enrollment_to_date"] > 0
            else np.nan
        )
        cum_sf = row["cum_screen_fail_rate"]
        cum_scr = row["cumulative_patients_screened"]
        zero_streak = row["consecutive_zero_enroll_months"]
        mom_ratio = row["momentum_ratio"]
        inv_exp = row["investigator_experience_years"]

        if is_ramp:
            if pd.notna(row["days_since_activation"]) and row["days_since_activation"] > 60 and row["cumulative_patients_enrolled"] == 0:
                flags.append("Startup Delay (Ramp-Up)")
            else:
                flags.append("Ramp-Up Grace Period")
        else:
            if zero_streak >= stalled_months_threshold:
                flags.append("Stalled Recruitment")
            if pd.notna(ach_ratio) and ach_ratio < pace_threshold:
                flags.append("Enrollment Behind Pace")
            if pd.notna(mom_ratio) and mom_ratio < 0.50:
                flags.append("Low Recruitment Momentum")

        if pd.notna(cum_sf) and cum_scr >= min_screens_for_sf and cum_sf > sf_threshold:
            flags.append("High Screen Failure Rate")

        if pd.notna(inv_exp) and inv_exp < low_exp_years:
            flags.append("Low Investigator Experience")

        hard_risks = {"Stalled Recruitment", "Enrollment Behind Pace"}
        has_hard = any(f in hard_risks for f in flags)
        has_sf = "High Screen Failure Rate" in flags
        has_mom = "Low Recruitment Momentum" in flags

        if is_ramp and not has_sf:
            sev = "Ramp-Up"
        elif "Stalled Recruitment" in flags or (has_hard and (has_sf or has_mom)):
            sev = "High Risk"
        elif has_hard or has_sf or has_mom:
            sev = "Medium Risk"
        else:
            sev = "On Track"

        actions = []
        if "Stalled Recruitment" in flags:
            actions.append("Audit patient referral pipeline, site staffing/IRB status, and screen-fail logs.")
        if "Enrollment Behind Pace" in flags or "Low Recruitment Momentum" in flags:
            actions.append("Review local patient pool, competing studies, and outreach cadence.")
        if "High Screen Failure Rate" in flags:
            actions.append("Re-check inclusion/exclusion interpretation, pre-screening checklists, and diagnostic bottlenecks.")
        if "Low Investigator Experience" in flags and sev != "On Track":
            actions.append("Provide targeted CRA/medical monitor support and protocol onboarding.")
        if "Startup Delay (Ramp-Up)" in flags:
            actions.append("Verify first-patient screening readiness and site activation handoff.")
        if not actions:
            actions.append("Maintain current recruitment cadence; capture site profile as a positive selection benchmark.")

        flags_list.append(", ".join(flags) if flags else "None")
        severities.append(sev)
        recommendations.append(" ".join(actions))

    df["risk_flags"] = flags_list
    df["risk_severity"] = severities
    df["recommended_action"] = recommendations
    return df


def render_empty_state(msg: str = "No records match the selected filters. Adjust study, country, therapeutic area, or reporting period."):
    st.info(msg)


# ---------------- SIDEBAR: DATA SOURCES, FILTERS & RISK RULES ----------------
st.sidebar.title("🧭 Navigation & Controls")

page = st.sidebar.radio(
    "Select View",
    [
        "Portfolio Overview",
        "Study Performance",
        "Site Performance",
        "Risk & Opportunities",
        "AI Insights",
    ],
)

with st.sidebar.expander("📂 Data Files (Optional CSV Override)", expanded=False):
    up_studies = st.file_uploader("Studies.csv", type="csv", key="up_studies")
    up_sites = st.file_uploader("Sites.csv", type="csv", key="up_sites")
    up_metrics = st.file_uploader("Site_Metrics.csv", type="csv", key="up_metrics")

studies_raw = load_csv_from_source(up_studies, "Studies.csv")
sites_raw = load_csv_from_source(up_sites, "Sites.csv")
metrics_raw = load_csv_from_source(up_metrics, "Site_Metrics.csv")

if studies_raw is None or sites_raw is None or metrics_raw is None:
    st.error("Missing one or more required CSV files (`Studies.csv`, `Sites.csv`, `Site_Metrics.csv`). Place them in the working directory or upload them in the sidebar.")
    st.stop()

st.sidebar.markdown("---")
st.sidebar.subheader("⚙️ Configurable Risk Thresholds")
ramp_up_days = st.sidebar.slider("Ramp-Up Grace Window (days)", min_value=30, max_value=180, value=90, step=15)
pace_threshold_pct = st.sidebar.slider("Behind-Pace Threshold (% of planned)", min_value=25, max_value=95, value=70, step=5)
sf_threshold_pct = st.sidebar.slider("High Screen Failure Threshold (%)", min_value=75, max_value=98, value=90, step=2)
min_screens_for_sf = st.sidebar.slider("Min Cumulative Screened for SF Flag", min_value=1, max_value=20, value=5, step=1)
stalled_months_threshold = st.sidebar.slider("Stalled Consecutive Zero-Enroll Months", min_value=1, max_value=6, value=2, step=1)
low_exp_years = st.sidebar.slider("Low Investigator Experience (< years)", min_value=1, max_value=10, value=5, step=1)

full_df = enrich_metrics(
    studies_df=studies_raw,
    sites_df=sites_raw,
    metrics_df=metrics_raw,
    ramp_up_days=ramp_up_days,
    pace_threshold=pace_threshold_pct / 100.0,
    sf_threshold=sf_threshold_pct / 100.0,
    min_screens_for_sf=min_screens_for_sf,
    stalled_months_threshold=stalled_months_threshold,
    low_exp_years=low_exp_years,
)

# ---------------- GLOBAL FILTERS ----------------
st.sidebar.markdown("---")
st.sidebar.subheader("🔎 Global Filters")

all_periods = sorted(full_df["reporting_month"].dropna().unique().tolist())
selected_period = st.sidebar.selectbox("Reporting Period", options=all_periods, index=len(all_periods) - 1 if all_periods else 0)

all_studies = sorted(full_df["study_id"].dropna().unique().tolist())
study_labels = {
    row["study_id"]: f"{row['study_id']} — {row['study_name']}"
    for _, row in full_df[["study_id", "study_name"]].drop_duplicates().iterrows()
}
selected_studies = st.sidebar.multiselect(
    "Study",
    options=all_studies,
    default=all_studies,
    format_func=lambda x: study_labels.get(x, x),
)

all_ta = sorted(full_df["therapeutic_area"].dropna().unique().tolist())
selected_ta = st.sidebar.multiselect("Therapeutic Area", options=all_ta, default=all_ta)

all_countries = sorted(full_df["country"].dropna().unique().tolist())
selected_countries = st.sidebar.multiselect("Country", options=all_countries, default=all_countries)

trend_df = full_df[
    full_df["study_id"].isin(selected_studies)
    & full_df["therapeutic_area"].isin(selected_ta)
    & full_df["country"].isin(selected_countries)
    & (full_df["reporting_month"] <= selected_period)
].copy()

snap_df = full_df[
    full_df["study_id"].isin(selected_studies)
    & full_df["therapeutic_area"].isin(selected_ta)
    & full_df["country"].isin(selected_countries)
    & (full_df["reporting_month"] == selected_period)
].copy()

# Live impact summary right in sidebar so threshold changes are immediately visible on any page
if not snap_df.empty:
    hr_cnt = int((snap_df["risk_severity"] == "High Risk").sum())
    mr_cnt = int((snap_df["risk_severity"] == "Medium Risk").sum())
    ru_cnt = int((snap_df["risk_severity"] == "Ramp-Up").sum())
    ot_cnt = int((snap_df["risk_severity"] == "On Track").sum())
    st.sidebar.caption(
        f"Active Risk Impact ({selected_period}): **High: {hr_cnt}** | **Med: {mr_cnt}** | **Ramp-Up: {ru_cnt}** | **On Track: {ot_cnt}**"
    )

st.title("Clinical Trial Site Performance Intelligence Dashboard")
st.caption(
    f"Reporting Period: **{selected_period}** | Illustrative prototype using synthetic data (not actual ICON or clinical trial data)."
)

if snap_df.empty:
    render_empty_state()
    st.stop()


# ---------------- VIEW 1: PORTFOLIO OVERVIEW ----------------
if page == "Portfolio Overview":
    st.header("Portfolio Overview")

    active_studies_cnt = snap_df["study_id"].nunique()
    active_sites_cnt = snap_df["site_id"].nunique()
    total_enrolled = int(snap_df["cumulative_patients_enrolled"].sum())
    total_target = int(snap_df["site_enrollment_target"].sum())
    total_planned_to_date = float(snap_df["planned_cumulative_enrollment_to_date"].sum())
    ach_vs_planned = (total_enrolled / total_planned_to_date * 100.0) if total_planned_to_date > 0 else 0.0
    sites_needing_attn = int(snap_df["risk_severity"].isin(["High Risk", "Medium Risk"]).sum())

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Active Studies", f"{active_studies_cnt} studies")
    c2.metric("Active Sites", f"{active_sites_cnt} sites")
    c3.metric("Cumulative Enrolled", f"{total_enrolled:,} / {total_target:,} pts")
    c4.metric("Achievement vs. Planned", f"{ach_vs_planned:.1f}%")
    c5.metric("Sites Needing Attention", f"{sites_needing_attn} sites")

    col_left, col_mid, col_right = st.columns(3)

    with col_left:
        country_agg = (
            snap_df.groupby("country", as_index=False)
            .agg(
                enrolled=("cumulative_patients_enrolled", "sum"),
                target=("site_enrollment_target", "sum"),
            )
            .sort_values("enrolled", ascending=False)
        )
        fig_country = px.bar(
            country_agg,
            x="country",
            y=["enrolled", "target"],
            barmode="group",
            title=f"Enrolled vs. Target by Country ({selected_period})",
            labels={"value": "Patients", "country": "Country", "variable": "Metric"},
        )
        st.plotly_chart(fig_country, use_container_width=True)

    with col_mid:
        ta_agg = (
            snap_df.groupby("therapeutic_area", as_index=False)
            .agg(enrolled=("cumulative_patients_enrolled", "sum"))
            .sort_values("enrolled", ascending=False)
        )
        fig_ta = px.bar(
            ta_agg,
            x="therapeutic_area",
            y="enrolled",
            color="therapeutic_area",
            title=f"Enrolled by Therapeutic Area ({selected_period})",
            labels={"enrolled": "Cumulative Enrolled (patients)", "therapeutic_area": "Therapeutic Area"},
        )
        fig_ta.update_layout(showlegend=False)
        st.plotly_chart(fig_ta, use_container_width=True)

    with col_right:
        sev_df = snap_df["risk_severity"].value_counts().reset_index()
        sev_df.columns = ["risk_severity", "site_count"]
        fig_sev_ov = px.bar(
            sev_df,
            x="risk_severity",
            y="site_count",
            color="risk_severity",
            title=f"Risk Severity Mix ({selected_period})",
            labels={"site_count": "Sites", "risk_severity": "Risk Severity"},
        )
        fig_sev_ov.update_layout(showlegend=False)
        st.plotly_chart(fig_sev_ov, use_container_width=True)

    m_trend = (
        trend_df.groupby("reporting_month", as_index=False)
        .agg(
            monthly_enrolled=("patients_enrolled_this_month", "sum"),
            cum_enrolled=("cumulative_patients_enrolled", "sum"),
            cum_planned=("planned_cumulative_enrollment_to_date", "sum"),
        )
        .sort_values("reporting_month")
    )
    fig_trend = go.Figure()
    fig_trend.add_trace(
        go.Scatter(
            x=m_trend["reporting_month"],
            y=m_trend["cum_enrolled"],
            mode="lines+markers",
            name="Cumulative Enrolled (patients)",
        )
    )
    fig_trend.add_trace(
        go.Scatter(
            x=m_trend["reporting_month"],
            y=m_trend["cum_planned"],
            mode="lines+markers",
            name="Planned Cumulative to Date (patients)",
        )
    )
    fig_trend.add_trace(
        go.Bar(
            x=m_trend["reporting_month"],
            y=m_trend["monthly_enrolled"],
            name="Monthly Enrolled (patients)",
            opacity=0.35,
        )
    )
    fig_trend.update_layout(
        title="Portfolio Enrollment Trajectory Through Selected Period",
        xaxis_title="Reporting Month",
        yaxis_title="Patients",
    )
    st.plotly_chart(fig_trend, use_container_width=True)


# ---------------- VIEW 2: STUDY PERFORMANCE ----------------
elif page == "Study Performance":
    st.header("Study Performance")

    available_study_ids = sorted(snap_df["study_id"].unique().tolist())
    focus_study = st.selectbox(
        "Select Study to Inspect",
        options=available_study_ids,
        format_func=lambda x: study_labels.get(x, x),
    )

    s_snap = snap_df[snap_df["study_id"] == focus_study].copy()
    s_trend = trend_df[trend_df["study_id"] == focus_study].copy()

    if s_snap.empty:
        render_empty_state("No site records found for this study under the current filters.")
    else:
        s_info = s_snap.iloc[0]
        s_enrolled = int(s_snap["cumulative_patients_enrolled"].sum())
        s_planned = float(s_snap["planned_cumulative_enrollment_to_date"].sum())
        s_target = int(s_info["study_enrollment_target"]) if pd.notna(s_info.get("study_enrollment_target")) else 0
        s_sf_den = int(s_snap["cumulative_patients_screened"].sum())
        s_sf_num = int((s_snap["cumulative_patients_screened"] - s_snap["cumulative_patients_enrolled"]).sum())
        s_sf_pct = (s_sf_num / s_sf_den * 100.0) if s_sf_den > 0 else 0.0

        st.markdown(
            f"**Therapeutic Area:** {s_info.get('therapeutic_area', 'N/A')} | "
            f"**Phase:** {s_info.get('study_phase', 'N/A')} | "
            f"**Status:** {s_info.get('study_status', 'N/A')} | "
            f"**Start Date:** {s_info.get('study_start_date', 'N/A')}"
        )

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Study Sites (Filtered)", f"{s_snap['site_id'].nunique()} sites")
        k2.metric("Cumulative Enrolled", f"{s_enrolled:,} / {s_target:,} target")
        k3.metric("Planned to Date", f"{s_planned:,.1f} pts")
        k4.metric("Cumulative Screen Fail Rate", f"{s_sf_pct:.1f}%")

        st_m = (
            s_trend.groupby("reporting_month", as_index=False)
            .agg(
                cum_enrolled=("cumulative_patients_enrolled", "sum"),
                cum_planned=("planned_cumulative_enrollment_to_date", "sum"),
            )
            .sort_values("reporting_month")
        )
        fig_s = px.line(
            st_m,
            x="reporting_month",
            y=["cum_enrolled", "cum_planned"],
            markers=True,
            title=f"{focus_study} Cumulative vs. Planned Enrollment Over Time",
            labels={"value": "Patients", "reporting_month": "Reporting Month", "variable": "Series"},
        )
        st.plotly_chart(fig_s, use_container_width=True)

        st.subheader("Sites in Selected Study")
        display_cols = [
            "site_id",
            "site_name",
            "country",
            "site_activation_date",
            "investigator_experience_years",
            "cumulative_patients_screened",
            "cumulative_patients_enrolled",
            "planned_cumulative_enrollment_to_date",
            "site_enrollment_target",
            "enrollment_achievement_pct",
            "risk_severity",
            "risk_flags",
        ]
        st.dataframe(
            s_snap[display_cols].sort_values("cumulative_patients_enrolled", ascending=False),
            use_container_width=True,
            hide_index=True,
        )


# ---------------- VIEW 3: SITE PERFORMANCE ----------------
elif page == "Site Performance":
    st.header("Site Performance Comparison & Drill-Down")

    severity_filter = st.multiselect(
        "Filter by Risk Severity",
        options=["High Risk", "Medium Risk", "Ramp-Up", "On Track"],
        default=["High Risk", "Medium Risk", "Ramp-Up", "On Track"],
    )
    site_search = st.text_input("Search by Site ID or Site Name", value="").strip().lower()

    view_sites = snap_df[snap_df["risk_severity"].isin(severity_filter)].copy()
    if site_search:
        view_sites = view_sites[
            view_sites["site_id"].str.lower().str.contains(site_search, na=False)
            | view_sites["site_name"].str.lower().str.contains(site_search, na=False)
        ]

    if view_sites.empty:
        render_empty_state("No sites match the selected risk severity or search term.")
    else:
        scatter_df = view_sites.dropna(subset=["cum_screen_fail_rate"]).copy()
        scatter_df["cum_screen_fail_pct"] = scatter_df["cum_screen_fail_rate"] * 100.0
        fig_sc = px.scatter(
            scatter_df,
            x="cum_screen_fail_pct",
            y="enrollment_achievement_pct",
            color="risk_severity",
            size="site_enrollment_target",
            hover_data=["site_id", "site_name", "country", "study_id", "cumulative_patients_enrolled"],
            title="Enrollment Achievement (% of Planned) vs. Cumulative Screen Failure Rate (%)",
            labels={
                "cum_screen_fail_pct": "Cumulative Screen Failure Rate (%)",
                "enrollment_achievement_pct": "Enrollment Achievement vs. Planned (%)",
                "risk_severity": "Risk Severity",
            },
        )
        st.plotly_chart(fig_sc, use_container_width=True)

        cols = [
            "site_id",
            "site_name",
            "study_id",
            "country",
            "therapeutic_area",
            "investigator_experience_years",
            "patients_enrolled_this_month",
            "cumulative_patients_enrolled",
            "planned_cumulative_enrollment_to_date",
            "enrollment_achievement_pct",
            "consecutive_zero_enroll_months",
            "risk_severity",
            "risk_flags",
        ]
        st.dataframe(
            view_sites[cols].sort_values(["risk_severity", "enrollment_achievement_pct"], ascending=[True, True]),
            use_container_width=True,
            hide_index=True,
        )

        st.subheader("Single-Site Monthly History")
        selected_site_id = st.selectbox("Select Site ID", options=sorted(view_sites["site_id"].unique().tolist()))
        single_hist = trend_df[trend_df["site_id"] == selected_site_id].sort_values("reporting_month")
        if not single_hist.empty:
            fig_site = px.bar(
                single_hist,
                x="reporting_month",
                y=["patients_screened_this_month", "screen_failures_this_month", "patients_enrolled_this_month"],
                barmode="group",
                title=f"{selected_site_id} Monthly Screening, Screen Failures & Enrollment",
                labels={"value": "Patients", "reporting_month": "Reporting Month", "variable": "Count Type"},
            )
            st.plotly_chart(fig_site, use_container_width=True)


# ---------------- VIEW 4: RISK & OPPORTUNITIES ----------------
elif page == "Risk & Opportunities":
    st.header("Risk Identification & Selection Opportunities")

    risk_only = snap_df[snap_df["risk_severity"].isin(["High Risk", "Medium Risk"])].copy()
    opportunities = snap_df[
        (snap_df["risk_severity"] == "On Track")
        & (snap_df["enrollment_achievement_pct"].fillna(0) >= 100.0)
    ].copy()

    col_r, col_o = st.columns(2)
    with col_r:
        sev_counts = snap_df["risk_severity"].value_counts().reset_index()
        sev_counts.columns = ["risk_severity", "site_count"]
        fig_sev = px.bar(
            sev_counts,
            x="risk_severity",
            y="site_count",
            color="risk_severity",
            title=f"Site Risk Classification Breakdown ({selected_period})",
            labels={"site_count": "Number of Sites", "risk_severity": "Severity"},
        )
        fig_sev.update_layout(showlegend=False)
        st.plotly_chart(fig_sev, use_container_width=True)

    with col_o:
        st.metric("At-Risk Sites (High + Medium)", f"{len(risk_only)} sites")
        st.metric("Benchmark Sites (>= 100% Planned & On Track)", f"{len(opportunities)} sites")
        if not opportunities.empty:
            avg_exp_bench = opportunities["investigator_experience_years"].mean()
            st.metric("Avg PI Experience (Benchmark Sites)", f"{avg_exp_bench:.1f} years")

    st.subheader("Sites Requiring Intervention")
    if risk_only.empty:
        render_empty_state("No High Risk or Medium Risk sites under current thresholds and filters.")
    else:
        risk_cols = [
            "site_id",
            "site_name",
            "study_id",
            "country",
            "therapeutic_area",
            "risk_severity",
            "risk_flags",
            "enrollment_achievement_pct",
            "consecutive_zero_enroll_months",
            "recommended_action",
        ]
        st.dataframe(
            risk_only[risk_cols].sort_values(["risk_severity", "consecutive_zero_enroll_months"], ascending=[True, False]),
            use_container_width=True,
            hide_index=True,
        )

    st.subheader("High-Performing Benchmark Sites (Future Site Selection Signals)")
    if opportunities.empty:
        render_empty_state("No sites currently meet >= 100% of planned cumulative enrollment with On Track status under these filters.")
    else:
        opp_cols = [
            "site_id",
            "site_name",
            "study_id",
            "country",
            "region",
            "therapeutic_area",
            "investigator_experience_years",
            "cumulative_patients_enrolled",
            "planned_cumulative_enrollment_to_date",
            "enrollment_achievement_pct",
        ]
        st.dataframe(
            opportunities[opp_cols].sort_values("enrollment_achievement_pct", ascending=False),
            use_container_width=True,
            hide_index=True,
        )


# ---------------- VIEW 5: AI INSIGHTS ----------------
elif page == "AI Insights":
    st.header("AI-Generated Performance & Selection Insights")
    st.caption("Rule-grounded analytical summary generated dynamically from the filtered dataset and active risk thresholds.")

    total_sites = snap_df["site_id"].nunique()
    high_risk_df = snap_df[snap_df["risk_severity"] == "High Risk"]
    med_risk_df = snap_df[snap_df["risk_severity"] == "Medium Risk"]
    stalled_df = snap_df[snap_df["risk_flags"].str.contains("Stalled Recruitment", na=False)]
    high_sf_df = snap_df[snap_df["risk_flags"].str.contains("High Screen Failure Rate", na=False)]
    bench_df = snap_df[
        (snap_df["risk_severity"] == "On Track")
        & (snap_df["enrollment_achievement_pct"].fillna(0) >= 100.0)
    ]

    st.subheader("1. Executive Portfolio Summary")
    st.write(
        f"Across **{total_sites}** filtered sites in **{selected_period}**, **{len(high_risk_df)}** sites are classified as **High Risk** "
        f"and **{len(med_risk_df)}** as **Medium Risk**, while **{len(bench_df)}** sites are meeting or exceeding **100%** of planned cumulative enrollment."
    )

    st.subheader("2. Key Operational Bottlenecks & Recommended Actions")
    if not high_risk_df.empty:
        for _, r in high_risk_df.head(5).iterrows():
            ach_str = f"{r['enrollment_achievement_pct']:.1f}%" if pd.notna(r["enrollment_achievement_pct"]) else "N/A (0 planned)"
            st.markdown(
                f"- **{r['site_id']} ({r['site_name']})** — *{r['study_id']} | {r['country']} | {r['therapeutic_area']}*: "
                f"Flags: **{r['risk_flags']}** | Achievement vs. Planned: **{ach_str}** | "
                f"Consecutive 0-enrollment months: **{int(r['consecutive_zero_enroll_months'])}**. "
                f"**Action:** {r['recommended_action']}"
            )
    else:
        st.write("No High Risk sites detected under the current filter and threshold settings.")

    st.markdown(
        f"- **Screening Efficiency Check:** **{len(high_sf_df)}** filtered sites exceed the **{sf_threshold_pct}%** cumulative screen-failure threshold "
        f"(with at least **{min_screens_for_sf}** screened patients). **Action:** Audit screening eligibility checklists and diagnostic turnaround times."
    )
    st.markdown(
        f"- **Recruitment Continuity Check:** **{len(stalled_df)}** filtered sites have recorded **>= {stalled_months_threshold}** consecutive months with zero enrollments. "
        f"**Action:** Prioritize site coordinator outreach and patient referral reviews."
    )

    st.subheader("3. Learnings for Future Site Selection")
    if not bench_df.empty:
        top_countries = bench_df["country"].value_counts().head(3).to_dict()
        top_ta = bench_df["therapeutic_area"].value_counts().head(3).to_dict()
        avg_pi_bench = bench_df["investigator_experience_years"].mean()
        avg_pi_risk = high_risk_df["investigator_experience_years"].mean() if not high_risk_df.empty else np.nan

        pi_comp_text = (
            f"Average PI experience among benchmark sites is **{avg_pi_bench:.1f} years**"
            + (f" versus **{avg_pi_risk:.1f} years** among High Risk sites." if pd.notna(avg_pi_risk) else ".")
        )
        st.markdown(
            f"- **Top Benchmark Geographies:** {', '.join([f'{k} ({v})' for k, v in top_countries.items()])}."
        )
        st.markdown(
            f"- **Top Benchmark Therapeutic Areas:** {', '.join([f'{k} ({v})' for k, v in top_ta.items()])}."
        )
        st.markdown(f"- **Investigator Experience Signal:** {pi_comp_text}")
    else:
        st.write("No benchmark sites (>= 100% planned enrollment and On Track) appear in the current selection.")