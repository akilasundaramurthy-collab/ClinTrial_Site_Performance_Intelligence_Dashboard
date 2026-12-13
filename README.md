# Clinical Trial Site Performance Intelligence Dashboard

An interactive Streamlit web application built with Python, `pandas`, and `Plotly` to monitor clinical trial site performance at both the **portfolio** and **study/site** levels, flag operational risks with tenure-aware rules, and surface evidence-based insights to support future site selection[cite: 1, 5, 6].

> **Synthetic Data Notice:** All datasets (`Studies.csv`, `Sites.csv`, and `Site_Metrics.csv`) are synthetic and fictional for prototyping and coursework purposes. No real company, study, or patient data is used[cite: 2, 6].

---

## Project Overview & Context

* **Course / Assignment:** Gen Academy — Data Analysis with Vibe Coding (Week 1, **Path C: Build Your Own Vibe-Coded App**)[cite: 1, 8]
* **Problem Addressed:** Clinical operations and site selection teams need visibility across trials, countries, and therapeutic areas without conflating early ramp-up sites with chronically underperforming sites—while connecting historical recruitment and screening patterns back to future site selection[cite: 3, 4, 6].

---

## Dataset Structure

The application joins three CSV files on `study_id` and `site_id`:

* **`Studies.csv` (10 studies):** `study_id`, `study_name`, `therapeutic_area`, `study_phase`, `study_start_date`, `study_status`, `study_enrollment_target`, and `planned_recruitment_months`[cite: 7].
* **`Sites.csv` (100 sites):** `site_id`, `study_id`, `site_name`, `country`, `region`, `therapeutic_area`, `site_activation_date`, `site_status`, `site_enrollment_target`, and `investigator_experience_years` across 5 countries (United Kingdom, Spain, Poland, Japan, United States) and 5 therapeutic areas (Oncology, Cardiology, Neurology, Immunology, Endocrinology)[cite: 7].
* **`Site_Metrics.csv` (600 monthly records):** Monthly metrics from `2026-06` through `2026-11`, including `reporting_month`, `patients_screened_this_month`, `screen_failures_this_month`, `patients_enrolled_this_month`, `cumulative_patients_screened`, `cumulative_patients_enrolled`, `planned_cumulative_enrollment_to_date`, and `last_enrollment_date`[cite: 7].

---

## Application Views & Features

* **Portfolio Overview:** Displays active studies, active sites, cumulative enrollment vs. target, achievement vs. planned cumulative enrollment, and sites needing attention, alongside country, therapeutic area, risk severity mix, and monthly/cumulative trajectory charts[cite: 5].
* **Study Performance:** Drill into an individual trial's metadata, enrollment against target, cumulative screen-failure rate, enrollment trajectory, and site-level table[cite: 5].
* **Site Performance:** Compare sites via a screen-failure vs. enrollment-achievement scatter plot, filter by risk severity, search by site ID or name, and inspect individual site monthly screening/enrollment history[cite: 5].
* **Risk & Opportunities:** Separates sites requiring intervention (with concrete operational actions) from high-performing benchmark sites (`>= 100%` of planned cumulative enrollment and `On Track`)[cite: 5, 6].
* **AI Insights:** Generates rule-grounded executive summaries, high-risk site action items, screening/continuity checks, and site-selection takeaways from the active filter slice[cite: 5].
* **Global Filters & Live Threshold Controls:** Filter across reporting period, study, therapeutic area, and country, adjust risk thresholds in the sidebar with an immediate live risk-impact readout, and optionally upload replacement CSVs in the sidebar[cite: 5, 6].

---

## Configurable Risk Rules & Ramp-Up Handling

* **Ramp-Up Grace Period:** Sites within `days_since_activation <= ramp_up_days` (default `90` days, configurable `30–180` days relative to the selected reporting month's end date) are placed in a grace window (or flagged as *Startup Delay (Ramp-Up)* if `> 60` days active with `0` cumulative enrollments) rather than being penalized as chronically behind pace[cite: 6].
* **Stalled Recruitment:** Triggered for established sites with consecutive zero-enrollment months `>= stalled_months_threshold` (default `2` months)[cite: 3].
* **Enrollment Behind Pace:** Triggered when `cumulative_patients_enrolled / planned_cumulative_enrollment_to_date` falls below `pace_threshold` (default `70%`, configurable `25–95%`)[cite: 3].
* **High Screen Failure Rate:** Triggered when cumulative screen-failure rate exceeds `sf_threshold` (default `90%`, configurable `75–98%`) with at least `min_screens_for_sf` (default `5`) cumulative screened patients[cite: 3].
* **Low Recruitment Momentum & Investigator Experience:** Tracks 3-month rolling enrollment momentum against required monthly run rate (`< 0.50x`) and flags low PI experience (`< 5` years by default, configurable `1–10` years) as supporting context[cite: 4].

---

## Repository Contents

```text
├── app.py              # Streamlit application, metric calculations, risk engine & views
├── requirements.txt    # Python dependencies
├── Studies.csv         # Synthetic study-level dataset
├── Sites.csv           # Synthetic site-level dataset
├── Site_Metrics.csv    # Synthetic monthly site performance dataset
└── README.md           # Project documentation
```

---

## Setup & Running Locally

1. **Clone the repository and enter the project folder:**
   ```bash
   git clone <your-repo-url>
   cd <your-repo-folder>
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
   *(If `streamlit` is not on your `PATH`, run via your Python executable, e.g., `python3 -m streamlit run app.py`.)*

3. **Launch the dashboard:**
   ```bash
   streamlit run app.py
   ```
