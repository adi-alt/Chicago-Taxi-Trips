# End-to-End Machine Learning Playbook: From Raw CSV to Production & Interviews

> **How to use this guide:**
> This document is designed to train you to think and work like a real-world Machine Learning Engineer when handed **nothing except a raw CSV**—starting with your dataset, `chicago_taxi_trips_2016_06.csv` (`1,934,479` rows × `20` columns, ~210 MB).
>
> **No code is written for you here.** Instead, this guide teaches you *what* to investigate, *why* each step exists, *how* to make engineering decisions, *what traps break real projects*, and *how interviewers test every single phase*. Work through the phases in exact order and write every line of code yourself.

---

## Table of Contents
1. [The Big Picture: The True ML Lifecycle](#1-the-big-picture-the-true-ml-lifecycle)
2. [Phase 0: First Contact & Data Triage (Before Any Math)](#2-phase-0-first-contact--data-triage-before-any-math)
3. [Phase 1: Problem Statement Identification & Business Framing](#3-phase-1-problem-statement-identification--business-framing)
4. [Phase 2: Exploratory Data Analysis (EDA) — Detective Work](#4-phase-2-exploratory-data-analysis-eda--detective-work)
5. [Phase 3: Data Cleaning & Integrity Practices](#5-phase-3-data-cleaning--integrity-practices)
6. [Phase 4: Data Splitting & Leakage Prevention (Before Feature Engineering!)](#6-phase-4-data-splitting--leakage-prevention-before-feature-engineering)
7. [Phase 5: Feature Identification, Engineering, Encoding & Scaling](#7-phase-5-feature-identification-engineering-encoding--scaling)
8. [Phase 6: Model Selection — From Dumb Baseline to Production Candidate](#8-phase-6-model-selection--from-dumb-baseline-to-production-candidate)
9. [Phase 7: Validation, Metrics, Tuning & Error Analysis](#9-phase-7-validation-metrics-tuning--error-analysis)
10. [Phase 8: Final Testing, Interpretability & Real-World Production](#10-phase-8-final-testing-interpretability--real-world-production)
11. [Phase 9: Your Self-Coding Project Checklist](#11-phase-9-your-self-coding-project-checklist)
12. [Phase 10: 25 High-Signal Interview Questions Grounded in This Project](#12-phase-10-25-high-signal-interview-questions-grounded-in-this-project)

---

## 1. The Big Picture: The True ML Lifecycle

Beginners think Machine Learning is:
`Load CSV -> Fill NaNs -> train_test_split -> XGBoost -> Check Accuracy`.

That pipeline fails in real companies and fails in interviews because it skips **problem framing**, **temporal reality**, and **leakage hygiene**. The real-world order of operations is strictly:

```text
Raw CSV
  │
  ▼
[Phase 0] Data Triage, Memory Strategy & Semantic Schema Audit
  │
  ▼
[Phase 1] Problem Framing & Defining the "Prediction Moment" (t₀)
  │
  ▼
[Phase 2] Exploratory Data Analysis (EDA) & Domain Sanity Equations
  │
  ▼
[Phase 3] Structural Data Cleaning & Impossible-Record Filtering
  │
  ▼
[Phase 4] Train / Validation / Test Split  ◄── CRITICAL BOUNDARY (No global stats past here!)
  │
  ▼
[Phase 5] Imputation, Feature Engineering, Encoding & Scaling (Fit on Train ONLY)
  │
  ▼
[Phase 6] Non-ML Baseline -> Simple Linear Model -> Tree/Ensemble Models
  │
  ▼
[Phase 7] Metric Alignment, Cross-Validation, Hyperparameter Tuning & Error Analysis
  │
  ▼
[Phase 8] One-Time Holdout Test Evaluation, Interpretability (SHAP) & Drift Planning
```

> **Why is Splitting (Phase 4) BEFORE Imputation, Feature Engineering, and Scaling (Phase 5)?**
> Because any calculation that looks across rows (mean, median, standard deviation, target average, quantiles, vocabulary of categories) learns information from the dataset. If your validation or test rows participate in that calculation, future/unseen information leaks into your training pipeline, giving you fake metrics that collapse in production.

---

## 2. Phase 0: First Contact & Data Triage (Before Any Math)

When someone hands you an unfamiliar CSV and says *"do something useful with this"*, spend your first 30 minutes answering **structural** questions before plotting anything or picking a target.

### 2.1 Scale & Hardware Hygiene
* Check file size on disk, total row count, and column count first.
* Your CSV is ~210 MB on disk with `1,934,479` rows. When loaded naively into memory (e.g., default 64-bit floats, 64-bit ints, and Python string objects), a 210 MB CSV easily expands to **1.2 GB–2.5 GB in RAM**, and copying DataFrames 4–5 times during cleaning will freeze a laptop.
* **Practical habits you should code yourself:**
  1. Inspect the first 10–20 rows and column names first without loading the whole file.
  2. Downcast numeric types (`float64` -> `float32`, `int64` -> `int32` or `int16`) where precision allows.
  3. Store repeated strings (`payment_type`) as categorical types rather than raw Python strings.
  4. During fast visual exploration, feel free to take a stratified or uniform random sample (e.g., `100,000` rows) to iterate on plots in 1 second—**but verify final statistics and train final models thoughtfully** (and if sampling time-series data, never break time windows!).

### 2.2 Syntactic Type vs. Semantic Type (A Classic Trap)
A library like `pandas` guesses **syntactic types** (does the text look like digits or letters?). Your job as an engineer is to assign **semantic types** (what does the number *mean* in the physical world?).

Go through all 20 columns of `chicago_taxi_trips_2016_06.csv` and write your own **Data Dictionary** classifying each column into one of these semantic buckets:

| Semantic Type | Meaning | Math Allowed? | Examples in Your CSV |
| :--- | :--- | :--- | :--- |
| **Entity Identifier (ID)** | Arbitrary label naming an actor/vehicle | Counting, grouping (`taxi_id` has 5,971 unique IDs). **Never** add, subtract, or multiply! | `taxi_id`, `company` (coded as numbers like `107`, `101`!) |
| **Timestamp / Event Time** | Point on a timeline | Differences (duration), ordering, calendar extraction | `trip_start_timestamp`, `trip_end_timestamp` |
| **Continuous Physical Quantity** | Real-world measurement with units & magnitude | Ratios, differences, averages, log transforms | `trip_seconds`, `trip_miles` |
| **Monetary / Accounting Value** | Currency amounts (often linked by accounting formulas) | Sums, ratios, percentages, log transforms | `fare`, `tips`, `tolls`, `extras`, `trip_total` |
| **Nominal Categorical** | Unordered discrete groups | Equality checks, frequency, one-hot / target encoding | `payment_type` |
| **Spatial Zone / Anonymized Bin** | Discrete geographic region or hashed/indexed coordinate | Grouping, lookup pairs. **Wait—verify before doing geometry!** | `pickup_community_area`, `dropoff_community_area`, `pickup_census_tract`, `dropoff_census_tract`, *and look closely at the latitude/longitude columns!* |

> **Critical Discovery Exercise for You:**
> Print the minimum, maximum, and 10 sample values of `pickup_latitude` and `pickup_longitude`. Real Chicago GPS coordinates are around `41.88° N, -87.63° W`. In your CSV, you will see integers like `167`, `754`, `225`, `6`!
> **Why?** For privacy, the dataset creator replaced exact lat/lon values with **anonymized integer location indices** (and rounded timestamps to 15-minute blocks).
> **Lesson:** If you blindly plugged `pickup_latitude` and `pickup_longitude` into a Haversine distance formula without looking at the raw values first, your entire feature engineering pipeline would compute complete nonsense. **Always eyeball raw rows!**

### 2.3 Initial Integrity Audit
Write a small profiling summary table for yourself containing, for every column:
1. Syntactic dtype vs. your assigned Semantic type
2. Non-null count and **Missing Percentage (%)**
3. Number of unique values (**Cardinality**)
4. Top 3 most frequent values
5. Min, 1st percentile, 25th, Median (50th), Mean, 75th, 99th percentile, Max (for true numerical columns)

> **Interview POV:** *"You just received a 2-million-row CSV with 20 columns and no documentation. Walk me through your first 20 minutes."*
> Strong candidates mention: checking row/column scale and memory footprint, inspecting raw rows (head/tail/random sample) rather than just `.describe()`, separating syntactic numeric columns from disguised categorical IDs, checking date range coverage, and building a missingness + cardinality profile before touching any model.

---

## 3. Phase 1: Problem Statement Identification & Business Framing

In school, someone tells you: *"Column Y is the target."*
In the real world, a product manager dumps a database table of historical logs on your desk and asks: *"How can we use ML here?"*

### 3.1 The Golden Concept: The "Prediction Moment" ($t_0$)
Every ML model makes a prediction **at a specific moment in time** ($t_0$) to help a human or software system make a **decision**.

Before choosing a target column, you must define:
1. **Who is the user of the prediction?** (Rider opening an app? Driver choosing where to wait? Dispatch system pricing a ride? Fraud team auditing receipts?)
2. **When does the model run ($t_0$)?**
3. **What information actually exists in the database at $t_0$?**

Let's see how the **exact same CSV** yields completely different ML projects depending on your choice of $t_0$ and Unit of Analysis:

#### Option A: Upfront Fare or ETA Estimation (Pre-Trip Supervised Regression)
* **Business Context:** A rider enters pickup and dropoff locations at 5:15 PM and wants an upfront price (`fare`) or estimated travel time (`trip_seconds`) *before getting in the cab*.
* **Unit of Analysis:** 1 row = 1 trip.
* **Prediction Moment ($t_0$):** The moment the ride is requested (`trip_start_timestamp`).
* **Target ($y$):** `fare` (or `trip_seconds`).
* **What does NOT exist at $t_0$?** `trip_end_timestamp`, `trip_total`, `tips`, `tolls`, `extras`, `payment_type`, and—crucially—the *actual* `trip_seconds` and *actual* `trip_miles` measured by the taximeter during the ride! (You would have to estimate expected distance/time from historical route averages between pickup and dropoff areas!)

#### Option B: Post-Ride Meter Audit / Anomaly Detection or Dynamic Pricing Benchmark
* **Business Context:** Given a trip's distance (`trip_miles`), duration (`trip_seconds`), route, and time of day, what *should* the `fare` be?
* **Note:** Because taximeters calculate `fare` largely from `trip_miles` and `trip_seconds` via a regulated formula, predicting `fare` *using* `trip_miles` and `trip_seconds` will easily hit very high accuracy—mostly recovering the city's taximeter tariff formula plus surcharges. Know *why* a problem is easy or hard before bragging about a `0.98` $R^2$!

#### Option C: Driver Tip Prediction (Supervised Classification or Regression)
* **Business Context:** Understand tipping behavior or estimate expected driver earnings on **Credit Card** rides.
* **Unit of Analysis:** 1 row = 1 **Credit Card** trip (Why? Because Cash tips are not recorded by the meter—including Cash rows mixes "rider gave \$0 tip" with "rider tipped \$5 in cash off-the-record", corrupting your ground truth labels!).
* **Prediction Moment ($t_0$):** Just before payment is swiped at ride completion.
* **Target ($y$):** Binary classification (`tips > 0`, or generous tip `tips / fare >= 0.20`) OR regression (`tips` or `tip_percentage`).
* **Forbidden column:** `trip_total` (because `trip_total = fare + tips + tolls + extras`; leaving `trip_total` and `fare` in allows the model to compute `trip_total - fare` and cheat!).

#### Option D: Spatio-Temporal Taxi Demand Forecasting (Aggregated Time-Series Regression)
* **Business Context:** Tell idle drivers which Chicago `pickup_community_area` will have the most ride requests in the *next* 15 or 60 minutes so fleet supply matches rider demand.
* **Unit of Analysis:** You **transform** the dataset! Instead of 1 row = 1 trip, you group by `(pickup_community_area, time_bucket)` and count trips, so 1 row = `(Area 8, 2016-06-05 19:15, ride_count = 142)`.
* **Prediction Moment ($t_0$):** `19:00`, predicting demand for `19:15` (or `19:00–20:00`) using lagged counts from `18:45`, `18:30`, yesterday at `19:15`, and last week at `19:15`.

#### Option E: Unsupervised Segmentation (No Target $y$)
* **Business Context:** Cluster the 5,971 `taxi_id`s into driver operating archetypes (airport specialists, downtown short-hop rush-hour drivers, night-shift owls, full-time vs part-time) by aggregating trip behaviors per `taxi_id`.

### 3.2 How to Pick Your Problem Statement
Pick **one** primary problem statement (or two contrasting ones, e.g., Pre-Trip ETA/Fare Regression + Area Demand Forecasting) and write a 5-line **Project Charter** before moving to Phase 2:
1. **Task Type:** (e.g., Supervised Regression)
2. **Target Variable ($y$):** exact mathematical definition and units
3. **Unit of Analysis:** what one row represents
4. **Prediction Moment ($t_0$):** exact point in the lifecycle
5. **Success Metric:** both statistical (e.g., MAE in minutes/dollars) and baseline to beat

> **Interview POV:** *"Why did you filter out Cash trips when predicting tips?"*
> Answering *"Because `tips == 0` in Cash rows represents **label measurement censorship** (unobserved off-system cash tips), not true zero-tip behavior—training on them introduces severe systematic label noise"* immediately signals senior-level data intuition.

---

## 4. Phase 2: Exploratory Data Analysis (EDA) — Detective Work

Bad EDA is plotting 25 histograms with default settings and writing *"fare is right-skewed."*
Great EDA is **writing hypotheses, testing them with data, and translating every finding into an actionable preprocessing or modeling decision.**

Every single chart or table you produce in your notebook should end with a 1-sentence bullet: **`-> Modeling Action:`**.

### 4.1 Univariate Analysis (One Column at a Time)

#### A. For Continuous Numerical Columns (`trip_seconds`, `trip_miles`, `fare`, `tips`, `tolls`, `extras`, `trip_total`)
Investigate five properties:
1. **Central Tendency vs. Skewness:** Compare `Mean` vs `Median`. When `Mean >> Median`, your distribution has a heavy right tail. Standard histograms will look like a single tall bar on the left and empty space up to `9752.13`.
   * *How to inspect properly:* Plot histograms on both raw scale (clipped at the 99th percentile so you can actually see the body) **and** on a `log(1 + x)` scale! Print fine-grained percentiles: `[0%, 0.1%, 1%, 5%, 25%, 50%, 75%, 95%, 99%, 99.9%, 100%]`.
2. **Zero-Inflation (Spikes at Exactly `0`):**
   * Count exact zeros (`x == 0`) separately from small positives (`0 < x < 1`).
   * In your CSV, roughly **25% of rows have `trip_miles == 0`** and **10% have `trip_seconds == 0`**. Why? Investigate! Are they cancelled rides (`fare == 0`)? Flat-rate negotiated rides (`fare == 35.00`, `miles == 0`)? Broken odometer pulses where time ticked (`trip_seconds == 900`) and meter charged by time, while miles stayed `0`?
3. **Negative or Physically Impossible Values:** Check `x < 0` and extreme upper bounds (e.g., `trip_seconds == 86,394`, which is 23 hours 59 minutes 54 seconds—likely a driver who forgot to turn off the meter!).
4. **Discretization / Rounding Artifacts:**
   * Check whether `trip_seconds` comes in multiples of `60` (minute-rounded by certain cab companies!) vs exact seconds.
   * Check whether `fare` clusters at specific flat rates or `\$0.25` meter increments.

#### B. For Categorical & ID Columns (`payment_type`, `company`, `taxi_id`, `pickup_community_area`, `dropoff_community_area`)
1. **Frequency Table & Cumulative Share (Pareto Analysis):**
   * Do the top 5 community areas account for 70% of all pickups?
   * Do 10 cab companies run 85% of rides while 30 companies have fewer than 100 rides?
2. **Dirty Category Labels / Typos:**
   * Look closely at `payment_type` unique values in your CSV: `'Cash'`, `'Credit Card'`, `'No Charge'`, `'Unknown'`, `'Dispute'`, `'Pcard'`, `'Prcard'`. Notice `'Pcard'` vs `'Prcard'`! Are those both prepaid/procurement cards with inconsistent spelling across taxi meter vendors? Check which `company` values produce `'Pcard'` vs `'Prcard'`!
3. **High-Cardinality Tail:**
   * `taxi_id` has ~5,971 unique vehicles. How many trips does the busiest taxi take in June vs the least active taxi? (Check if any single `taxi_id` took an impossible 2,500 trips in one month—which might mean a shared fleet placeholder ID!)

#### C. For Timestamps (`trip_start_timestamp`, `trip_end_timestamp`)
1. **Date Span & Completeness:** Plot total trip count **per day** from June 1 to June 30, 2016. Are all 30 days present? Is there a sudden drop on one Tuesday (indicating an ingestion outage in the city's database)?
2. **Resolution Check:** Verify the minute/second values—every timestamp is rounded to `00`, `15`, `30`, or `45` minutes!
   * *Think about what this means!* A 6-minute trip starting at `19:11` and ending at `19:17` gets recorded as `trip_start = 19:15:00`, `trip_end = 19:15:00`, while `trip_seconds = 360`! So `trip_end_timestamp - trip_start_timestamp` does **not** equal `trip_seconds` to the exact second—`trip_seconds` has finer precision than the rounded timestamps!

### 4.2 Domain Sanity Equations (Cross-Column Consistency)
Real datasets obey physical and accounting laws. Test these explicitly:

1. **The Accounting Equation:**
   $$\text{residual} = \text{trip\_total} - (\text{fare} + \text{tips} + \text{tolls} + \text{extras})$$
   * In ~84% of rows, this residual is `0.00`. In ~16% (`305,573` rows), it is non-zero! Investigate those rows: Is `residual` always positive? Is it only on `Credit Card` trips (e.g., a `\$0.50` electronic payment fee or percentage surcharge not stored in `extras`)?
2. **The Physics (Speed) Equation:**
   $$\text{speed\_mph} = \frac{\text{trip\_miles}}{\text{trip\_seconds} / 3600}$$
   * Compute this where `trip_seconds > 0` and `trip_miles > 0`.
   * What fraction of trips travel faster than `80 mph` (impossible in Chicago) or slower than `0.5 mph` (stationary meter)?
3. **The Taximeter Tariff Equation:**
   * Plot `fare` vs `trip_miles` and `fare` vs `trip_seconds`. In Chicago (2016), standard meter fares had a base flag-pull drop (~`\$3.25`) plus a per-mile rate (~`\$2.25`/mile) plus waiting/time charges. Seeing the sharp straight lower-bound line in a scatter plot—and inspecting points far *above* or *below* that line—instantly reveals flat-rate suburbs, negotiated fares, and meter glitches!

### 4.3 Bivariate & Multivariate Analysis
* **Target vs. Every Feature:**
  * Numerical feature vs Numerical target: Scatter plots (on a sample + hexbin/2D density plots so 2M points don't turn into a solid black rectangle!), Pearson correlation ($r$, linear) **and** Spearman rank correlation ($\rho$, monotonic non-linear).
  * Categorical feature vs Numerical target: Boxplots / Violin plots of `fare` or `trip_seconds` grouped by `hour_of_day`, `day_of_week`, `payment_type`, and top 15 `pickup_community_area`s.
* **Spatio-Temporal Interaction (2D Heatmaps):**
  * Build a `7 days × 24 hours` heatmap of trip volume and median trip speed. You should clearly see weekday morning (`7–9 AM`) and evening (`4–7 PM`) commute slowdowns versus Friday/Saturday `11 PM–3 AM` nightlife spikes!
  * Build an **Origin-Destination (O-D) Matrix** of top `pickup_community_area` × `dropoff_community_area` pairs: compare trip count, median miles, median duration, and median `extras` (notice how airport pickups carry specific airport tax surcharges in `extras`!).

### 4.4 Missing Data Forensics: MCAR vs. MAR vs. MNAR
Never blindly fill missing values until you diagnose *why* they are missing. Statistics classifies missingness into three mechanisms:

| Mechanism | Full Name | Meaning | How to Test in Your CSV |
| :--- | :--- | :--- | :--- |
| **MCAR** | Missing Completely at Random | A random cosmic glitch dropped values; missingness is unrelated to anything | Rare in real life (maybe the 16 rows missing `taxi_id` or 35 rows missing `fare`). |
| **MAR** | Missing at Random *(conditional on observed columns)* | Missingness depends systematically on *other columns we can see* | Check if `company` (37% missing) is always missing for certain `taxi_id`s, or if `dropoff_census_tract` (38% missing) is missing whenever `dropoff_community_area` is missing or outside city limits! |
| **MNAR** | Missing Not at Random | Missingness depends on the *unobserved value itself* | Example: trips that leave Chicago city limits into suburban towns (like Evanston or Oak Brook) have **no Chicago Community Area** (`1–77`), so `dropoff_community_area` is null *specifically because the destination is outside the city*! |

> **Aha! Moment on MNAR in Chicago Taxi Data:**
> Test that hypothesis! Compare the median `trip_miles` and `fare` of rows where `pickup_community_area` is **present** (`1–77`) Policy-wise, vs rows where `dropoff_community_area` is **NULL**! If trips with a present pickup area and a NULL dropoff area have much longer `trip_miles` and higher `fare` (or `extras`), you just proved **MNAR**: `dropoff_community_area == NULL` literally means *"Suburban Dropoff Outside Chicago City Limits"*!
> If you blindly imputed `dropoff_community_area` with the mode (Downtown Loop!), you would destroy one of the strongest signals in the entire dataset!

---

## 5. Phase 3: Data Cleaning & Integrity Practices

Cleaning is divided into **stateless row/schema cleaning** (safe before splitting because each row is judged strictly by domain rules, never using test-set statistics) and **statistical imputation** (must happen *after* splitting in Phase 5).

### 5.1 Stateless Cleaning Checklist (Do Before Splitting)
1. **Drop Dead Columns:**
   * `pickup_census_tract` is 100% missing (`1,934,479` nulls). Drop it immediately.
2. **Standardize Formats & Strings:**
   * Parse timestamps cleanly.
   * Strip whitespace and unify obvious category typos *only if* EDA confirmed equivalence (or keep them distinct if uncertain).
3. **Deduplication:**
   * Check exact full-row duplicates (`df.duplicated()`).
   * Check **logical key duplicates**: Can the exact same `taxi_id` start two different trips at the exact same time? *(Careful! Remember timestamps are rounded to 15 minutes! A taxi doing two 4-minute downtown hops at `12:02` and `12:09` will have the **exact same** `(taxi_id, 12:00:00)` timestamp! Do NOT drop rows solely on `(taxi_id, trip_start_timestamp)` without checking if all other columns match!)*
4. **Target-Validity Filtering:**
   * Drop rows where your target $y$ is missing (`NaN`). **Never impute the target variable $y$**—imputing $y$ means training your model to predict your own made-up guesses!
   * If predicting `tips`, filter to valid `Credit Card` transactions.
5. **Hard Physical/Domain Rule Filtering (Train vs. Production Distinction):**
   * Remove physically corrupt records that represent broken sensors rather than real trips, based on transparent domain rules:
     * e.g., negative values (`< 0`), `fare == 0` on supposedly paid rides, `trip_seconds == 0` when modeling trip duration, `trip_miles > 500` inside a single taxi shift, or implied speeds `> 100 mph`.
   * **Document exact row counts dropped at every rule!** (e.g., *"Rule 1 dropped 35 rows (0.002%); Rule 2 dropped ..."*). If a single rule drops 30% of your data (like `trip_miles == 0` dropping 486k rows!), **pause and think**:
     * Are `trip_miles == 0` rows corrupt for *your* task, or did one specific taxi meter vendor fail to transmit odometer miles while still transmitting valid `fare`, `trip_seconds`, and `community_area`? Always check before throwing away a quarter of your dataset!

> **Crucial Production & Interview Rule on Outliers:**
> * **During Training:** Removing corrupt training outliers helps prevent squared-error loss functions from warping the entire model toward broken meter readings.
> * **During Testing / Production:** In the real world, when a live API request arrives at $t_0$, **you cannot "delete" the user's request!** And if you delete hard/long trips from your holdout test set, you artificially inflate your test score by grading yourself only on easy trips.
> * **Best Practice:** Remove *provably corrupt ground-truth labels* (e.g., broken meter recorded `0 seconds` for a 15-mile trip, so ground truth $y$ is invalid), **keep** genuine heavy-tail trips (e.g., a real 45-mile suburban ride), and cap/clip extreme *input features* at learned training quantiles (Winsorization) if using linear/neural models.

---

## 6. Phase 4: Data Splitting & Leakage Prevention (Before Feature Engineering!)

This is the single most tested topic in technical ML interviews.

### 6.1 Why Three Splits (Train / Validation / Test)?
* **Training Set (~70%):** The model sees $(X, y)$ and adjusts weights/trees.
* **Validation Set (~15%) (or Cross-Validation Folds):** Used repeatedly by *you* to compare features, choose algorithms, pick hyperparameters, and trigger early stopping. Because *you* make decisions based on validation scores, information from the validation set slowly leaks into your design choices.
* **Holdout Test Set (~15%):** Locked in a vault. Touched **once** at the very end of the project to report unbiased generalization performance.

### 6.2 How to Split `chicago_taxi_trips_2016_06.csv` Properly

#### Why Random `train_test_split` Is Wrong Here!
Suppose a massive thunderstorm hits Chicago on June 15 from `5:00 PM` to `6:30 PM`, causing gridlock where 3-mile Loop rides take 55 minutes instead of 12 minutes, and 4,000 taxis are on the road during that storm.
* If you use a **random 80/20 split**, 3,200 rides from that exact `5:15 PM` storm go into `Train`, and 800 rides from that exact same `5:15 PM` storm go into `Test`.
* A complex tree model memorizes `(date=June 15, hour=17:15, area=Loop) -> 55 mins` and looks brilliant on Test!
* Yet in production on July 1, you never have training rows from *the exact hour you are trying to predict*! Random splitting on time-ordered event logs creates **Temporal Lookahead & Co-occurrence Leakage**.

#### Choose the Right Split Strategy:
1. **Chronological (Time-Based) Split — Recommended Default:**
   * Sort by `trip_start_timestamp`.
   * **Train:** June 1 – June 21 (3 full weeks, preserving weekday/weekend balance!)
   * **Validation:** June 22 – June 25
   * **Test:** June 26 – June 30
   * *Tip:* Check that your Train, Val, and Test windows cover both weekdays and weekends (or be aware of day-of-week composition when comparing metrics across splits).
2. **Rolling / Expanding Window Cross-Validation (`TimeSeriesSplit`):**
   * Fold 1: Train Days 1–10 -> Validate Days 11–14
   * Fold 2: Train Days 1–14 -> Validate Days 15–18
   * Fold 3: Train Days 1–18 -> Validate Days 19–22
   * Never let a training fold contain timestamps *after* its validation fold!
3. **Group Split (`GroupKFold` on `taxi_id`) — Specialized Alternative:**
   * Used *only* if your business goal is specifically testing whether driver/vehicle behavioral models generalize to **brand-new taxis never seen during training**.

### 6.3 The 5 Deadly Forms of Data Leakage (Memorize & Audit Against All 5)

1. **Direct Target Equivalence / Proxy Leakage:**
   * Leaving `trip_total` in $X$ when predicting `fare` or `tips`.
   * Leaving `fare` in $X$ when predicting `trip_seconds` for a pre-trip ETA model.
2. **Post-Event ($t > t_0$) Feature Leakage:**
   * Using `trip_end_timestamp`, `tolls`, or `payment_type` for a prediction made at ride pickup ($t_0 = \text{start}$), because a cab driver doesn't know if a street-hail passenger will pay cash or card until the ride ends!
3. **Global Preprocessing Leakage:**
   * Computing `.fillna(df['col'].median())`, `StandardScaler().fit_transform(df)`, or target averages on the whole `df` *before* splitting.
4. **Target Encoding Leakage (Self-Inclusion):**
   * Computing the average `fare` per `taxi_id` on the training set and feeding that average directly back into the same training rows without Out-of-Fold (OOF) separation. Rare `taxi_id`s with 1 trip will have `avg_fare == exact target y`, giving 100% training accuracy and catastrophic overfitting on validation!
5. **Temporal / Aggregated Window Leakage:**
   * Computing "average speed in downtown in the last hour" using a rolling window that accidentally includes `17:15` rides (whose trip didn't *finish* until `17:55`!) when predicting at `17:20`! Always check **when the outcome becomes observable** (`trip_end_timestamp <= t_0`), not just when that past trip started!

> **Self-Check Diagnostic:** Whenever your first model achieves `R² > 0.97` or `AUC > 0.99` on real human/urban behavior data, **do not celebrate—assume you have data leakage** and inspect your top 3 feature importances immediately. 95% of the time, feature #1 is a leaked column.

---

## 7. Phase 5: Feature Identification, Engineering, Encoding & Scaling

Algorithms cannot "understand" Chicago geography or rush hour unless you expose those signals mathematically. **Feature engineering on clean splits beats hyperparameter tuning 10-to-1.**

### 7.1 Missing Value Treatment (Fit on Train, Apply to Val/Test)
* **Categorical / Zone / Bin IDs (`company`, `pickup_community_area`, `dropoff_community_area`, `dropoff_census_tract`, lat/lon bin IDs):**
  * Do **NOT** fill with the most common category! As we saw in Phase 2, missing location often means *"outside Chicago city limits"* and missing `company` means *"independent/unaffiliated taxi"*.
  * Replace nulls with a dedicated explicit category such as `"MISSING"` or `-1`.
* **Continuous Numerical Features (if any missing remain in `X`):**
  * Add a binary flag column `col_is_missing` (`0` or `1`).
  * Impute with the **training set median** (never mean on skewed data!) or group-median learned strictly on `Train`.

### 7.2 High-Impact Feature Engineering Ideas for This Dataset

#### 1. Calendar & Cyclical Time Features (from `trip_start_timestamp`)
* Extract: `hour` (`0–23`), `minute_bucket` (`0, 15, 30, 45`), `day_of_week` (`0=Mon .. 6=Sun`), `is_weekend` (`Sat/Sun`), `time_of_day_regime` (`morning_rush`, `midday`, `evening_rush`, `late_night`).
* **Why raw `hour` hurts linear/distance models:** In raw integers, `23:00` (`23`) and `00:00` (`0`) look 23 units apart, even though they are 1 hour apart!
* **Cyclical Encoding Fix:** Map periodic time onto a unit circle so `23:45` and `00:00` sit right next to each other:
  $$\text{hour\_sin} = \sin\left(\frac{2\pi \cdot \text{hour\_float}}{24}\right), \quad \text{hour\_cos} = \cos\left(\frac{2\pi \cdot \text{hour\_float}}{24}\right)$$
  *(Note: Keep BOTH `sin` and `cos`—one alone is ambiguous because $\sin(2\text{ AM}) = \sin(10\text{ AM})$! For tree models, keeping raw `hour` alongside cyclical features helps axis-aligned splits.)*

#### 2. Spatial & Route Interaction Features
* **Same-Area Flag:** `is_intra_area = (pickup_community_area == dropoff_community_area)` (distinguishes local neighborhood hops from cross-city trips).
* **Origin-Destination (O-D) Route Key:** Combine pickup and dropoff into an explicit pair: `route_id = str(pickup_community_area) + "_to_" + str(dropoff_community_area)`.
  * Also try a finer route key using the anonymized bin pairs: `(pickup_lat_bin, pickup_lon_bin) -> (dropoff_lat_bin, dropoff_lon_bin)`.
* **Airport / Hub Flags:** In EDA, you will quickly discover which two Community Area IDs correspond to O'Hare Airport (`76`) and Midway Airport (`56`), and Downtown Loop (`32` / `8`). Creating `is_airport_pickup` or `is_airport_dropoff` flags captures massive regime shifts in distance, highway speed, tolls, and surcharges!

#### 3. Historical Prior / Lookup Features (Strict Past-Only / Train-Only!)
Suppose you are predicting pre-trip `fare` or `trip_seconds` at pickup ($t_0$), where actual `trip_miles` isn't known yet. How does Uber/Google Maps estimate it? From **historical trips on the same route!**
* Using **strictly the Training Set** (or strictly completed past trips with `trip_end_timestamp < t_0`):
  * Compute historical median `trip_miles`, median `trip_seconds`, and trip count for each `route_id` (and `(route_id, is_rush_hour)`).
  * **Fallback hierarchy (Smoothing / Backoff):** What if a rare pair `(Area 54 -> Area 12)` only appeared once or zero times in `Train`? Back off gracefully:
    `Route + Hour Median` $\rightarrow$ `Route Overall Median` $\rightarrow$ `Pickup Area Overall Median` $\rightarrow$ `Global Train Median`.

#### 4. Live System Congestion / Supply-Demand Context Features
* Count how many total taxi trips *started* in the **previous** 15-minute window (`t_0 - 15 min`) citywide and in the same `pickup_community_area`. High recent volume tells the model whether the city is currently buzzing (concert let-out, rainstorm, rush hour)!
* Compute rolling median realized speed (`miles / hour`) of trips that **ended** in the window `[t_0 - 45 min, t_0 - 15 min]`—this acts as a **live traffic congestion sensor** built purely from your own CSV without any external weather/traffic API!

### 7.3 Categorical Encoding Deep Dive

| Cardinality Tier | Columns in Your CSV | Best Encoding for Linear / Neural Models | Best Encoding for GBDTs (LightGBM / CatBoost / XGBoost) |
| :--- | :--- | :--- | :--- |
| **Low (`2–10`)** | `payment_type`, `day_of_week`, `time_regime` | **One-Hot Encoding** (`drop='first'` only if using unregularized OLS) | One-Hot OR Native Categorical dtype |
| **Medium (`11–100`)** | `company` (51), `pickup_community_area` (77), `dropoff_community_area` (77) | One-Hot (manageable ~200 cols) OR **Smoothed OOF Target Encoding** | **Native Categorical Support** + Frequency Encoding |
| **High (`100–10,000+`)** | `taxi_id` (5,971), `route_id` (~4,000+), `dropoff_census_tract`, lat/lon bin pairs | **Never One-Hot!** Use **Smoothed OOF Target Encoding** + **Frequency Encoding** (or Learned Embeddings in Neural Nets) | **Smoothed OOF Target Encoding** + **Frequency Encoding** (or CatBoost ordered target stats) |

#### How Smoothed Out-of-Fold (OOF) Target Encoding Works (Crucial Interview Concept!)
To encode a high-cardinality category $c$ (like `route_id` or `company`) using target $y$:
1. **Smoothing Formula (Empirical Bayes Shrinkage):**
   $$\text{Encoded}(c) = \frac{n_c \cdot \bar{y}_c + m \cdot \bar{y}_{\text{global}}}{n_c + m}$$
   where $n_c$ is the count of category $c$, $\bar{y}_c$ is category $c$'s mean target, $\bar{y}_{\text{global}}$ is the overall training mean target, and $m$ (e.g., `20` or `50`) is the smoothing weight.
   * *Intuition:* If `route_id` has $n_c = 5,000$ trips, we trust $\bar{y}_c$. If `route_id` has $n_c = 2$ trips, the formula pulls it safely toward $\bar{y}_{\text{global}}$ so we don't overfit to 2 noisy rides!
2. **Out-of-Fold Execution on `Train`:**
   * Split `Train` into 5 folds (respecting time or groups). For Fold $k$, compute $\bar{y}_c$ using the *other* 4 folds (or strictly earlier windows in time-series).
   * For `Validation` and `Test`, map categories using statistics computed on the entire `Train` set, and map unseen categories to $\bar{y}_{\text{global}}$.

### 7.4 Feature Transformations & Scaling

#### Skewness & Target Transformation
* Heavy right-skewed positive targets like `fare` or `trip_seconds` often violate homoscedasticity (errors on a `\$100` ride are much larger than errors on a `\$6` ride).
* Training on $z = \ln(1 + y)$ compresses the tail, stabilizes variance, and guarantees predictions $\hat{y} = \exp(\hat{z}) - 1$ are never negative!
* *Subtle Mathematical Caveat (Jensen's Inequality):* $\exp(\mathbb{E}[\ln(1+y)]) - 1$ estimates the **geometric mean / median**, which slightly underpredicts the **arithmetic mean** when variance is large. Check whether your evaluation metric rewards median accuracy (`MAE`, `RMSLE`) or mean accuracy (`RMSE`)!

#### When Do You Need Feature Scaling?

| Scaling Method | Formula | When to Use |
| :--- | :--- | :--- |
| **`StandardScaler`** | $(x - \mu) / \sigma$ | Default for well-behaved/log-transformed continuous features in linear models, logistic regression, neural nets, PCA |
| **`RobustScaler`** | $(x - \text{median}) / \text{IQR}$ | When features still contain heavy tails / outliers so $\mu$ and $\sigma$ aren't distorted |
| **`MinMaxScaler`** | $(x - x_{\min}) / (x_{\max} - x_{\min})$ | Bounded `[0, 1]` inputs; **avoid** when extreme outliers exist (one `2427.4` mile outlier squashes 99.9% of trips into `[0, 0.005]`!) |
| **No Scaling Needed** | Raw values | **Decision Trees, Random Forests, XGBoost, LightGBM, CatBoost!** |

> **Why don't tree models need scaling?**
> Because a decision tree splits on threshold inequalities like `trip_miles <= 4.2`. Any strictly monotonic transformation (multiplying by 100, subtracting mean, dividing by std, or taking $\ln(1+x)$ on an *input feature*) preserves the exact rank order of all rows, yielding the exact same split gain! *(Transforming the **target** $y$, however, DOES change tree splits because it changes the loss gradients!)*

### 7.5 Feature Selection & Multicollinearity
Don't dump 150 redundant features into a model blindly:
1. **Multicollinearity Check (VIF / Correlation Matrix):** If two features have `|r| > 0.95`, linear regression weights become wildly unstable and flip signs (`+500 * X1 - 499 * X2`). Regularization (Ridge/Lasso) mitigates prediction instability, while dropping redundant twins keeps interpretability clean.
2. **Why Default Tree Feature Importance (`gain` / `split count`) Can Lie:**
   * High-cardinality noisy features like `taxi_id` offer thousands of possible cut points, so trees split on them frequently on `Train` even if they hurt `Validation`!
3. **Use Permutation Importance on the Validation Set:**
   * Randomly shuffle **one** column in `Validation` and measure how much validation error *worsens*. If shuffling a feature improves or barely changes validation error, drop it!

---

## 8. Phase 6: Model Selection — From Dumb Baseline to Production Candidate

Never jump straight to XGBoost or a Neural Network. Progress through **four disciplined tiers** and keep a clean experiment log table.

### Tier 0: Zero-ML Baselines (Mandatory Benchmark!)
1. **Naive Global Baseline:** Predict the training set's global `mean` (if evaluated on `RMSE`) or global `median` (if evaluated on `MAE`) for every validation row.
2. **Smart Heuristic / Lookup Baseline:** Predict the training set's median target grouped by `(pickup_community_area, dropoff_community_area)`.
   * *Why this matters:* In spatial taxi datasets, a simple 3-line Origin-Destination lookup table often explains 65%–75% of variance in ` milliseconds`! Any ML model you build **must significantly beat this heuristic** to justify its complexity.

### Tier 1: Simple, Fast, Interpretable Linear Models
* **Regression:** `Ridge` (L2-regularized linear regression), `Lasso` (L1, drives weak feature weights to exact `0`), `HuberRegressor` (robust to outliers).
* **Classification:** `LogisticRegression` (with `L2` regularization and calibrated probabilities).
* *Why build Tier 1?* Runs in seconds on 1.9M rows (`SGDRegressor` / `Ridge`), immediately catches data leakage or broken encodings, and gives an interpretable directional check on feature coefficients.

### Tier 2: Bagging Ensembles (`RandomForest`)
* Builds many **deep, independent** trees in parallel on bootstrap samples + random feature subsets, averaging them to **reduce variance**.
* *Practical note on 1.9M rows:* Deep unconstrained Random Forests on ~2 million rows consume huge RAM and train much slower than histogram-based GBDTs. Cap `max_depth` / `min_samples_leaf` or prototype on a 200k subset first.

### Tier 3: Gradient Boosted Decision Trees (`LightGBM`, `CatBoost`, `XGBoost`) — The Tabular Gold Standard
* Builds **shallow** trees **sequentially**, where each new tree fits the negative gradients (pseudo-residuals) of the previous ensemble's errors, primarily **reducing bias** while controlling variance via learning rate shrinkage and regularization.
* **Why GBDTs dominate datasets like `chicago_taxi_trips_2016_06.csv`:**
  1. Histogram binning (`LightGBM`, `XGBoost tree_method='hist'`) trains on `1.9M` rows in seconds!
  2. Automatically captures non-linearities and complex interactions (`airport_pickup × friday × 17:00`).
  3. Native handling of missing values (learns optimal default split direction for `NaN`s) and categorical variables.
  4. Supports custom objective losses directly (`L2/MSE`, `L1/MAE`, `Huber`, `Poisson`/`Tweedie` for zero-inflated or count targets like demand forecasting, and `Quantile` loss for prediction intervals!).

### Models to Avoid (and Know *Why* for Interviews!)
* **`KNN` and Non-Linear Kernel `SVM` (`RBF`):** Computing pairwise distances across $N = 1,934,479$ rows scales as $\mathcal{O}(N^2)$ in kernel memory/compute or $\mathcal{O}(N \cdot d)$ per query at inference—completely infeasible at this scale, and distance metrics break down in mixed categorical/continuous spaces.
* **Deep Neural Networks (Plain MLPs):** Unless you are jointly learning dense entity embeddings over millions of routes/drivers alongside multimodal text/images, GBDTs consistently outperform or match MLPs on medium-to-large tabular datasets with 10× less tuning and far better interpretability.

---

## 9. Phase 7: Validation, Metrics, Tuning & Error Analysis

### 9.1 Choosing the Right Evaluation Metric (Align Math with Reality!)

#### If Solving Regression (e.g., `fare`, `trip_seconds`, `demand`):

| Metric | Formula Intuition | Behavior on Outliers | Best Business Use Case |
| :--- | :--- | :--- | :--- |
| **MAE** | Mean of $|y - \hat{y}|$ | Robust; linear penalty (`\$10` error is 2× worse than `\$5` error). Optimal point forecast = **conditional median**. | Rider ETA ("off by 3.2 minutes on average") or upfront fare accuracy. |
| **RMSE** | $\sqrt{\text{Mean of }(y - \hat{y})^2}$ | Harshly punishes large errors (`\$10` error is 4× worse than `\$5` error). Optimal point forecast = **conditional mean**. | Financial exposure where catastrophic misses hurt disproportionately (sensitive to corrupt outliers!). |
| **RMSLE** | RMSE on $\ln(1+y)$ vs $\ln(1+\hat{y})$ | Cares about **relative ratio** (being off by `\$5` on a `\$10` trip is much worse than off by `\$5` on an `\$80` airport trip); penalizes under-prediction slightly more than over-prediction. | Skewed positive targets spanning orders of magnitude (`fare`, `trip_seconds`, `ride_count`). |
| **MAPE** | Mean of $\frac{|y - \hat{y}|}{|y|}$ | **Explodes to $\infty$ when $y \to 0$!** | Avoid whenever $y$ can be zero or near zero (Use **WAPE** = $\frac{\sum |y-\hat{y}|}{\sum |y|}$ instead!). |
| **$R^2$** | $1 - \frac{\text{SS}_{\text{res}}}{\text{SS}_{\text{tot}}}$ | Scale-free variance explained vs constant mean baseline. | Good secondary diagnostic, **bad standalone metric** (doesn't tell stakeholders error in dollars or minutes!). |

> **Pro Tip:** Always align your **training loss function** with your **evaluation metric**! If your primary business metric is `MAE`, train LightGBM with `objective='mae'` (L1 loss) or `objective='huber'`, not default `objective='regression'` (L2/MSE loss)!

#### If Solving Classification (e.g., `generous_tipper` or `will_tip`):
* **Never rely on Accuracy alone** (if 90% of card riders tip, a dummy model predicting *"Always Tips"* gets 90% accuracy with zero intelligence).
* **`ROC-AUC`:** Measures ranking quality across all probability thresholds; threshold-independent.
* **`PR-AUC` (Precision-Recall AUC):** Superior to `ROC-AUC` whenever the positive class is **rare** (e.g., fraud/dispute `< 1%`), because `ROC-AUC` gets flattered by huge numbers of easy True Negatives.
* **`Log-Loss` & Calibration:** If downstream decisions multiply predicted probability $\hat{p} \times \text{expected\_dollar\_tip}$, you need **calibrated probabilities** (when the model predicts `0.70`, 70% of those rides actually tip)—verify with a calibration reliability curve!
* **Decision Threshold Tuning:** `0.50` is almost never the optimal probability cutoff. Pick the threshold on the Validation set that maximizes your business utility (or F1 score).

### 9.2 Diagnosing Bias vs. Variance Before Tuning
Compare your **Training Metric** vs **Validation Metric**:
* **High Train Error & High Validation Error (`Train MAE = 6.1, Val MAE = 6.2`):** **High Bias (Underfitting).** Your features lack signal, or your model is too simple/over-regularized. *Fix:* Engineer better domain features (route priors, traffic congestion, cyclical time), increase model capacity (`num_leaves` / `max_depth`), or reduce regularization.
* **Very Low Train Error & High Validation Error (`Train MAE = 1.2, Val MAE = 5.8`):** **High Variance (Overfitting).** Your model memorized noise or high-cardinality IDs (`taxi_id`). *Fix:* Use stronger regularization (`min_child_samples` / `min_data_in_leaf`, `colsample_bytree`, `subsample`, L1/L2 penalties), smooth OOF target encodings harder, drop noisy IDs, or use early stopping.

### 9.3 Hyperparameter Tuning Discipline (Coarse-to-Fine, Not Blind Grid Search)
For GBDTs (`LightGBM` / `XGBoost`), tune in logical stages using your Validation split (or TimeSeries CV) + **Early Stopping**:
1. Fix a moderate `learning_rate` (e.g., `0.05` or `0.1`) and let `early_stopping` pick the optimal number of trees (`n_estimators`).
2. Tune **Tree Complexity & Leaf Regularization**:
   * `num_leaves` (LightGBM) / `max_depth` (XGBoost)
   * `min_child_samples` (crucial on 1.9M rows—setting this to `100–500` stops trees from creating tiny 3-row leaves around meter glitches!)
3. Tune **Stochastic Sampling** (variance reduction):
   * `subsample` (`bagging_fraction`, e.g., `0.7–0.9`) and `colsample_bytree` (`feature_fraction`, e.g., `0.7–0.9`).
4. Tune **L1/L2 Regularization** (`reg_alpha`, `reg_lambda`).
5. Finally, lower `learning_rate` (e.g., `0.02–0.03`) with proportionally more trees + early stopping for your final candidate.
*(Prefer **Random Search** or **Bayesian Optimization (`Optuna`)** over exhaustive Grid Search—Grid Search wastes 80% of compute re-testing unimportant parameter combinations.)*

### 9.4 Error Analysis (Where Real Breakthroughs Happen!)
Once your best validation model runs, **do not stop at one summary number**. Inspect its failures:
1. **Top 50 Worst Validation Residuals:** Print the 50 validation rows where $|y - \hat{y}|$ is largest. Look at every column of those 50 rows. You will almost always spot a pattern (e.g., *"38 of our 50 worst misses are suburban flat-rate trips where dropoff_community_area is NULL!"* or *"Cubs baseball game nights around Wrigleyville Community Area 6!"*). That immediately inspires your next feature!
2. **Residual Diagnostics:**
   * Plot $(y - \hat{y})$ vs $\hat{y}$: Is there systematic underprediction on long trips?
   * **Sliced Evaluation (Cohort Fairness & Reliability):** Compute MAE separately across slices:
     * Rush hour vs Midday vs Late night
     * Airport trips vs Downtown trips vs Neighborhood trips
     * Missing location rows vs Complete location rows
     * Each day in the validation window (does error degrade further into the future?)

---

## 10. Phase 8: Final Testing, Interpretability & Real-World Production

### 10.1 Unlocking the Holdout Test Set
* Run your frozen pipeline (fitted on `Train`, or refitted on `Train + Val` using the previously chosen iteration count and preprocessing steps) **exactly once** on the Holdout `Test` set (`June 26 – June 30`).
* If `Test MAE` closely matches `Validation MAE` (e.g., `Val = $1.85`, `Test = $1.91`), your validation strategy was trustworthy and leak-free!
* **Never go back and tweak features to improve the Holdout Test score.** Once you tune against `Test`, you no longer have a test set.

### 10.2 Model Interpretability & Sanity Checks
Stakeholders rarely deploy a black box they cannot explain.
* **SHAP (SHapley Additive exPlanations):**
  * **Global Summary Plot:** Shows not just *which* features matter most, but the *direction* of impact (e.g., high historical route distance pushes predicted fare up; `3:00 AM` pushes predicted travel duration down relative to `5:15 PM`).
  * **Local Waterfall Plot:** Explains a single prediction (`Base value $13.40 + $21.50 [O'Hare Pickup] + $4.20 [Friday 5:15 PM Rush Hour] = $39.10`).
* **Domain Monotonicity Sanity Check:** Does increasing historical route distance ever anomalously *decrease* predicted fare? (In GBDTs, you can even enforce `monotone_constraints` when physical laws demand monotonicity!)

### 10.3 Real-World Production Considerations (What Interviewers Love Asking!)
Your CSV only covers **June 2016** (`chicago_taxi_trips_2016_06.csv`). Think like a Staff Engineer deploying this model into Chicago's live dispatch system:

1. **Seasonality & Covariate/Concept Drift:**
   * What happens in **January** when a Chicago blizzard hits `-15°C`? Travel times double and short-walk demand spikes—your June-trained model has *never seen snow or winter school schedules*! (**Concept Drift**: the mapping $P(y \mid X)$ changes.)
   * What happens as rideshare apps (Uber/Lyft) take market share or city council raises base taxi meter tariffs by 15%? (**Label / Regime Shift**.)
   * *Mitigation:* Monitor input feature distributions (PSI — Population Stability Index) and live residual drift daily once trips complete; retrain on a sliding seasonal window + year-over-year historical data.
2. **Cold-Start Handling at Inference:**
   * What if tomorrow a brand-new `taxi_id = 99999`, a new `company = 205`, or an unseen `(pickup_area -> dropoff_area)` pair hits your API?
   * Your preprocessing pipeline **must never crash** with a `KeyError`—it must deterministically fall back to smoothed backoff priors (`handle_unknown='ignore'` or global/area prior).
3. **Training-Serving Skew:**
   * Wrap all feature transformations, encodings, and model inference inside a single reproducible, versioned pipeline object so the exact logic used offline matches live serving bit-for-bit.
4. **Latency vs. Complexity Budget:**
   * A live rider app needs an upfront fare/ETA quote in `< 50 ms`. A single well-regularized LightGBM model scores in `< 2 ms` and easily fits in memory, whereas a 15-model stacked ensemble might fail latency SLAs for a negligible `0.1%` metric gain.

---

## 11. Phase 9: Your Self-Coding Project Checklist

Use this checklist as your personal roadmap as you code the project from scratch in your own notebooks/scripts:

- [ ] **Milestone 1 — Triage & Data Dictionary**
  - [ ] Load a tiny preview and check total row count, disk size, and RAM usage with optimized `dtypes`.
  - [ ] Write down your 20-column Data Dictionary distinguishing true continuous quantities from disguised integer IDs (`company`, `taxi_id`, anonymized lat/lon bins).
  - [ ] Generate a complete missingness & cardinality audit table.
- [ ] **Milestone 2 — Problem Charter & Leakage Contract**
  - [ ] Write your 5-line Project Charter: Task, Target $y$, Unit of Analysis, Prediction Moment $t_0$, and Primary Metric.
  - [ ] Explicitly classify every one of the 20 columns into: `Target`, `Valid at t₀`, `Historical-Aggregation-Only`, or `Forbidden / Leaky (Drop)`.
- [ ] **Milestone 3 — Hypothesis-Driven EDA**
  - [ ] Inspect distributions (raw clipped + log-scale) and exact zero percentages (`trip_miles == 0`, `trip_seconds == 0`, `tips == 0`).
  - [ ] Run the 3 Domain Sanity Equations (Accounting sum check, Implied Speed physics check, Timestamp rounding vs `trip_seconds` check).
  - [ ] Test Missingness Mechanisms (prove whether missing `dropoff_community_area` / `company` is MCAR, MAR, or MNAR!).
  - [ ] Visualize temporal (`7 × 24` day-hour heatmap) and spatial (top O-D pairs, airport effects) patterns.
  - [ ] End every EDA section with concrete `-> Modeling Action` bullets.
- [ ] **Milestone 4 — Clean & Chronologically Split**
  - [ ] Drop `pickup_census_tract` (100% null) and forbidden leaky columns.
  - [ ] Apply transparent, documented physical cleaning rules (logging exact rows removed per rule).
  - [ ] Create chronological `Train`, `Validation`, and `Holdout Test` splits across June 2016 (verifying zero timestamp overlap).
- [ ] **Milestone 5 — Leak-Free Feature Pipeline**
  - [ ] Handle missing categoricals (`"MISSING"` / `-1` + indicator flags) fitted strictly on `Train`.
  - [ ] Engineer calendar + cyclical (`sin`/`cos`) time features, spatial hub/intra-area flags, O-D route interactions, smoothed OOF route priors, and past-window congestion features.
  - [ ] Prepare two feature pipelines if comparing model families: scaled/encoded for Linear models vs native/OOF-encoded for GBDTs.
- [ ] **Milestone 6 — Progressive Modeling Ladder**
  - [ ] Log **Tier 0**: Global median/mean baseline + O-D lookup table baseline.
  - [ ] Log **Tier 1**: Regularized Linear/Logistic model (`Ridge` / `Huber` / `LogisticRegression`).
  - [ ] Log **Tier 2/3**: `RandomForest` and `LightGBM` / `XGBoost` / `CatBoost` trained with metric-aligned objective loss.
- [ ] **Milestone 7 — Tuning & Deep Error Analysis**
  - [ ] Diagnose bias vs variance from Train vs Validation metrics.
  - [ ] Tune key hyperparameters systematically with early stopping.
  - [ ] Inspect the 50 worst validation errors and compute sliced metrics across time-of-day, airport vs local, and missing-location cohorts.
- [ ] **Milestone 8 — Final Test, SHAP & Engineering Writeup**
  - [ ] Evaluate **once** on the locked Holdout `Test` set.
  - [ ] Plot SHAP global & local explanations and verify physical intuition.
  - [ ] Write a short summary of findings, trade-offs, cold-start handling, and production drift monitoring.

---

## 12. Phase 10: 25 High-Signal Interview Questions Grounded in This Project

Test yourself out loud on these questions as you finish each phase—if you can answer all 25 clearly using examples from `chicago_taxi_trips_2016_06.csv`, you are ready for tough data science and ML engineering interviews:

1. **Schema Trap:** Why would computing Euclidean or Haversine distance on `pickup_latitude` and `pickup_longitude` in this CSV silently ruin your features, and how did you catch it?
2. **Censored Labels:** If you build a tip prediction model on all `1.93M` rows, why are your ground-truth labels fundamentally corrupted, and how do you fix the problem formulation?
3. **Missingness Forensics:** Explain MCAR, MAR, and MNAR using actual columns from this dataset (`pickup_census_tract`, `company`, `dropoff_community_area`). Why is mode-imputing `dropoff_community_area` harmful?
4. **Zero-Inflation:** Over 486,000 rows have `trip_miles == 0`. How do you distinguish broken odometer logs from cancelled trips or flat-rate rides before deciding whether to drop or keep them?
5. **Prediction Moment ($t_0$):** Suppose the product team wants an *upfront* fare estimator shown before dispatch. Which columns in this CSV become illegal data leakage, and how can you still leverage `trip_miles` / `trip_seconds` indirectly without leaking?
6. **Splitting Strategy:** Why does a standard `80/20` random `train_test_split` produce overly optimistic test metrics on June 2016 taxi trips? When would you use `TimeSeriesSplit` vs `GroupKFold(taxi_id)`?
7. **Outlier Asymmetry:** Should you remove extreme outlier trips from your **Holdout Test Set** using the same filter you used on your **Training Set**? Why or why not?
8. **Preprocessing Leakage:** Exactly what goes wrong mathematically if you run `StandardScaler` or `SimpleImputer(strategy='median')` on the full DataFrame before splitting?
9. **Cyclical Features:** Why do you need *both* `sin` and `cos` when encoding `hour_of_day`? What happens if you only include `sin(2π * hour / 24)`?
10. **High-Cardinality Encoding:** `taxi_id` has 5,971 unique values and `route_id` has thousands. Compare One-Hot Encoding, arbitrary Label Encoding, Frequency Encoding, and Smoothed Out-of-Fold Target Encoding for (a) Ridge Regression and (b) LightGBM.
11. **Target Encoding Math:** Write and explain the empirical Bayes smoothing formula for Target Encoding. Why is Out-of-Fold computation still required on the training set even with smoothing?
12. **Scaling Invariance:** Prove intuitively why multiplying a feature by `1,000` changes `Ridge` regression weights and `KNN` predictions, yet produces the exact same tree structure in `XGBoost` / `RandomForest`.
13. **Target Log-Transform:** If you train a model to predict $z = \ln(1 + y)$ using MSE loss and invert predictions via $\hat{y} = \exp(\hat{z}) - 1$, why do your predictions systematically slightly underestimate the arithmetic mean of $y$?
14. **Loss vs. Metric:** What is the mathematical difference between training a model with `L2 (MSE)` loss versus `L1 (MAE)` loss in terms of what summary statistic of $P(y \mid X)$ the model converges to?
15. **Metric Traps:** Why does `MAPE` fail catastrophically on trip tips or 15-minute area demand counts, and what metric (`WAPE`, `MAE`, `RMSLE`, `Poisson deviance`) should replace it?
16. **Baseline Discipline:** Why must you build an Origin-Destination `(pickup_area, dropoff_area)` median lookup table *before* training LightGBM?
17. **Bagging vs. Boosting:** Contrast `RandomForest` and `LightGBM` through the lens of the **Bias-Variance Tradeoff**, tree depth, parallelization, and training speed on `1.93M` rows.
18. **L1 vs. L2 Geometry:** Why does L1 (`Lasso`) regularization produce exact zero weights (feature selection) while L2 (`Ridge`) shrinks correlated feature weights together without zeroing them out?
19. **Multicollinearity:** Suppose you include both `historical_route_miles` and `historical_route_seconds` (correlation `0.94`). How does that affect (a) Linear Regression coefficient interpretability, (b) Linear Regression test predictions, and (c) GBDT SHAP/feature importances?
20. **Feature Importance Bias:** Why does standard impurity/gain-based tree feature importance often rank `taxi_id` very high even when `taxi_id` adds zero generalization power, and how does validation Permutation Importance expose this?
21. **Window Leakage:** If you engineer a live traffic feature *"average speed of trips in the past 30 minutes"*, why is filtering by `trip_start_timestamp in [t₀ - 30m, t₀)` **still leaky**, and how do you fix the filter condition?
22. **Class Imbalance (if doing Classification):** Why can a model achieve `0.96 ROC-AUC` on rare dispute/fraud detection while still having terrible `Precision` (`0.08`) in production, and why is `PR-AUC` more informative?
23. **Cold Start:** On July 1, 200 brand-new taxis join Chicago's fleet and a new suburban route appears. Walk through step-by-step what happens to that request inside your preprocessing + model pipeline.
24. **Production Drift:** Your model trained on `chicago_taxi_trips_2016_06.csv` goes live in July and works great, then degrades badly in December. Distinguish **Covariate Shift** vs **Concept Drift** in this scenario and describe how you would monitor and retrain for it.
25. **Business Trade-off:** Your tuned 10-model ensemble beats a single LightGBM model by `\$0.03 MAE` (`1.6%` relative gain) on `fare`, at `18×` higher inference latency and maintenance complexity. Do you ship the ensemble or the single LightGBM, and how do you defend your decision?
