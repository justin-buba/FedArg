# FedArg: Federated Learning and Privacy-Preserving Healthcare System

**Comprehensive project, system, and research report**

**Repository:** `justin-buba/FedArg`

**Document status:** Research prototype and technical documentation

**Document date:** 1 December 2026
**Version:** 2.0

> **Important limitation:** This document describes the current repository implementation. It does not claim clinical approval, regulatory compliance, formal patentability, or production security. Cryptographic secure aggregation is not enabled in the active server.

---

## Document map

1. Executive Summary
2. Project Background and Problem Statement
3. Scope, Stakeholders, and Objectives
4. System Architecture
5. Repository Structure and Technology Stack
6. End-to-End Execution Flow
7. Data Sources and Dataset Characteristics
8. Data Preprocessing and Harmonisation
9. Feature Engineering and Local Data Preparation
10. Local Neural Network
11. Federated Learning and FedAvg
12. Differential Privacy
13. Secure Aggregation and Security Limitations
14. Evaluation and Fairness
15. Available Results and Figures
16. Reproducibility and Testing
17. Deployment and Operations
18. Risks and Limitations
19. Future Work
20. Conclusion

---

# 1. Executive Summary

FedArg is a prototype multi-hospital machine-learning system that trains a shared predictive model without routinely centralising patient-level CSV records. Each hospital performs local preprocessing, feature encoding, class balancing, and neural-network training. A Flower coordinator distributes the current global model, collects local parameters and sample counts, and produces a new model using weighted Federated Averaging.

The project is built around four connected ideas:

1. **Data locality:** the hospital retains control of raw records.
2. **Schema harmonisation:** non-uniform hospital exports are converted into a common representation.
3. **Federated optimisation:** local models learn from hospital data and send parameters instead of patient rows.
4. **Privacy-oriented controls:** the repository includes hashing, generalisation, DP-SGD, and prototype masking functions.

The main currently implemented data flow is:

```mermaid
flowchart LR
    A[Hospital A raw CSV] --> A1[Local preprocessing]
    B[Hospital B raw CSV] --> B1[Local preprocessing]
    C[Hospital C raw CSV] --> C1[Local preprocessing]

    A1 --> AT[Encode, scale, split, balance, train]
    B1 --> BT[Encode, scale, split, balance, train]
    C1 --> CT[Encode, scale, split, balance, train]

    AT -->|Parameters + nA| S[Flower coordinator]
    BT -->|Parameters + nB| S
    CT -->|Parameters + nC| S

    S -->|Weighted FedAvg| G[New global model]
    G --> AT
    G --> BT
    G --> CT
```

## 1.1 Technical overview

| Component | Implementation |
|---|---|
| Federated framework | Flower 1.25.0 |
| Local machine-learning framework | PyTorch |
| Aggregation | Sample-count-weighted FedAvg |
| Server rounds | 10 |
| Experiment runs | 10 by default |
| Participants | Hospital A, Hospital B, and Hospital C |
| Local balancing | SMOTE on training data only |
| Privacy accounting | Optional Opacus DP-SGD |
| Secure aggregation | Not enabled in active server |

## 1.2 Main implemented strengths

- Raw records remain within local preprocessing and training code.
- The system performs a single, harmonised outcome mapping.
- SMOTE is applied after the train/test split and never synthesises test rows.
- FedAvg uses the number of local training examples as the client weight.
- Per-hospital accuracy, precision, recall, specificity, F1, and false-positive/false-negative measures are calculated.
- Opacus can calculate and export epsilon values under a configured RDP accountant.

## 1.3 Principal limitations

- Running server and clients on the same development host does not prove physical institutional isolation.
- Model parameters can still leak information.
- The active server does not implement cryptographic secure aggregation.
- The source outcome and feature distributions are extremely imbalanced.
- Existing loss and accuracy output directories are absent or incomplete in the current snapshot.
- No external hospital validation or prospective clinical study has been documented.

---

# 2. Project Background and Problem Statement

Hospitals maintain different electronic data systems. Names, units, missing-value conventions, field availability, and outcome definitions may differ significantly. A model trained on one hospital may therefore not generalise to another. Pooling patient records centrally can enable better statistical learning, but it also increases privacy, governance, and breach risks.

FedArg addresses a narrower problem:

> How can multiple healthcare institutions cooperate in fitting one predictive model while keeping the underlying patient records in their local data environments?

The current answer is a central-coordinator federated-learning system:

- The hospital performs data engineering locally.
- The local client receives the current global model.
- The client optimises with local data.
- The client sends parameter tensors and an example count.
- The coordinator combines the client models.
- The process repeats for a fixed number of rounds.

Federated learning does not make a model anonymous or mathematically secure by itself. Individual updates can expose information through membership inference, gradient analysis, or model inversion.

---

# 3. Scope, Stakeholders, and Objectives

## 3.1 Project scope

The repository scope includes:

- Hospital CSV preprocessing.
- Identifier pseudonymisation and data generalisation.
- Missing-value and invalid-value handling.
- Outcome harmonisation.
- Categorical encoding and numeric scaling.
- Local class balancing.
- Local PyTorch training.
- Weighted FedAvg.
- DP-SGD configuration.
- Per-hospital evaluation.
- Experiment plots and summary exports.

## 3.2 Primary stakeholders

| Stakeholder | Concern | Relevant FedArg feature |
|---|---|---|
| Hospital data owner | Patient records remain local | Local preprocessing and local training |
| Clinical reviewer | Minority outcomes are not ignored | Per-class recall, F1, and confusion matrices |
| Researcher | The experiment can be repeated | Fixed seeds, configuration variables, and summary exports |
| Privacy reviewer | Updates can leak information | Optional DP-SGD and explicit residual-risk documentation |
| System administrator | Operational security | Future TLS, authentication, secure aggregation, and audit controls |
| Patient | No avoidable disclosure or harm | Data minimisation, local data, and clinical-governance requirements |

## 3.3 Primary objectives

1. Enable cooperative training across Hospital A, Hospital B, and Hospital C.
2. Avoid routing raw patient rows to the coordinator.
3. Map heterogeneous source columns into a common logical schema.
4. Correct or explain class imbalance.
5. Produce a comparable model across hospitals.
6. Record local and aggregate evaluation metrics.
7. Experiment with DP-SGD and publish the resulting epsilon/delta values.

## 3.4 Explicit exclusions

FedArg does **not** yet establish:

- Clinical diagnosis or treatment safety.
- HIPAA, GDPR, PDPA, or other regulatory compliance.
- Cryptographic secure aggregation.
- External hospital generalisation.
- Prospective clinical efficacy.
- Patentability or patent grant.

---

# 4. System Architecture

## 4.1 Architectural pattern

The system follows a central-coordinator federated-learning pattern with hospital-controlled local data:

```mermaid
sequenceDiagram
    participant S as Flower server
    participant A as Hospital A
    participant B as Hospital B
    participant C as Hospital C

    S->>A: Send global parameters
    S->>B: Send global parameters
    S->>C: Send global parameters
    A->>A: Load local CSV and train
    B->>B: Load local CSV and train
    C->>C: Load local CSV and train
    A->>S: Parameters + nA
    B->>S: Parameters + nB
    C->>S: Parameters + nC
    S->>S: Weighted FedAvg
    S-->>A: Updated global parameters
    S-->>B: Updated global parameters
    S-->>C: Updated global parameters
```

## 4.2 Data pipeline

```mermaid
flowchart TD
    R[Raw hospital CSV] --> D[Detect source columns]
    D --> N[Normalize field names]
    N --> P[Parse age and categorise sponsor]
    P --> I[Pseudonymise identifiers]
    I --> Q[Remove duplicates]
    Q --> C[Clean vital signs and outcomes]
    C --> E[Encode categoricals]
    E --> X[Standardise feature matrix]
    X --> T[80/20 train-test split]
    T --> M[SMOTE training partition]
    M --> L[Local PyTorch training]
```

## 4.3 Trust boundaries

There are four important trust boundaries:

1. **Hospital boundary:** source records remain within the hospital-side process.
2. **Client boundary:** intermediate tensors and gradients remain in local training.
3. **Communication boundary:** parameter arrays, sample counts, and metrics leave the client.
4. **Coordinator boundary:** the server aggregates and retains no raw patient rows in the documented workflow.

The current experiment starts the server and client threads on the same host. That arrangement is appropriate for development but should not be described as a deployed, network-isolated hospital environment.

---

# 5. Repository Structure and Technology Stack

## 5.1 Repository areas

| Path | Responsibility |
|---|---|
| `main.py` | Preprocessing, server process, client threads, and run repetition |
| `client/data_utils.py` | Schema detection, hashing, generalisation, and deduplication |
| `client/clean_app.py` | Vital ranges, imputation, age bins, and outcome labels |
| `client/client_app.py` | Main model, encoding, splitting, SMOTE, DP-SGD, and evaluation |
| `client/fairness_utils.py` | Sponsor-level distribution and SMOTE utilities |
| `client/model_utils.py` | Standalone or older model/data-loading utilities |
| `server/server_app.py` | Active Flower server |
| `server/strategy.py` | Additional strategy module, not active in `server_app.py` |
| `evaluation/` | Preprocessing comparison protocol and report data |
| `patent/` | Patent-review and implementation-evidence documents |
| `tools/` | Report and table-generation utilities |
| `results/` | Generated aggregate figures and summaries |

## 5.2 Technology stack

| Technology | Purpose |
|---|---|
| Python | Primary implementation language |
| PyTorch | Neural-network model and optimisation |
| Flower | Federated process coordination |
| Opacus | DP-SGD and privacy accounting |
| pandas | Tabular processing |
| NumPy | Arrays and numerical transformations |
| scikit-learn | Encoding, scaling, splitting, and metrics |
| imbalanced-learn | SMOTE |
| Matplotlib/Seaborn | Figures |

---

# 6. End-to-End Execution Flow

## 6.1 Orchestration

The entry point is `main.py`. Its sequence is:

1. Disable CUDA and force CPU execution.
2. Preprocess all raw hospital files.
3. Clean and harmonise the processed files.
4. Discover the shared outcome class mapping.
5. Repeat the configured experiment run count.
6. Start one Flower server subprocess for each run.
7. Start one client thread for every cleaned CSV.
8. Wait for all client threads.
9. Finalise plots and run metrics.
10. Stop the server.
11. Export the experiment summary.

## 6.2 Orchestration code

```python
import os
import sys
import time
import threading
import subprocess
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

preprocess_all_data()
clean_all_data()

cleaned_dir = Path("data/cleaned")
class_to_index = get_global_outcome_classes(cleaned_dir)

cleaned_csvs = sorted(
    path
    for path in cleaned_dir.glob("*.csv")
    if not path.name.endswith("_mapped.csv")
)

for run in range(1, NUM_RUNS + 1):
    set_current_run(run)
    reset_experiment()

    server = subprocess.Popen(
        [sys.executable, "server/server_app.py"]
    )
    time.sleep(5)

    threads = []
    for csv_path in cleaned_csvs:
        thread = threading.Thread(
            target=start_flower_client,
            args=(csv_path.as_posix(), class_to_index),
            daemon=True,
        )
        thread.start()
        threads.append(thread)

    for thread in threads:
        thread.join()

    finalize()
    server.terminate()

save_experiment_summary("results")
```

## 6.3 Round-level sequence

At round $t$:

1. The server sends global parameters $w_t$.
2. Client $k$ receives $w_t$.
3. The client creates a local train/test split.
4. The client applies SMOTE to local training data.
5. The client performs local epochs.
6. The client returns $w_{t+1}^{(k)}$ and $n_k$.
7. The server computes the weighted aggregate.
8. The client evaluates the resulting global model locally.

---

# 7. Data Sources and Dataset Characteristics

## 7.1 Verified local snapshot

The currently verified raw and cleaned row counts are:

| Hospital | Raw rows | Duplicate identifiers removed | Cleaned rows | Share of cleaned data |
|---:|---:|---:|---:|---:|
| Hospital A | 12,000 | 1,431 | 10,569 | 79.29% |
| Hospital B | 1,379 | 389 | 990 | 7.43% |
| Hospital C | 1,829 | 59 | 1,770 | 13.28% |
| **Total** | **15,208** | **1,879** | **13,329** | **100%** |

The repository contains a dataset-size figure:

![Dataset size by hospital](results/global/dataset_sizes_by_hospital.png)

## 7.2 Missingness

Measured raw source-cell missingness is:

| Hospital | Source columns | Missing cells |
|---|---:|---:|
| Hospital A | 17 | 5.76% |
| Hospital B | 17 | 2.59% |
| Hospital C | 12 | 7.95% |

Hospital C differs because it has no source `Pulse`, `Resp`, `Temp`, `Sys`, `Dia`, or `Medications` fields. These are structural omissions rather than ordinary blank values.

## 7.3 Outcome distribution

After the corrected outcome mapping:

| Hospital | Home | Referral | Death | Unknown |
|---|---:|---:|---:|---:|
| Hospital A | 10,553 | 8 | 8 | 0 |
| Hospital B | 978 | 1 | 3 | 8 |
| Hospital C | 1,750 | 2 | 6 | 12 |

Home dominates every hospital, which makes ordinary accuracy insufficient for evaluation. Referral and death are extremely rare.

## 7.4 Data-quality comparison

| Metric | A before | A after | B before | B after | C before | C after |
|---|---:|---:|---:|---:|---:|---:|
| Records | 12,000 | 10,569 | 1,379 | 990 | 1,829 | 1,770 |
| Duplicate identifiers | 1,431 | 0 | 389 | 0 | 59 | 0 |
| Missing values | 5.76% | 0.06% | 2.59% | 0.02% | 7.95% | 9.10% |
| Invalid vital values | 82 | 0 | 10 | 0 | 0 | 0 |

Hospital C's post-cleaning missingness increases when calculated as semantic missingness across eleven harmonised model features. It reflects the absence of source `Medications` and is not evidence that its collected numeric values became less complete.

---

# 8. Data Preprocessing and Harmonisation

## 8.1 Common source mapping

`data_utils.py` normalises column names, detecting fields by known aliases.

```python
def find_column(df, possible_names):
    cols_lower = df.columns.str.lower().str.replace(
        r"[\s_]",
        "",
        regex=True,
    )

    for name in possible_names:
        matches = cols_lower.str.contains(name, na=False)
        if matches.any():
            return df.columns[matches].tolist()[0]

    return None
```

The resulting processed schema includes:

- `Id`
- `Name`
- `Gender`
- `Date of birth`
- `Age`
- `Sponsor`
- `Region`
- `District`
- `Ward`
- `Pulse`
- `Resp`
- `Temp`
- `Sys`
- `Dia`
- `Diagnoses`
- `Procedures`
- `Medications`
- `Outcome`

## 8.2 Identifier hashing

The current hashing function uses an environment-provided salt:

```python
def safe_hash(value, salt_key="id"):
    if pd.isna(value) or str(value).strip() == "":
        return np.nan

    clean = str(value).strip()
    salt = SALTS.get(salt_key, "")

    return hashlib.sha256(
        (salt + clean).encode("utf-8")
    ).hexdigest()
```

For value $x$ and salt $s$:

$$
h = \operatorname{SHA256}(s \parallel \operatorname{normalise}(x))
$$

The same input produces the same digest and can therefore support duplicate detection. It does not provide formal anonymisation because low-entropy values may remain vulnerable to guessing.

## 8.3 Age parsing

For age inputs expressed as a date of birth, the intended formula is:

$$
\operatorname{age}
= r_{\text{year}} - b_{\text{year}}
- \mathbb{1}\left[(r_{\text{month}}, r_{\text{day}})
< (b_{\text{month}}, b_{\text{day}})\right]
$$

Values outside $0$ to $120$ are treated as missing. Missing ages are replaced with the local median.

## 8.4 Sponsor categorisation

Sponsor values are grouped into:

- `GOVERNMENT`
- `CASH`
- `PRIVATE`
- `UNKNOWN`

The purpose is to reduce inconsistent free-text categories and create a common representation.

## 8.5 Vital-sign validation

| Variable | Valid range | Default for wholly missing column |
|---|---:|---:|
| Pulse | 30-200 bpm | 70 |
| Respiratory rate | 5-50 breaths/min | 16 |
| Temperature | 33-43 °C | 37 |
| Systolic blood pressure | 50-250 mmHg | 120 |
| Diastolic blood pressure | 30-150 mmHg | 80 |

Non-numeric or out-of-range values are first converted or marked as missing. Implausible values are replaced with the hospital-local median.

For hospital $h$ and vital sign $x_i$:

$$
x_{i,h}^{*}
=
\begin{cases}
x_{i,h}, & x_{i,h}\text{ is valid} \\
\operatorname{median}(X_h), & X_h\text{ contains valid values} \\
d_h, & X_h\text{ is structurally unavailable}
\end{cases}
$$

## 8.6 Outcome mapping

| Source outcome | Numeric class | Meaning |
|---|---:|---|
| Home | 0 | Discharged home |
| Referral | 1 | Referred to another facility |
| Death | 2 | Died during stay |
| Missing/unknown | 3 | Unrecorded or unknown outcome |

The implementation is conceptually:

```python
outcome_map = {
    "Home": 0,
    "Referral": 1,
    "Death": 2,
}

df_clean["Outcome"] = (
    df_clean["Outcome"]
    .astype(str)
    .str.strip()
    .map(outcome_map)
    .fillna(UNKNOWN_OUTCOME)
    .astype(int)
)
```

This mapping is critical because every hospital must interpret output position $c$ as the same clinical category.

## 8.7 Missingness and preprocessing quality equations

For hospital $h$ with $N_h$ records and $F_h$ source columns, raw source-cell missingness is:

$$
M_h^{raw}
=
\frac{100}{N_hF_h}
\sum_{i=1}^{N_h}\sum_{j=1}^{F_h}
\mathbb{1}(x_{ij,h}\text{ is missing})
$$

The identifier-deduplication ratio is:

$$
R_h^{dedup}
=
\frac{N_h-\lvert D_h'\rvert}{N_h}\times100
$$

where $D_h'$ is the dataset after retaining the first row for each identifier.

For $p$ harmonised model features, semantic missingness after cleaning is:

$$
M_h^{semantic}
=
\frac{100}{N_hp}
\sum_{i=1}^{N_h}\sum_{j=1}^{p}
\mathbb{1}
\left(
z_{ij,h}\in
\{\text{missing},\text{Unknown},\text{Not recorded}\}
\right)
$$

The retention ratio after deduplication is:

$$
\operatorname{RetentionRate}_h
=
\frac{\lvert D_h'\rvert}{\lvert D_h\rvert}
=
1-R_h^{dedup}/100
$$

For source-observed value $x$, value-retention is:

$$
\operatorname{RetainedRate}_h
=
\frac{
\sum_i
\mathbb{1}
\left(
z_{ih}^{out}=x_{ih}^{source}
\land
x_{ih}^{source}\text{ is observed}
\right)
}{
\sum_i
\mathbb{1}
\left(
x_{ih}^{source}\text{ is observed}
\right)
}
$$

Median imputation, vital-sign replacement, and structural placeholders are changed or unavailable values rather than retained source observations.

---

# 9. Feature Engineering and Local Data Preparation

## 9.1 Logical feature set

The active model feature list is:

```python
features = [
    "Age",
    "Sponsor",
    "Region",
    "Pulse",
    "Resp",
    "Temp",
    "Sys",
    "Dia",
    "Procedures",
    "Medications",
    "Age_bin",
]
```

Six values are numeric: age and five vital signs. Five fields are categorical:

- `Sponsor`
- `Region`
- `Procedures`
- `Medications`
- `Age_bin`

## 9.2 Categorical encoding

Each categorical field is one-hot encoded:

```python
from sklearn.preprocessing import OneHotEncoder

for column in CAT_COLS:
    encoder = OneHotEncoder(
        sparse_output=False,
        handle_unknown="ignore",
    )
    encoder.fit(combined_hospital_data[[column]])
    GLOBAL_ENCODERS[column] = encoder

    encoded = encoder.transform(df[[column]])
    encoded_df = pd.DataFrame(
        encoded,
        columns=[
            f"{column}_{index}"
            for index in range(encoded.shape[1])
        ],
    )

    df = pd.concat(
        [df.drop(columns=[column]), encoded_df],
        axis=1,
    )
```

For category $c$ in field $j$, one-hot encoding produces:

$$
\phi_j(c)
=
\left[
\mathbb{1}(c=c_1),
\mathbb{1}(c=c_2),
\ldots,
\mathbb{1}(c=c_m)
\right]
$$

Unknown categories are ignored instead of raising an encoding exception.

The encoding dimensions can be calculated as:

$$
d_{\text{encoded}}
=
d_{\text{numeric}}
+
\sum_{j\in\mathcal C}
\lvert
\operatorname{domain}(X_j)
\rvert
$$

where $\mathcal C$ is the set of categorical fields, $d_{\text{numeric}}=6$, and each category contributes one binary indicator.

For global or combined encoders, an unseen category $u$ is represented by a zero vector:

$$
\phi_j(u)=\mathbf{0}
\quad\text{when}\quad
u\notin\operatorname{domain}(X_j)
$$

The repository reports a 3,794-dimensional encoded input:

| Feature group | Dimensions |
|---|---:|
| Medications | 3,749 |
| Region | 23 |
| Sponsor | 3 |
| Procedures | 2 |
| Age_bin | 7 |
| Numeric inputs | 6 |
| **Reported total** | **3,794** |

The exact dimension should be regenerated from the encoder cache and the cleaned data before final publication.

## 9.3 Numeric scaling

The implementation applies `StandardScaler` locally:

```python
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df.values)
X = torch.tensor(X_scaled, dtype=torch.float32)
```

For feature $j$:

$$
z_{ij}
=
\frac{x_{ij}-\mu_j}{\sigma_j+\varepsilon}
$$

This is useful for numerical optimisation. However, each hospital fitting its own scaler can yield a different representation for the same feature. A production system should use an approved common or privacy-safe scaling policy.

## 9.4 Train/test split

The implementation makes the holdout test partition before SMOTE:

```python
X_train_np, X_test_np, y_train_np, y_test_np = train_test_split(
    X_np,
    y_np,
    test_size=0.2,
    random_state=42,
    stratify=stratify,
)
```

The test partition remains at the hospital and contains only original observations. It is used for evaluation after federated rounds.

## 9.5 SMOTE

SMOTE is fitted only to the training portion:

```python
counter = Counter(y_train_np)
minimum_count = min(counter.values())

if USE_SMOTE and minimum_count > 1:
    k_neighbors = min(minimum_count - 1, 5)

    smote = SMOTE(
        sampling_strategy="auto",
        random_state=42,
        k_neighbors=k_neighbors,
    )

    X_train_np, y_train_np = smote.fit_resample(
        X_train_np,
        y_train_np,
    )
```

For a minority observation $x_i$ and neighbour $x_{nn}$:

$$
x_{\text{new}}
=
x_i+\lambda(x_{nn}-x_i),
\qquad
\lambda\sim U(0,1)
$$

This prevents synthetic records from entering the test set. The synthetic samples remain local and are never sent to the server.

---

# 10. Local Neural Network

## 10.1 Model architecture

The active `HospitalModel` is a compact fully connected classifier:

```python
class HospitalModel(nn.Module):
    def __init__(self, input_size, num_classes):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(input_size, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.net(x.float())
```

## 10.2 Architecture interpretation

| Layer | Size | Purpose |
|---|---:|---|
| First linear | 3,794 to 128 | Combines encoded and numeric features |
| LayerNorm | 128 | Stabilises activations |
| ReLU | 128 | Adds nonlinear capacity |
| Dropout | 30% | Reduces overfitting |
| Second linear | 128 to 64 | Learns a compressed representation |
| LayerNorm | 64 | Stabilises second representation |
| ReLU | 64 | Adds nonlinear interaction |
| Dropout | 20% | Reduces overfitting |
| Output linear | 64 to number of classes | Produces class logits |

The hidden representation can be written in stages:

$$
h_1
=
\operatorname{ReLU}
\left(
\operatorname{LayerNorm}(W_1x+b_1)
\right)
\odot m_1
$$

$$
h_2
=
\operatorname{ReLU}
\left(
\operatorname{LayerNorm}(W_2h_1+b_2)
\right)
\odot m_2
$$

$$
a
=
W_3h_2+b_3
$$

where $m_1$ and $m_2$ are independent dropout masks during training and $\odot$ denotes element-wise multiplication. The output logits are $a\in\mathbb R^C$.

The softmax probability for class $c$ is:

$$
p_c
=
\frac{\exp(a_c)}
{\sum_{r=1}^{C}\exp(a_r)}
$$

## 10.3 Weighted cross-entropy

The implementation calculates inverse-frequency class weights:

$$
\hat{w}_c=\frac{1}{n_c+10^{-6}}
$$

The weights are normalised:

$$
w_c
=
\hat{w}_c
\frac{C}{\sum_{r=1}^{C}\hat{w}_r}
$$

The weighted cross-entropy objective is:

$$
\mathcal{L}
=
-\sum_{i=1}^{N}
w_{y_i}
\sum_{c=1}^{C}
q_{ic}\log p_{ic}
$$

where $p_{ic}$ is a softmax probability and $q_{ic}$ is a label-smoothed target.

The smoothed target for true class $y_i$ is:

$$
q_{ic}
=
\begin{cases}
1-\alpha+\frac{\alpha}{C},
& c=y_i \\
\frac{\alpha}{C},
& c\ne y_i
\end{cases}
$$

For the implementation's smoothing factor $\alpha=0.05$, the target is therefore slightly less than $1$ for the observed class and slightly greater than $0$ for all remaining classes.

At the start of local training, the client computes:

$$
n_c=\sum_{i=1}^{N_k}\mathbb{1}(y_i=c)
$$

and the normalised loss weight:

$$
w_c
=
\frac{(n_c+\epsilon)^{-1}}
{\sum_{r=1}^{C}(n_r+\epsilon)^{-1}}
C
$$

## 10.4 Local optimisation

```python
criterion = nn.CrossEntropyLoss(
    weight=weights,
    label_smoothing=0.05,
)

optimizer = optim.Adam(
    model.parameters(),
    lr=0.001,
)

for epoch in range(30):
    model.train()
    optimizer.zero_grad()

    logits = model(X_train)
    loss = criterion(logits, y_train)

    loss.backward()
    optimizer.step()
```

The default federated round is 30 local epochs. The local test partition is not included in this training loop.

---

# 11. Federated Learning and FedAvg

## 11.1 Active server

The active server is `server/server_app.py`:

```python
import flwr as fl


class FederatedAveraging(fl.server.strategy.FedAvg):
    """Standard weighted FedAvg.

    Secure aggregation is not enabled.
    """


if __name__ == "__main__":
    fl.server.start_server(
        server_address="127.0.0.1:9090",
        config=fl.server.ServerConfig(num_rounds=10),
        strategy=FederatedAveraging(
            on_fit_config_fn=lambda server_round: {
                "server_round": server_round
            }
        ),
    )
```

## 11.2 FedAvg formula

At round $t$, server weights are:

$$
w_{t+1}
=
\sum_{k=1}^{K}
\frac{n_k}{\sum_{j=1}^{K}n_j}
w_{t+1}^{(k)}
$$

where:

- $w_{t+1}^{(k)}$ is client $k$'s locally updated model.
- $n_k$ is client $k$'s number of local training examples.
- $K$ is the number of participating clients.

Because Hospital A has more cleaned records than the other hospitals, it contributes more to weighted aggregation.

In model parameter notation, FedAvg can be expanded for each tensor coordinate $q$:

$$
w_{t+1,q}
=
\frac{
n_A w_{t+1,q}^{(A)}
+
n_B w_{t+1,q}^{(B)}
+
n_C w_{t+1,q}^{(C)}
}{
n_A+n_B+n_C
}
$$

The unnormalised and normalised update differences are:

$$
\Delta w^{(k)}
=
w_{t+1}^{(k)}-w_t
$$

$$
\Delta w
=
\sum_{k=1}^{K}
\frac{n_k}{\sum_j n_j}
\Delta w^{(k)}
$$

This makes clear that FedAvg combines local parameter deltas as well as local parameter states.

## 11.3 Local client fit

Conceptually:

```python
def fit(self, parameters, config):
    self.set_parameters(parameters)

    for epoch in range(30):
        self.model.train()
        optimizer.zero_grad()

        logits = self.model(self.X_train)
        loss = criterion(logits, self.y_train)

        loss.backward()
        optimizer.step()

    return (
        self.get_parameters(),
        len(self.X_train),
        privacy_metrics,
    )
```

## 11.4 Evaluation

Conceptually:

```python
def evaluate(self, parameters, config):
    self.set_parameters(parameters)
    self.model.eval()

    with torch.no_grad():
        logits = self.model(self.X_test)
        loss = criterion(logits, self.y_test)
        predictions = logits.argmax(dim=1)

    metrics = compute_metrics(
        y_true=self.y_test.numpy(),
        y_pred=predictions.numpy(),
    )

    return float(loss), len(self.X_test), metrics
```

The coordinator receives only the return values from `evaluate()` and does not receive the local feature matrix or test CSV.

---

# 12. Differential Privacy

## 12.1 Opacus integration

The active client imports `PrivacyEngine` and can make the model private:

```python
from opacus import PrivacyEngine

privacy_engine = PrivacyEngine(accountant="rdp")

model, optimizer, train_loader = privacy_engine.make_private(
    module=model,
    optimizer=optimizer,
    data_loader=train_loader,
    noise_multiplier=DP_NOISE_MULTIPLIER,
    max_grad_norm=DP_MAX_GRAD_NORM,
)

epsilon = privacy_engine.get_epsilon(DP_DELTA)

privacy_metrics = {
    "dp_epsilon": epsilon,
    "dp_delta": DP_DELTA,
}
```

## 12.2 Default parameters

| Parameter | Default | Purpose |
|---|---:|---|
| `MWAKATOBE_DP_NOISE_MULTIPLIER` | 1.1 | Gaussian noise scale |
| `MWAKATOBE_DP_MAX_GRAD_NORM` | 1.0 | Per-sample clipping threshold |
| `MWAKATOBE_DP_DELTA` | $10^{-5}$ | Privacy failure probability |
| `MWAKATOBE_DP_BATCH_SIZE` | 256 | DP batch size |

## 12.3 Per-sample clipping

For per-example gradient $g_i$:

$$
\bar{g}_i
=
g_i
\min\left(
1,
\frac{C}{\lVert g_i\rVert_2+10^{-8}}
\right)
$$

The noisy batch gradient is:

$$
\widetilde{g}
=
\frac{1}{B}
\left(
\sum_{i=1}^{B}\bar{g}_i
+
\mathcal{N}(0,\sigma^2 C^2 I)
\right)
$$

The epsilon reported by Opacus depends on:

- Data-loader length.
- Batch size.
- Sampling strategy.
- Noise multiplier.
- Clipping norm.
- Number of DP steps.
- Delta.
- Accountant assumptions.

No DP claim should be reported without the full configuration and the actual computed epsilon/delta values.

## 12.4 Privacy-accounting relation

RDP composition can be viewed as an accountant mapping a sequence of sampling and noise parameters to Rényi privacy values:

$$
\epsilon_{\mathrm{RDP}}(\alpha)
=
\sum_{\ell=1}^{T}
\rho_\ell(\alpha)
$$

The accountant then converts the accumulated Rényi differential privacy value to approximate $(\epsilon,\delta)$ privacy:

$$
\epsilon
=
\epsilon_{\mathrm{RDP}}(\alpha)
+
\frac{\log(1/\delta)}
{\alpha-1}
$$

The Opacus privacy engine reports:

$$
(\epsilon,\delta)
=
\left(
\operatorname{RDPAccountant}(D,N,B,\sigma,C,T),
\delta
\right)
$$

where $D$ is the local dataset, $N$ is dataset size, $B$ is batch size, $\sigma$ is noise multiplier, $C$ is clipping norm, $T$ is DP step count, and $\delta$ is fixed externally.

The privacy budget across $R$ federated rounds is not automatically the same as one client’s DP-SGD guarantee for all rounds unless the composition, client sampling, and round participation are defined. The proper accountant must combine every DP step and participating client.

---

# 13. Secure Aggregation and Security Limitations

## 13.1 Secure aggregation status

| Control | Current status |
|---|---|
| Local training | Implemented |
| Weighted FedAvg | Implemented |
| Model-update noise | Prototype/DP-SGD implementation |
| Custom masking helper | Present but not cryptographic secure aggregation |
| Flower SecAgg/SecAgg+ | Not enabled |
| Mutual TLS | Not documented as implemented |
| Client authentication | Not documented as implemented |

The active server receives individual local model updates. It therefore must not be described as cryptographically secure aggregation.

## 13.2 Residual threats

- A curious or compromised coordinator can inspect individual updates.
- Model parameters may support membership inference.
- Rare categories may retain re-identification potential.
- Malicious clients can poison or destabilise the federation.
- A malicious server can alter global model updates.
- Environment logs or temporary files may expose identifiers or model information.
- Weak key storage may expose hashing or future aggregation secrets.

## 13.3 Future secure-aggregation formula

For true additive masking, client masks $r_k$ would satisfy:

$$
\sum_{k=1}^{K}r_k=0
$$

The aggregate then cancels masks:

$$
\sum_{k=1}^{K}(w_k+r_k)
=
\sum_{k=1}^{K}w_k
$$

A production system requires authenticated key exchange, pairwise masks, participant thresholds, dropout recovery, and a tested protocol.

---

# 14. Evaluation and Fairness

## 14.1 Metrics

The implementation calculates:

- Accuracy
- Precision
- Recall/sensitivity
- Specificity
- F1
- False-positive rate
- False-negative rate
- Local loss
- Local accuracy
- Confusion matrices

Binary metrics are:

$$
\operatorname{Accuracy}
=
\frac{TP+TN}{TP+TN+FP+FN}
$$

$$
\operatorname{Precision}
=
\frac{TP}{TP+FP}
$$

$$
\operatorname{Recall}
=
\frac{TP}{TP+FN}
$$

$$
\operatorname{Specificity}
=
\frac{TN}{TN+FP}
$$

$$
\operatorname{F1}
=
\frac{2PR}{P+R}
$$

For a one-vs-rest class $c$, class-level metrics are:

$$
TP_c
=
\sum_i
\mathbb{1}
\left(
y_i=c\land \hat y_i=c
\right)
$$

$$
FP_c
=
\sum_i
\mathbb{1}
\left(
y_i\ne c\land \hat y_i=c
\right)
$$

$$
FN_c
=
\sum_i
\mathbb{1}
\left(
y_i=c\land \hat y_i\ne c
\right)
$$

The macro-average gives every class equal weight:

$$
F1_{\text{macro}}
=
\frac{1}{C}
\sum_{c=1}^{C}
\frac{
2TP_c
}{
2TP_c+FP_c+FN_c
}
$$

The hospital-weighted contribution to an aggregate metric is:

$$
M_{\text{weighted}}
=
\sum_{k=1}^{K}
\frac{n_k^{test}}{\sum_j n_j^{test}}
M_k
$$

## 14.2 Binary outcome interpretation

The four-class labels remain:

- Home
- Referral
- Death
- Unknown

For binary confusion matrices, class 0 (Home) can be negative and classes 1-3 can be combined as positive/non-home outcomes. This reduction must be stated explicitly in every report.

## 14.3 Why accuracy is insufficient

The outcome distributions are roughly:

- Hospital A: 99.85% Home
- Hospital B: 98.79% Home
- Hospital C: 98.87% Home

A model that predicts every outcome as Home can achieve high accuracy while completely failing on referrals or death. Macro-F1, minority recall, false-negative rate, calibration, and class-level sensitivity are therefore necessary.

## 14.4 Fairness dimensions

A complete fairness evaluation should report:

- Recall by hospital.
- Recall by sponsor.
- False-negative rate by hospital.
- False-positive rate by sponsor.
- Macro-F1.
- Calibration error.
- Missingness disparities.
- Model performance under data-volume disparities.

`fairness_utils.py` contains sponsor-level distribution and sponsor-stratified SMOTE utilities, but these functions are not a complete fairness certification.

---

# 15. Available Results and Figures

## 15.1 Current repository figures

The following repository image is currently available:

![FedArg dataset distribution](results/global/dataset_sizes_by_hospital.png)

Additional patent and diagram images are available:

### Implementation map

![FedArg implementation map](patent/FedAfya_Figure_Implementation_Map.png)

### Evaluation snapshot

![FedArg evaluation snapshot](patent/FedAfya_Figure_Evaluation_Snapshot.png)

### Privacy flow

![FedArg privacy flow](patent/FedAfya_Privacy_Flow_Diagram.png)

### Privacy controls flow

![FedArg privacy controls](patent/FedAfya_Privacy_Controls_Flow.png)

## 15.2 Missing or historical result evidence

The README may reference per-hospital accuracy curves, loss curves, confusion matrices, and experiment-comparison images, but the current `results/` inventory does not contain a complete set of those figures.

The following artifacts should not be reported as current evidence until regenerated:

- Hospital accuracy curves.
- Hospital loss curves.
- Hospital confusion matrices.
- `experiment_runs.csv`.
- `experiment_summary.csv`.
- Experiment-comparison plots.
- Privacy-budget CSV files.

If historical matrices were generated under an earlier outcome mapping, they may not match the corrected four-class mapping.

---

# 16. Reproducibility and Testing

## 16.1 Minimum run metadata

Every published run should record:

- Git commit.
- Worktree state.
- Raw input checksums.
- Python version.
- Package versions.
- Random seed.
- Split ratio.
- SMOTE parameters.
- Number of rounds.
- Number of local epochs.
- Learning rate.
- DP noise multiplier.
- DP clipping norm.
- Delta.
- Batch size.
- Outcome mapping version.
- Encoder vocabulary.

## 16.2 Raw snapshot checksums

The preprocessing protocol records the current input hashes:

| File | SHA-256 |
|---|---|
| `HospitalA.csv` | `33f59739486b47a15c074e4574674fb77c6b644d8867c9cf1b2c67eb37130c7b` |
| `HospitalB.csv` | `5d62c1fd27d7946d9b0603b972d8a9e498e11fd25a132cf596c8477b7f0a5b28` |
| `HospitalC.csv` | `bfafd2e7ed81e3b7b6f4316c85b8cd795eeede2c6cca90333c4065038dd87cdf` |

## 16.3 Recommended tests

| Test | Acceptance criterion |
|---|---|
| Alias detection | Every required source field maps or is documented as unavailable |
| Deduplication | Only the specified identifier duplicates are removed |
| Range validation | No vital sign remains outside the valid interval |
| Outcome mapping | Every known outcome maps consistently |
| SMOTE split order | The test set contains original rows only |
| Encoder consistency | All clients receive the same input dimension |
| FedAvg | Aggregation weight equals $n_k/\sum n_j$ |
| Privacy export | Epsilon and delta are exported for each hospital |
| Payload inspection | No raw CSV row or feature matrix leaves the client |

## 16.4 Basic execution

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

python main.py
```

Before deployment, set hashing salts:

```powershell
$env:MWAKATOBE_SALT_ID="replace-with-a-random-secret"
$env:MWAKATOBE_SALT_NAME="replace-with-a-random-secret"
$env:MWAKATOBE_SALT_REGION="replace-with-a-random-secret"
$env:MWAKATOBE_SALT_DISTRICT="replace-with-a-random-secret"
$env:MWAKATOBE_SALT_WARD="replace-with-a-random-secret"
$env:MWAKATOBE_SALT_DIAGNOSES="replace-with-a-random-secret"
```

---

# 17. Deployment and Operations

## 17.1 Production requirements

A real hospital deployment requires:

1. An isolated client process per institution.
2. Mutual TLS or equivalent authenticated transport.
3. Hospital identity and access management.
4. Secret storage through a vault or secret manager.
5. Cryptographic secure aggregation.
6. Typed and size-validated payloads.
7. Append-only audit logs.
8. Access controls for raw records.
9. Protected local test partitions.
10. Model-release and rollback procedures.

## 17.2 Deployment sequence

```mermaid
flowchart TD
    A[Approve data-sharing agreement] --> B[Provision hospital client]
    B --> C[Configure local data boundary]
    C --> D[Load versioned encoder and mapping]
    D --> E[Authenticate mutual TLS]
    E --> F[Join training federation]
    F --> G[Run local DP-SGD]
    G --> H[Securely aggregate updates]
    H --> I[Evaluate global model locally]
    I --> J[Audit, review, and release]
```

## 17.3 Monitoring

The production system should monitor:

- Client participation.
- Round completion.
- Update norms.
- Parameter anomalies.
- Data drift.
- Model calibration.
- Per-hospital recall.
- Privacy budget.
- Transport failures.
- Secure-aggregation dropouts.
- Audit events.

---

# 18. Risks and Limitations

| Risk | Impact | Mitigation |
|---|---|---|
| Extreme class imbalance | Accuracy is misleading | Macro-F1, recall, calibration, and minority metrics |
| Local scaling mismatch | Feature representations differ | Shared or privacy-safe scaling |
| Encoder vocabulary mismatch | Client dimensions differ | Versioned encoder bundle |
| Historical result mismatch | Invalid publication evidence | Regenerate with corrected mappings |
| Update leakage | Model or membership inference | DP-SGD, secure aggregation, and leakage tests |
| Malicious client | Poisoned model | Robust aggregation and anomaly detection |
| Malicious coordinator | Model manipulation | Authentication and independent validation |
| Rare quasi-identifiers | Re-identification risk | Generalisation and formal re-identification assessment |
| Static/local deployment | No institutional isolation | Service isolation and network controls |
| Clinical misuse | Harm | Human oversight, ethics review, and clinical validation |

---

# 19. Future Work

## 19.1 Near-term repository work

1. Regenerate every loss and accuracy figure.
2. Regenerate every confusion matrix.
3. Add the experiment summary CSV and plots.
4. Freeze the data snapshot and code revision.
5. Add unit tests for preprocessing and SMOTE ordering.
6. Add integration tests for server and client communication.
7. Establish one authoritative model implementation.
8. Verify the 3,794-feature encoded dimension.

## 19.2 Privacy engineering

- Deploy Flower SecAgg/SecAgg+.
- Verify the DP-SGD sampling assumption.
- Publish epsilon/delta values per round.
- Conduct membership-inference tests.
- Conduct model-inversion tests.
- Implement robust aggregation.
- Move secrets into a managed vault.

## 19.3 Clinical validation

- Validate on independent hospital data.
- Test across temporal cohorts.
- Perform calibration analysis.
- Estimate uncertainty.
- Report sponsor and hospital subgroup metrics.
- Obtain ethics and clinical-governance approvals.

---

# 20. Conclusion

FedArg demonstrates the complete research pattern required for privacy-oriented multi-hospital machine learning:

$$
\text{Raw hospital data}
\rightarrow
\text{Local preprocessing and training}
\rightarrow
\text{Model parameters}
\rightarrow
\text{Federated aggregation}
\rightarrow
\text{Shared global model}
$$

Its strongest demonstrated property is that patient records remain in the local data workflow. It also provides clear data engineering, common outcome mappings, SMOTE before training, weighted FedAvg, hospital-level evaluation, and optional DP-SGD.

The project should be described as a **research prototype**. Production claims require additional work in:

- Secure aggregation.
- Mutual authentication.
- Secret management.
- Independent DP validation.
- External clinical validation.
- Regulatory governance.
- Fairness and calibration assessment.

Until those elements are implemented and independently verified, the document is appropriate for academic, architectural, and patent-review discussions, but not as evidence of a clinically safe or fully privacy-preserving healthcare system.
