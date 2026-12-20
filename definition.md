# Definitions and equations

Reference for the quantities, formulas and metrics used in the project. Each section names the source module or notebook cell where the definition lives. Current defaults come from `ETB_LLM_Categoriser.ipynb` Part A and `config.py`; where they differ, both are noted.

## Notation

- $i = 1,\dots,N$ indexes customers (or evaluated rows).
- $y_i$ is the stored category label; $\hat y_i$ is the model prediction.
- $c \in \mathcal{C}$ is a category. The six categories are `Early-Warning`, `Dormant`, `Revolver`, `Affluent Transactor`, `Salary-Primary Digital`, `Steady Mainstream`.
- $\mathbf{1}[\cdot]$ is 1 when the condition is true and 0 otherwise.
- $\operatorname{clip}(x, a, b) = \min(\max(x, a), b)$; $\operatorname{clip}_{[a,b]}$ is the same.

---

## 1. Raw customer features

Defined in `data_generation/generate_data.py` and listed in `config.py` / `baseline/features.py`.

| Column | Definition |
|---|---|
| `customer_id` | `C000001`, `C000002`, … in generated order |
| `tenure_months` | Months as a customer, integer 1–180 |
| `cc_limit` | Credit limit in ₹, rounded to the nearest ₹10,000, minimum ₹30,000 |
| `util_pct` | Point-in-time utilisation in %, 0–100 |
| `spend_6m` | Card spend over six months in ₹, 0–1,500,000 |
| `spend_trend_pct` | Six-month spend trend in %, −100 to 300 |
| `n_txn_6m` | Transactions over six months, 0–1,500 |
| `top_merchants` | `|`-joined synthetic merchant names |
| `pay_behaviour` | `full`, `partial` or `minimum` |
| `repay_ratio_pct` | Share of bill repaid: 100 for full, 30–90 for partial, 5–15 for minimum |
| `autopay` | Boolean |
| `has_savings` | Boolean |
| `savings_avg_bal` | Average savings balance in ₹; 0 when `has_savings` is false |
| `salary_credit` | Boolean; true only when `has_savings` is true |
| `digital_share_pct` | Share of digital transactions, 0–100 |
| `intl_share_pct` | Share of international transactions, 0–100 |
| `cash_adv_6m` | Cash advances over six months in ₹ |
| `emi_active` | Boolean |
| `dpd_12m` | Delinquency events (missed payments) in 12 months, 0–12 |

Derived label columns added by `labelling/label_data.py`: `risk_flag`, `segment`, `category`, `facts`, plus the noise-free `rule_risk_flag`, `rule_segment`, `rule_category`, and the boolean `label_noise`.

For XGBoost (`baseline/features.py`), the categorical payment field becomes one numeric feature:

$$
\texttt{pay\_code}(\texttt{pay\_behaviour}) =
\begin{cases}
0 & \text{full} \\
1 & \text{partial} \\
2 & \text{minimum}
\end{cases}
$$

The 17 XGBoost features are `tenure_months`, `cc_limit`, `util_pct`, `spend_6m`, `spend_trend_pct`, `n_txn_6m`, `repay_ratio_pct`, `savings_avg_bal`, `digital_share_pct`, `intl_share_pct`, `cash_adv_6m`, `dpd_12m`, `autopay`, `has_savings`, `salary_credit`, `emi_active`, `pay_code`.

---

## 2. Synthetic data generation

Source: `data_generation/generate_data.py`.

### 2.1 Sampling helpers

- **Truncated normal** `sample_truncated_normal(rng, μ, σ, low, high)`: draw $X \sim \mathcal{N}(\mu, \sigma^2)$ until $\text{low} \le X \le \text{high}$ (up to 100 attempts); if all attempts fail, return $\operatorname{clip}(X, \text{low}, \text{high})$.
- **Beta percentage** `sample_beta_pct(rng, (a, b))`: $U = \operatorname{clip}(\operatorname{round}(100\,\mathrm{Beta}(a,b)), 0, 100)$, returned as an integer.
- **Lognormal**: `rng.lognormal(μ, σ)` has $\ln X \sim \mathcal{N}(\mu, \sigma^2)$.

A profile $p$ is drawn from the six latent profiles with probability equal to its weight $w_p$ ($\sum_p w_p = 1$). The latent profiles are not target labels.

### 2.2 Generated fields

Let $p$ be the chosen profile and write its parameter tuple fields as in `PROFILES`.

**Credit limit** $L$:

$$
L = \max\!\left(30{,}000,\; 10{,}000 \cdot \operatorname{round}\!\left(\frac{\mathrm{TN}(\mu_L,\sigma_L; 30{,}000, 1{,}500{,}000)}{10{,}000}\right)\right).
$$

**Transactions** $n_{txn}$ (the generator variable for `n_txn_6m`):

$$
n_{txn} = \operatorname{round}\!\left(\mathrm{TN}(\mu_{txn}, \sigma_{txn}; 0, 1{,}500)\right).
$$

**Spend** $S_{6m}$:

$$
\mu_T = \max\!\left(250,\; \frac{\mu_{spend}}{\max(\mu_{txn}, 1)}\right), \qquad
T \sim \mathrm{TN}(\mu_T,\, 0.65\,\mu_T;\, 100,\, 100{,}000),
$$

$$
S_{activity} = n_{txn} \cdot T, \qquad
S_{anchor} \sim \mathrm{TN}(\mu_{spend}, \sigma_{spend};\, 0,\, 1{,}200{,}000),
$$

$$
S_{6m} = \operatorname{clip}\!\left(\operatorname{round}\!\left(0.60\,S_{activity} + 0.40\,S_{anchor}\right),\, 0,\, 1{,}500{,}000\right).
$$

**Utilisation** $U$ (`util_pct`):

$$
U_{profile} = \operatorname{clip}\!\left(\operatorname{round}(100\,\mathrm{Beta}(a_U,b_U)),\, 0,\, 100\right),
$$

$$
U_{spend} = \min\!\left(100,\; \operatorname{round}\!\left(\frac{100\,S_{6m}}{\max(6L,1)}\right)\right),
$$

$$
U = \operatorname{clip}_{[0,100]}\!\left(\operatorname{round}\!\left(0.78\,U_{profile} + 0.22\,U_{spend} + \varepsilon\right)\right), \qquad
\varepsilon \sim \mathcal{N}(0, 7^2).
$$

Utilisation is not defined as $S_{6m}/L$: the two signals refer to different time horizons.

**Payment behaviour and repayment ratio**:

- `pay_behaviour` $\sim$ categorical over `(full, partial, minimum)` with probabilities $p_{pay} = (p_{full}, p_{partial}, p_{minimum})$.
- `repay_ratio_pct` $= 100$ if full; uniformly random integer in $[30, 90]$ if partial; uniformly random integer in $[5, 15]$ if minimum.

**Savings and salary**:

- `has_savings` $\sim \mathrm{Bernoulli}(p_{savings})$.
- `salary_credit` $= 1$ with probability $p_{salary}$ conditional on `has_savings = 1`; otherwise 0.
- `savings_avg_bal`:

$$
B =
\begin{cases}
0 & \text{if has\_savings}=0 \\
\operatorname{clip}(\mathrm{LogNormal}(11.4, 0.85),\, 1{,}000,\, 7{,}500{,}000) & \text{if salary\_credit}=1 \\
\operatorname{clip}(\mathrm{LogNormal}(9.9, 1.05),\, 1{,}000,\, 5{,}000{,}000) & \text{if has\_savings}=1,\ \text{salary\_credit}=0
\end{cases}
$$

**Autopay**:

$$
\Pr(\texttt{autopay}=1) = \min\!\left(0.95,\; b(\texttt{pay\_behaviour}) + 0.12\cdot\mathbf{1}[\texttt{salary\_credit}=1]\right),
$$

with $b(\text{full}) = 0.67$, $b(\text{partial}) = 0.40$, $b(\text{minimum}) = 0.27$.

**Merchants**: number of merchant categories
$k = \text{random integer in } [1, \min(4, |M_p|)]$, where $M_p$ is the profile's merchant list; choose $k$ distinct categories uniformly, then one merchant uniformly from each category.

**Digital and international share**:

$$
\texttt{digital\_share\_pct} = \operatorname{clip}\!\left(\operatorname{round}(100\,\mathrm{Beta}(a_D,b_D)),\, 0,\, 100\right),
$$

$$
\texttt{intl\_share\_pct} = \operatorname{clip}\!\left(\operatorname{round}\!\left(100\,m_{intl}\,\mathrm{Beta}(1.2,\, b_{intl})\right),\, 0,\, 100\right),
$$

where $(m_{intl}, b_{intl})$ is the profile's `intl` tuple.

**Cash advances and EMI**:

$$
\texttt{cash\_adv\_6m} =
\begin{cases}
\operatorname{clip}(\mathrm{LogNormal}(8.8, 1.0),\, 500,\, \min(300{,}000, 1.5L)) & \text{with probability } p_{cash} \\
0 & \text{otherwise}
\end{cases}
$$

`emi_active` $\sim \mathrm{Bernoulli}(p_{emi})$.

**Delinquency** (`dpd_12m`):

$$
\texttt{dpd\_12m} =
\begin{cases}
\operatorname{clip}(\mathrm{Poisson}(1.25) + 1,\, 1,\, 12) & \text{with probability } p_{dpd} \\
0 & \text{otherwise}
\end{cases}
$$

**Spend trend**:

$$
T_{base} \sim \mathrm{TN}(\mu_{trend}, \sigma_{trend};\, -100,\, 300),
$$

$$
T = T_{base} - \mathbf{1}[\texttt{dpd\_12m} > 0]\left(\min(18,\, 3\cdot\texttt{dpd\_12m}) + \eta\right), \qquad \eta \sim \mathcal{N}(0, 5^2),
$$

$$
\texttt{spend\_trend\_pct} = \operatorname{clip}(\operatorname{round}(T),\, -100,\, 300).
$$

**Tenure**: random integer in $[1, 180]$.

---

## 3. Labelling rules and near-cutoff noise

Source: `labelling/rules.py`, `labelling/label_data.py`, thresholds in `config.RULES`.

### 3.1 Risk flag

Let $d = \texttt{dpd\_12m}$, $u = \texttt{util\_pct}$, $t = \texttt{spend\_trend\_pct}$. The risk flag $F$ is

$$
F = \mathbf{1}\!\left[d \ge 2 \;\lor\; \left(d \ge 1 \;\land\; (u \ge 75 \;\lor\; t \le -25)\right)\right].
$$

### 3.2 Segment

With $x = \texttt{n\_txn\_6m}$, $s = \texttt{spend\_6m}$, $p = \texttt{pay\_behaviour}$, $h = \texttt{has\_savings}$, $sal = \texttt{salary\_credit}$, $dig = \texttt{digital\_share\_pct}$, the first matching rule gives the segment:

| Segment | Condition |
|---|---|
| `Dormant` | $x \le 6 \;\lor\; s \le 10{,}000$ |
| `Revolver` | $u \ge 60 \;\land\; p \ne \text{full}$ |
| `Affluent Transactor` | $p = \text{full} \;\land\; s \ge 150{,}000 \;\land\; u < 40$ |
| `Salary-Primary Digital` | $h \;\land\; sal \;\land\; dig \ge 60 \;\land\; p \ne \text{minimum}$ |
| `Steady Mainstream` | none of the above |

### 3.3 Combined category

$$
C =
\begin{cases}
\text{Early-Warning} & \text{if } F = 1 \\
\text{Segment} & \text{if } F = 0
\end{cases}
$$

All `RULES` thresholds:

| Key | Value | Meaning |
|---|---:|---|
| `risk_dpd_alone` | 2 | Missed payments in 12m that flag by themselves |
| `risk_util` | 75 | Utilisation (%) threshold with $\ge 1$ missed payment |
| `risk_trend` | -25 | Spend-trend (%) threshold with $\ge 1$ missed payment |
| `dormant_txn` | 6 | Transactions at or below this = Dormant |
| `dormant_spend` | 10000 | Spend (₹) at or below this = Dormant |
| `revolver_util` | 60 | Utilisation (%) at or above this, not full payer = Revolver |
| `affluent_spend` | 150000 | Minimum spend (₹) for Affluent Transactor |
| `affluent_util` | 40 | Utilisation (%) must be below this for Affluent Transactor |
| `digital_share` | 60 | Minimum digital share (%) for Salary-Primary Digital |

The same rules in words are inserted into the system prompt by `config.rules_text()`.

### 3.4 Near-cutoff label noise

Let $\lambda = \texttt{LABEL\_NOISE}$ (`ETB_LABEL_NOISE`, default 1.0). A jittered copy of the rule inputs is formed with independent Gaussian noise:

$$
\tilde u = u + \varepsilon_u,\quad \varepsilon_u \sim \mathcal{N}(0, (2\lambda)^2),
$$
$$
\widetilde{dig} = dig + \varepsilon_d,\quad \varepsilon_d \sim \mathcal{N}(0, (2\lambda)^2),
$$
$$
\tilde t = t + \varepsilon_t,\quad \varepsilon_t \sim \mathcal{N}(0, (3\lambda)^2),
$$
$$
\tilde s = s\,(1 + \varepsilon_s),\quad \varepsilon_s \sim \mathcal{N}(0, (0.03\lambda)^2).
$$

Counts (`n_txn_6m`, `dpd_12m`) and categorical fields are not jittered. The rules are applied to $(\tilde u, \widetilde{dig}, \tilde t, \tilde s)$ and the other unchanged fields to produce the stored `risk_flag`, `segment` and `category`. The same rules on the unjittered inputs produce `rule_risk_flag`, `rule_segment` and `rule_category`. The random seed for the jitter is `SEED + 1`. Then

$$
\texttt{label\_noise}_i = \mathbf{1}[\texttt{category}_i \ne \texttt{rule\_category}_i].
$$

Facts in `facts` always quote the real (unjittered) input values.

---

## 4. Serialization, prompts and targets

Source: `dataset_prep/serialize.py`, `labelling/rules.py`, `config.py`.

### 4.1 Number formatting

- `inr_exact(x)` = `"₹" + f"{int(round(float(x))):,}"` (exact rupees with thousands separators). Used in prompts and facts.
- `inr(x)`: `"₹0"` if $x = 0$; `f"₹{x / 1e5:.1f}L"` if $x \ge 10^5$; otherwise `f"₹{round(x / 1000)}k"`.

### 4.2 Prompt text

`serialize(record)` writes seven lines:

```
Tenure: <m>m | Limit: <₹> | Util: <%>
Spend 6m: <₹> (trend <±%>) | Txns 6m: <n>
Top merchants: <m1, m2, ...>
Payment: <full|partial|minimum>, autopay <yes|no>, repay <%>
Savings a/c: <no | yes, avg bal <₹>, salary credit: <yes|no>>
Digital share: <%> | Intl share: <%> | Cash adv 6m: <₹> | EMI: <yes|no>
Delinquency 12m: <n>
```

### 4.3 Answer target

For customer $i$ with facts $f_1,\dots,f_m$:

```
Thoughts: <f1>; <f2>; …; <fm>.
Risk flag: <yes|no>
Segment: <segment>
Category: <category>
```

Facts are deduplicated in order: risk facts first when flagged (`<n> delinquency event(s) in 12m`, `utilisation <%>`, `spend trend <±%>`), then segment facts. The system prompt is `SYSTEM_PROMPT` built from `rules_text()` and asks for exactly these four lines.

### 4.4 Parsing predictions

- `parse_category(text)`: regex `Category:\s*(.+)` (single line), strip whitespace and a trailing period; return the value only if it exactly matches a `CATEGORIES` entry, else `"INVALID"`.
- `parse_segment(text)`: same for `Segment:\s*(.+)` against `SEGMENTS`, else `"INVALID"`.
- `parse_risk_flag(text)`: regex `Risk flag:\s*(yes|no)\b` (case-insensitive); returns lowercase `"yes"`/`"no"`, else `"INVALID"`.
- Inspection behaviour parser (`visualization/behaviour.py`): first alphabetic phrase after `Category:`; returns the longest matching category prefix, else `"INVALID"`.

### 4.5 Grounding

Let $\text{Thoughts}(o)$ be the text of output $o$ before the first `Risk flag:`, `Segment:` or `Category:` marker. Extracting decimal number tokens from it,

$$
\mathcal{N}(o) = \operatorname{regex}\big(\text{Thoughts}(o),\; \texttt{\textbackslash d+(?:\textbackslash .\textbackslash d+)?}\big),
$$

$$
\text{grounded}(o, r) = \mathbf{1}\!\left[\forall\, n \in \mathcal{N}(o),\; n \text{ is a literal substring of the input record } r\right].
$$

This is a string-containment check, not a numeric or semantic check. `thoughts_grounded_pct` $= 100 \cdot \frac{1}{N}\sum_i \text{grounded}_i$.

---

## 5. Splits, rebalancing and sampling

Source: `dataset_prep/build_dataset.py`, `utils.py`.

### 5.1 Stratified split

Two-stage split using `train_test_split` with `stratify=category` and `random_state=SEED`:

1. train $= 70\%$ of rows; remainder $= 30\%$.
2. remainder split $50/50$ into valid and test ($15\%$ each).

For $N$ rows with class share $p_c$, stratification targets approximately $N_{s,c} = N_s p_c$ rows of class $c$ in split $s$. With $N=6{,}000$: 4,200 train / 900 valid / 900 test.

### 5.2 Rebalancing `train.jsonl`

Only the LLM `train.jsonl` is rebalanced; XGBoost's `train.parquet` and valid/test keep the natural mix. With ratio $\rho = \texttt{BALANCE\_RATIO}$ (default 0.35) and class counts $n_c$:

$$
m = \operatorname{round}\!\left(\rho \cdot \max_c n_c\right).
$$

For each category with $n_c < m$, add $m - n_c$ rows sampled from that category with replacement (`random_state=SEED`); keep all original rows and shuffle the combined frame. Rows are duplicated, not synthesised. $\rho \le 0$ disables rebalancing.

### 5.3 Evaluation sample

`utils.eval_sample(frame, n, seed, min_per_class=0)`:

- $n \leftarrow \min(n, |\text{frame}|)$.
- If `min_per_class <= 0` (default; `EVAL_MIN_PER_CLASS = 0`): plain random sample of $n$ rows without replacement with `random_state=seed`. Current default `N_EVAL = 450`.
- If `min_per_class > 0`: each class contributes $\min(\text{min\_per\_class}, n_c)$ rows; the remaining $\max(0, n - \text{rows picked})$ is filled randomly from remaining rows (so the result can exceed $n$); result is shuffled. Accuracy is then not a population estimate.
- Same seed and rows are used for every model and XGBoost.

### 5.4 Stratified behaviour sample

`visualization/behaviour.py::sample_records(n_per_class=10, seed=SEED)`: from `data/mlx/test.jsonl`, take $\min(10, n_c)$ rows from every category, concatenate and shuffle with the seed.

---

## 6. XGBoost baseline and inference

Source: `baseline/xgb_baseline.py`, `evaluation/evaluate.py`, `inference/narration_layer.py`, `inference/hybrid_predictor.py`.

Model: `XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.1, n_jobs=-1, random_state=SEED)`, trained on the 17-feature matrix and a `LabelEncoder` fitted on `CATEGORIES`.

For class probabilities $p_1,\dots,p_K$:

$$
\hat c = \arg\max_{c} p_c, \qquad \text{confidence} = \max_c p_c.
$$

- `HybridPredictor` triggers the LLM rationale path only when confidence is strictly below the threshold:
  $\mathrm{fallback} = \mathbf{1}[\max_c p_c < \tau]$, with default $\tau = 0.70$ (`LLM_CONFIDENCE_THRESHOLD`). If the LLM's category agrees with XGBoost, its output replaces the rationale (`xgb + llm (agreement)`); if it disagrees, XGBoost's category is kept and the row is flagged for review.
- `NarrationLayer` confidence notes: `< 0.7` low confidence (review recommended), `< 0.9` moderate confidence, $\ge 0.9$ high confidence.
- `NarrationLayer.get_top_features`: XGBoost per-row SHAP contributions (`pred_contribs=True`) for the predicted class; only positive contributions are kept, top 3 by value.

---

## 7. LoRA definitions and adapter geometry

Sources: `visualization/runs.py`, `training/train_lora.py`, `config.py`, `scripts/convert_peft_adapter.py`, `ETB_LLM_Categoriser.ipynb` Part F, `ETB_LoRA_Inspection.ipynb`.

### 7.1 Low-rank update

For a frozen base weight matrix $W_0 \in \mathbb{R}^{d \times k}$, the adapted matrix is

$$
W = W_0 + \Delta W, \qquad \Delta W = \frac{\alpha}{r}\,B A, \qquad A \in \mathbb{R}^{r \times k}, \quad B \in \mathbb{R}^{d \times r}, \quad r \ll \min(d,k).
$$

- $r$ = `LORA_RANK` (default 16).
- $\alpha$ = `LORA_ALPHA` (default 32).
- $s = \texttt{scale} = \alpha / r = 32/16 = 2$. MLX stores `scale` directly in `adapter_config.json`; PEFT stores `lora_alpha` and `r` (scale $=\alpha/r$, or $\alpha/\sqrt r$ when `use_rslora`).
- `runs.read_adapter` normalises both storage layouts to $A$ of shape $(r, \text{in})$ and $B$ of shape $(\text{out}, r)$.
- `runs.module_table` computes the unscaled product $\Delta = B A$ and multiplies by `scale`.

### 7.2 Norms of factors and update

For each adapted module $m$ (one layer × projection), with Frobenius norm $\lVert X \rVert_F = \sqrt{\sum_{i,j} X_{ij}^2}$ (`np.linalg.norm` for a matrix):

$$
\boxed{\;\lVert \Delta W \rVert_F = s\,\lVert B A \rVert_F = s\sqrt{\sum_{i,j}(BA)_{ij}^{\,2}}\;}
$$

$$
\|A\|_F = \sqrt{\sum_{i,j} A_{ij}^2}, \qquad \|B\|_F = \sqrt{\sum_{i,j} B_{ij}^2}
$$

$$
\max|\Delta W| = \mathrm{dw\_max} = s\,\max_{i,j}\left|(BA)_{ij}\right|.
$$

These are the `dw_norm`, `a_norm`, `b_norm` and `dw_max` columns in `module_table`. They are **absolute** norms: because base weights are 4-bit quantised, the relative quantity $\lVert \Delta W \rVert / \lVert W_0 \rVert$ is not computed without dequantising.

### 7.3 Singular values of the update

$\Delta W$ has rank at most $r$, so it has at most $r$ nonzero singular values. The code computes them with an $r \times r$ eigenproblem (`module_table`):

$$
\sigma_k(\Delta W) = s\,\sqrt{\operatorname{clip}\!\left(\operatorname{Re}\lambda_k\!\left((A A^\top)(B^\top B)\right),\,0,\,\infty\right)}, \qquad k=1,\dots,r,
$$

where the nonzero eigenvalues of $(A A^\top)(B^\top B)$ equal those of $(BA)(BA)^\top$, whose square roots are the singular values of $BA$. The `sv` array is sorted descending. A steep singular-value spectrum means the update is concentrated in few directions.

### 7.4 Trainable parameters and adapter size

For a module with input dimension $k$ and output dimension $d$, LoRA adds

$$
r k + d r = r(k + d)
$$

trainable parameters ($A$ plus $B$). The total is summed over every adapted module: `adapter_size` sums $\prod(\text{shape})$ over all tensors in `adapters.safetensors`. Adapter size in MB is file size / $10^6$ (`st_size / 1e6`).

With the default target projections and `LORA_LAYERS = 16`, the adapter covers $16 \times 7 = 112$ modules. `LORA_DROPOUT = 0.05`, optimizer `adamw`.

The seven selected projections (`config.LORA_KEYS`) are attached to every adapted layer: `runs.read_adapter` matches keys of the form `model.layers.<layer>.<family>.<projection>.lora_a` / `.lora_b` (or MLX's `lora_a`/`lora_b`); the inspection-notebook plot order (`PROJECTION_ORDER`) is the order in the table.

| Projection | Full module key | Family | Role in the transformer block |
|---|---|---|---|
| `q_proj` | `self_attn.q_proj` | Attention | Query projection, $k = d_{model} \rightarrow d = n_{heads} d_{head}$ |
| `k_proj` | `self_attn.k_proj` | Attention | Key projection, $k = d_{model} \rightarrow d = n_{kv\_heads} d_{head}$ |
| `v_proj` | `self_attn.v_proj` | Attention | Value projection, same output width as `k_proj` |
| `o_proj` | `self_attn.o_proj` | Attention | Output projection, $k = n_{heads} d_{head} \rightarrow d = d_{model}$ |
| `gate_proj` | `mlp.gate_proj` | MLP | Gated feed-forward branch, $k = d_{model} \rightarrow d = d_{ff}$ |
| `up_proj` | `mlp.up_proj` | MLP | Feed-forward value branch, $k = d_{model} \rightarrow d = d_{ff}$ |
| `down_proj` | `mlp.down_proj` | MLP | Feed-forward output projection, $k = d_{ff} \rightarrow d = d_{model}$ |

Here $d_{model}$ is the model hidden size, $d_{head}$ the attention head size, $n_{heads}$ / $n_{kv\_heads}$ the query / key-value head counts, and $d_{ff}$ the MLP intermediate size. With $L_{adapt} = 16$ adapted layers, rank $r$, and per-projection input/output widths $(k_p, d_p)$, the adapter's total trainable count is

$$
N_{\text{train}} = r \sum_{\ell=1}^{L_{adapt}} \sum_{p \in \mathcal{P}} \left(k_{\ell,p} + d_{\ell,p}\right), \qquad
\mathcal{P} = \{\texttt{q\_proj},\texttt{k\_proj},\texttt{v\_proj},\texttt{o\_proj},\texttt{gate\_proj},\texttt{up\_proj},\texttt{down\_proj}\}.
$$

This equals the `sum(math.prod(shape))` total reported by `evaluation/model_comparison.py::adapter_size` for the saved `adapters.safetensors`.

### 7.5 Checkpoint selection

Source: `training/train_lora.py::select_best_checkpoint`.

Validation runs every 100 steps (`--steps-per-eval 100`) on 25 validation batches (or the whole validation set with `-1`). Checkpoints are saved every 200 steps. Eligible steps are the steps with a validation loss that either equal the final step or have a saved checkpoint. The selected best checkpoint is

$$
\text{best} = \arg\min_{\text{step} \in \text{eligible}} \big(\text{val\_loss}(\text{step}),\; -\text{step}\big),
$$

so the lowest validation loss wins and a tie goes to the later step. The selected file replaces `adapters.safetensors` (what evaluation loads), the last-step adapter is kept as `final_adapters.safetensors`, and the choice is saved in `best_checkpoint.json` (`best_step`, `best_val_loss`, `final_step`, `final_val_loss`, `val_losses`). `--keep-final` skips selection.

### 7.6 Checkpoint evolution aggregates

For checkpoint step $t$ and module $m$ with value $d_{t,m} = \lVert\Delta W_{t,m}\rVert_F$ (`visualization/plots.py::checkpoint_evolution`):

$$
\text{total}(t) = \sum_m d_{t,m}, \qquad \text{mean}(t) = \frac{1}{M}\sum_m d_{t,m}, \qquad \text{max}(t) = \max_m d_{t,m},
$$

$$
\text{per projection }(t, p) = \frac{1}{|\mathcal{M}_p|}\sum_{m \in \mathcal{M}_p} d_{t,m}, \qquad
\text{per layer }(t, \ell) = \frac{1}{|\mathcal{M}_\ell|}\sum_{m \in \mathcal{M}_\ell} d_{t,m},
$$

where $\mathcal{M}_p$ are modules with projection $p$ and $\mathcal{M}_\ell$ modules in layer $\ell$.

### 7.7 Checkpoint PCA

Source: `visualization/plots.py::checkpoint_pca`. For $T$ checkpoints and $M$ modules, build the $T \times M$ matrix $F$ of per-module $\lVert\Delta W\rVert_F$ values (one row per checkpoint). Standardise each column $m$:

$$
Z_{t,m} = \frac{F_{t,m} - \mu_m}{\sigma_m}, \qquad \mu_m = \frac{1}{T}\sum_t F_{t,m}, \qquad \sigma_m = \sqrt{\frac{1}{T}\sum_t (F_{t,m}-\mu_m)^2},
$$

with $\sigma_m$ replaced by 1 when it is 0 (population std, `ddof=0`). Fit PCA with 3 components on $Z$; coordinates are the PC scores, and the title reports

$$
\text{explained ratio}_k = \frac{\lambda_k}{\sum_{j=1}^{M}\lambda_j},
$$

where $\lambda_k$ are the eigenvalues of the covariance matrix of $Z$ (equivalently squared singular values of $Z$ divided by $T$). At least 4 distinct checkpoints are needed to draw the path.

### 7.8 Current LoRA recipe (notebook Part A)

| Setting | Value | Config default |
|---|---:|---:|
| Iterations | 4200 (`LORA_ITERS`) | 2100 (`ITERS`) |
| Batch | 2 (`LORA_BATCH`) | 4 (`BATCH`) |
| Gradient accumulation | 1 (`GRAD_ACCUM_STEPS`) | 1 |
| Layers | 16 (`LORA_LAYERS`) | 16 |
| Learning rate | $10^{-4}$ | $10^{-4}$ |
| Rank $r$ | 16 | 16 |
| Alpha $\alpha$ | 32 | 32 |
| Scale $\alpha/r$ | 2 | 2 |
| Max sequence | 640 | 640 |
| Dropout | 0.05 (`LORA_DROPOUT`) | 0.05 |
| Optimizer | `adamw` | `adamw` |
| Gradient checkpointing | on | — |
| Mask prompt | on | — |

The notebook overrides `config.py` values in-process and through `ETB_*` environment variables for stage subprocesses.

---

## 8. Evaluation metrics

Sources: `evaluation/evaluate.py`, `evaluation/model_comparison.py`, `utils.py`, `ETB_LLM_Categoriser.ipynb` Part G.

### 8.1 Standard classification scores

For $N$ rows with true labels $y_i$ and predictions $\hat y_i$:

$$
\mathrm{Accuracy} = \frac{1}{N}\sum_{i=1}^{N}\mathbf{1}[y_i = \hat y_i].
$$

For category $c$:

$$
TP_c = \sum_i \mathbf{1}[y_i=c \land \hat y_i=c], \qquad
FP_c = \sum_i \mathbf{1}[y_i\ne c \land \hat y_i=c], \qquad
FN_c = \sum_i \mathbf{1}[y_i=c \land \hat y_i\ne c],
$$

$$
P_c = \frac{TP_c}{TP_c+FP_c}, \qquad
R_c = \frac{TP_c}{TP_c+FN_c}, \qquad
F1_c = \frac{2P_cR_c}{P_c+R_c} = \frac{2TP_c}{2TP_c+FP_c+FN_c},
$$

with zero divisions returning 0 (`zero_division=0`).

- **Macro-F1**: $\mathrm{MacroF1} = \frac{1}{K}\sum_{c=1}^{K} F1_c$, the unweighted mean over $K$ categories.
  - In `evaluation/evaluate.py` (`llm_macro_f1` in `metrics.json`), sklearn's default macro average over labels appearing in truth or prediction is used; an `INVALID` prediction can therefore appear as its own class there when it occurs.
  - In `evaluation/model_comparison.py`, macro-F1 averages only over **taxonomy categories present in the sample** (`categories_in`); `INVALID` is not a class of its own and only costs recall in the true category. With zero invalid answers the two definitions match.
- **Support** of category $c$: number of rows with $y_i = c$.
- **Recall by category** for inspection confusion matrices: $R_c = \frac{\text{diagonal}_c}{\text{row sum}_c}$.

### 8.2 Normalised confusion matrix

`evaluation/plots.py::normalized_confusion` and notebook Part G:

$$
M_{ij} = \frac{n_{ij}}{\sum_j n_{ij}},
$$

where $n_{ij}$ is the number of rows with true class $i$ and predicted class $j$. Each non-empty row sums to 1; the diagonal gives per-class recall. Rows are true categories, columns predicted.

### 8.3 Risk flag and segment scores

Source: `utils.risk_segment_metrics`.

- **Risk flag**: truth is `"yes"` if `risk_flag` is true else `"no"`; prediction comes from parsing the answer's `Risk flag:` line. Precision, recall and F1 are computed for the positive class `"yes"` only (labels `["yes"]`). `risk_invalid` = number of parsed `"INVALID"` flag answers.
- **Segment**: `segment_accuracy` is ordinary accuracy with `INVALID` counted wrong; `segment_macro_f1` is macro-F1 over the fixed `SEGMENTS` list with `INVALID` counted wrong (not a class); `segment_invalid` = number of parsed `"INVALID"` segment answers.
- **Category invalid**: `invalid_outputs` = number of rows whose parsed category is `INVALID` (`llm_pred == "INVALID"`).

### 8.4 Scores against noise-free rules

$$
\text{accuracy\_vs\_rules} = \frac{1}{N}\sum_i \mathbf{1}[\texttt{rule\_category}_i = \hat y_i], \qquad
\text{n\_noisy\_labels} = \sum_i \mathbf{1}[\texttt{rule\_category}_i \ne \texttt{category}_i].
$$

Here `category` is the stored (possibly jittered) label and `rule_category` is the noise-free rule answer. `llm_accuracy_vs_rules` and `n_noisy_labels` are computed on the same evaluation rows.

### 8.5 Error reporting

- **Error pairs**: rows with $\hat y_i \ne y_i$, grouped by exact `(actual category, predicted category)`, sorted by row count descending (`error_pairs`, Part G miss tables).
- **Largest single confusion**: maximum off-diagonal count $n_{ij}$ ($i \ne j$) in the category contingency table (`idxmax` picks the first in row-major order if several tie).
- **Recall range**: best and worst per-category recall $R_c$, used in the Part K summary.

### 8.6 Part K comparison wording

For XGBoost and primary LLM on the same rows, with macro-F1 gap $g = \text{XGB}_{\text{macro-F1}} - \text{LLM}_{\text{macro-F1}}$:

- $g > 0.005$: "XGBoost is the stronger classifier on this sample".
- $g < -0.005$: the LLM is stronger.
- otherwise: "the two models are effectively tied on this sample".

### 8.7 Behaviour metrics

Source: `visualization/plots.py::behaviour`, `visualization/behaviour.py`.

For the stratified behaviour sample of $N_b$ rows:

$$
\text{base\_format\_compliance} = \frac{1}{N_b}\sum_{i=1}^{N_b} \mathbf{1}[\text{"Category:"} \in \text{base\_answer}_i],
$$

$$
\text{same\_answer} = \frac{1}{N_b}\sum_i \mathbf{1}[\text{base\_pred}_i = \text{tuned\_pred}_i],
$$

plus ordinary base/tuned accuracy and macro-F1 (macro over categories present), and per-category recall:

$$
\text{recall}_c^{\text{model}} = \frac{1}{n_c}\sum_{i:\, y_i=c} \mathbf{1}[\text{pred}_i = c].
$$

Generation is greedy and deterministic. Base answers allow up to 400 tokens with thinking off; tuned answers use `MAX_NEW_TOKENS = 120`.

### 8.8 Data profile display definitions (Part C.1)

- Coverage of category $c$: $100\,n_c/N$, where $N = \sum_c n_c$.
- Boolean rate for flag $b$: $100 \times \operatorname{mean}(b)$ with True = 1, False = 0.
- Payment-behaviour mix: for each category, $100\cdot n_{\text{pay},c} / n_c$ (columns sum to 100%).
- Split share: $n_{s,c} / N_s$ per split.

---

## 9. Paired comparison statistics

Source: `evaluation/model_comparison.py`, `ETB_Model_Comparison.ipynb`.

### 9.1 Alignment

`align(results)` keeps rows where every run has the same `customer_id`; duplicates are dropped; when runs disagree on `category` or `prompt_text` for a shared customer, that row is excluded. Missing predictions become `"INVALID"`. Only aligned rows enter all comparison statistics.

### 9.2 Model agreement

For models $a$ and $b$ with predictions $p_a(i), p_b(i)$ on the $N$ aligned rows:

$$
A_{ab} = \frac{1}{N}\sum_{i=1}^{N}\mathbf{1}[p_a(i)=p_b(i)].
$$

This counts agreement whether both are right or both are wrong.

### 9.3 Outcome counts and error overlap

For a pair $(a,b)$:

| Outcome | Definition |
|---|---|
| both right | $\sum_i \mathbf{1}[p_a(i)=y_i \land p_b(i)=y_i]$ |
| only first right ($b$ discordant) | $\sum_i \mathbf{1}[p_a(i)=y_i \land p_b(i)\ne y_i]$ |
| only second right ($c$ discordant) | $\sum_i \mathbf{1}[p_a(i)\ne y_i \land p_b(i)=y_i]$ |
| both wrong | $\sum_i \mathbf{1}[p_a(i)\ne y_i \land p_b(i)\ne y_i]$ |

**Error overlap** (`error_overlap`): for every subset $S$ of models, count rows where exactly the models in $S$ are wrong:

$$
E(S) = \sum_{i=1}^{N}\left(\prod_{m\in S}\mathbf{1}[p_m(i)\ne y_i]\right)\left(\prod_{m\notin S}\mathbf{1}[p_m(i)=y_i]\right).
$$

Labels are `none` (no model wrong), `<model> only`, `A + B` for larger subsets, and `all models`. Stored as a table of $2^{M}$ rows for $M$ models.

### 9.4 Exact McNemar test

For a pair of models, let

$$
b = \#\{\text{only first right}\}, \qquad c = \#\{\text{only second right}\}, \qquad n = b+c.
$$

Only discordant rows enter the test. Under the null that both models have the same error rate, each discordant row is equally likely to favour either model, so $b \sim \mathrm{Binomial}(n, 0.5)$. The two-sided exact p-value (`mcnemar_exact`) is

$$
p = \min\!\left(1,\; \frac{2}{2^n}\sum_{i=0}^{\min(b,c)} \binom{n}{i}\right),
$$

with $p = 1$ when $n = 0$. A p-value below 0.05 is read as "the difference in error rate is unlikely to be chance". P-values are not corrected for testing several pairs.

### 9.5 Stratified bootstrap intervals

`bootstrap_differences(frame, models, resamples=1000, seed=1907)` (`BOOTSTRAP_RESAMPLES = 1000`, `BOOTSTRAP_SEED = 1907` in the comparison notebook):

For bootstrap replicate $r = 1,\dots,B$:

1. For each category $c$ with $n_c$ rows, draw $n_c$ row indices with replacement from category $c$.
2. Concatenate the draws; all models are scored on the same resampled rows.
3. Compute accuracy and macro-F1 for each model on that resample.

For each ordered pair $(a,b)$ and metric $m \in \{\text{accuracy}, \text{macro\_f1}\}$, the observed difference is

$$
\hat\Delta_m = \operatorname{score}_m(a) - \operatorname{score}_m(b),
$$

and the replicate differences are $\Delta_m^{(r)} = \operatorname{score}_m^{(r)}(a) - \operatorname{score}_m^{(r)}(b)$. The 95% percentile interval is

$$
\left[\operatorname{Percentile}_{2.5}\!\left(\{\Delta_m^{(r)}\}\right),\; \operatorname{Percentile}_{97.5}\!\left(\{\Delta_m^{(r)}\}\right)\right].
$$

Resampling is **within each category**, so every replicate keeps the evaluation sample's category counts; the interval therefore leaves out chance variation in the class mix. The bootstrap score implementation uses integer class codes, maps predictions outside the taxonomy to an extra code, and computes macro-F1 over the $n$ taxonomy classes only.

---

## 10. Cost, timing, training estimates and progress

Sources: `training/run_manager.py`, `training/progress.py`, `evaluation/model_comparison.py`, `ETB_LLM_Categoriser.ipynb` Part A/F, `visualization/runs.py`.

### 10.1 Passes over the training data

One mlx-lm iteration reads one batch. With $I$ iterations, batch size $B$ and $R$ lines in `train.jsonl`:

$$
\text{passes} = \frac{I \times B}{R}.
$$

Gradient accumulation $G$ raises the effective batch to $B\times G$ but does not increase the rows read at fixed iterations; the notebook recomputes the displayed passes from `iters × batch / train_rows`. With the current run: $4200 \times 2 / 5949 \approx 1.41$ passes.

### 10.2 Training-time estimate

`estimated_hours(run, seconds_per_validation=35, eval_every=100)`:

$$
\text{validations} = \left\lfloor \frac{I}{\text{eval\_every}} \right\rfloor + 1,
\qquad
\text{share} = \frac{t_{step}}{3.15},
$$

$$
\widehat{H}_{\text{train}} =
\frac{I \cdot t_{step} \cdot \frac{B}{2} + \text{validations}\cdot t_{val}\cdot \text{share}}{3600},
$$

where $t_{step}$ = `seconds_per_step` is stored at batch 2 (so scaling by $B/2$ adjusts to the run's batch), $t_{val} = 35$ s (`SECONDS_PER_VALIDATION`), and `eval_every = 100`. Evaluation time estimate:

$$
\widehat{T}_{\text{eval}} = \frac{N_{\text{eval}} \cdot t_{\text{row}}}{60}\ \text{minutes},
$$

where $t_{\text{row}}$ = `seconds_per_eval_row`. Current model settings: Qwen3 0.6B $t_{step}=1.65$ s, $t_{row}=0.8$ s; Qwen2.5 1.5B $t_{step}=3.15$ s, $t_{row}=1.5$ s. Current notebook overrides: `N_EVAL = 450`, `EVAL_MIN_PER_CLASS = 0`.

### 10.3 Cost table

For each run (`evaluation/model_comparison.py::cost_table`):

$$
\text{training hours} = \frac{\text{train\_seconds}}{3600}, \qquad
\text{evaluation s per row} = \frac{\text{eval\_seconds}}{\text{rows evaluated}},
$$

$$
\text{adapter MB} = \frac{\text{adapter file bytes}}{10^6},
\qquad
\text{training tokens/s} = \operatorname{median}(\text{tok\_s in training log}),
$$

$$
\text{accuracy per training hour} = \frac{\text{accuracy}}{\text{training hours}}.
$$

`run_info.json` also records training/evaluation minutes as `round(seconds/60, 1)`, peak memory as the maximum `Peak mem <x> GB` found in the training log (`peak_memory_gb`), and adapter parameters as the sum of tensor shapes. Evaluation time includes loading the model and refitting XGBoost, so seconds per row is high for small samples. Training tokens/s counts answer tokens only. Accuracy per training hour favours short runs.

### 10.4 Training-log curve smoothing

`visualization/runs.py::training_history` smooths the per-sample training loss with an exponentially weighted mean (`adjust=False`):

$$
s_t = \alpha x_t + (1-\alpha)s_{t-1}, \qquad \alpha = \frac{2}{\text{span}+1}, \qquad \text{span} = \max\!\left(3,\; \left\lfloor \frac{L}{40}\right\rfloor\right),
$$

where $L$ is the number of training-loss points and $s_0 = x_0$. Validation loss points ($\text{val\_loss}$) are plotted separately and are NaN on training rows.

### 10.5 Live progress tracker

`training/progress.py`:

- `WARMUP_STEPS = 10`; the first 10 steps are excluded from the rate.
- Once an anchor is set at the first update with step $\ge 10$, the measured rate is
  $$r = \frac{t_{\text{last}} - t_{\text{anchor}}}{\text{step} - \text{step}_{\text{anchor}}}\ \text{seconds/step}$$
  (or, for evaluation in row units before an anchor, $(t_{\text{now}}-t_{\text{start}})/\text{rows}$).
- $\text{fraction} = \min(1, \text{step}/\text{total})$; ETA $= r\cdot\max(0,\text{total}-\text{step})$ (blank until $r$ is known).
- The bar has width 20: filled cells $= \lfloor 20\cdot\text{fraction}\rfloor$.

### 10.6 Feature-chart clipping

Numeric feature histograms (Part B) clip values to the 1st and 99th percentiles for display: lower, upper = `values.quantile([0.01, 0.99])`, then clip with equal bounds left unchanged.

---

## 11. Inference formulas

Source: `inference/narration_layer.py`, `inference/hybrid_predictor.py`, `inference/predict.py`, `ETB_LLM_Categoriser.ipynb` Parts I–J.

### 11.1 Greedy decoding (LLM-only path)

At decoding step $t$, with greedy decoding (mlx-lm default and `generate` calls throughout the project):

$$
x_t = \arg\max_{x} P\!\left(x \mid x_{<t}, \text{prompt}\right),
$$

up to `MAX_NEW_TOKENS = 120` new tokens. Prompts use the chat template with the system prompt (containing the labelling rules) and the serialized customer record. The parsed category is accepted only if it exactly matches a taxonomy label; otherwise it is `INVALID`.

### 11.2 Hybrid and narration paths

- XGBoost decides the category: $\hat c = \arg\max_c p_c$.
- Confidence is $\max_c p_c$.
- LLM rationale fallback indicator: $\mathbf{1}[\max_c p_c < \tau]$, $\tau = 0.70$ default.
- Narration confidence bands: low if $\max_c p_c < 0.7$; moderate if $0.7 \le \max_c p_c < 0.9$; high if $\ge 0.9$.

---

## 12. How to read the 2D and 3D charts

Sources: `ETB_LoRA_Inspection.ipynb`, `visualization/plots.py`, `visualization/behaviour.py`, `visualization/report.py`. The same figures are written under each run's `reports/figures/` by `python -m visualization`.

**Shared conventions.** In the heatmaps, rows are adapted layers and columns are projections in `PROJECTION_ORDER` (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`). Numbers printed in cells are the values; colour shows the same pattern. Values are absolute norms of the scaled update (Section 7.2): base weights are 4-bit quantised, so there is no relative ‖ΔW‖/‖W₀‖ scale. Colour and axis scales are set per model, so compare patterns within a model rather than colour intensity across models. Visuals 2–3 use the best-validation adapter (the one evaluation loads); Visual 4 uses every saved checkpoint and includes the final step; Visual 6 reuses Visual 4's per-layer table and checkpoint table.

### 12.1 Visual 1 — Training progress (2D)

- **Left:** iteration on the x-axis, loss on a log y-axis. Thin light line = raw per-sample training loss; thick solid line = exponentially smoothed loss (Section 10.4); orange dots = validation loss. A fast fall that flattens near zero means the adapter learned the answer format. Validation loss rising while training loss keeps falling is a sign of overfitting.
- **Right (MLX runs):** throughput in tokens/second against iteration. A steady line means stable speed; drops can come from memory pressure or another process. PEFT histories instead plot gradient norm and learning rate.

### 12.2 Visual 2 — Adapter magnitudes (2D)

- **Left two heatmaps:** Frobenius norm of the LoRA factors, ‖A‖_F (rank × input) and ‖B‖_F (output × rank), per layer and projection. `A` stays close to its initialisation scale, so `B` is the discriminating view and shows which modules carry large factors.
- **Right histogram:** distribution of all entries of `B`, count on a log y-axis, with a red vertical line at zero. Most entries start at zero; a spread away from zero means the adapter moved.

### 12.3 Visual 3 — Effective weight update (2D)

- **Left heatmap:** ‖ΔW‖_F per layer and projection for the best-validation adapter (Section 7.2). Brighter cells = larger updates.
- **Right line chart:** mean singular value of ΔW per projection (log y-axis) against singular-value index 1…r (Section 7.3). Each update has at most r nonzero singular values. A steep drop means the change sits in a few directions; a flatter curve means it is spread across more directions.

### 12.4 Visual 4 — Checkpoint evolution (2D)

- **Left:** total Σ‖ΔW‖_F over all modules vs iteration (Section 7.6) — growth of the whole adapter.
- **Middle:** mean ‖ΔW‖_F per module vs iteration, one line per projection. Lines that keep rising late show which projections were still changing after the loss flattened.
- **Right heatmap:** mean ‖ΔW‖_F per layer (rows) across checkpoints (columns). Bright cells later in training show what was still being reshaped. The last column is the final training step, which can differ from the best-validation adapter shown in Visuals 2–3.

### 12.5 Visual 5 — Before/after behaviour (2D)

Source: `visualization/behaviour.py::compare` and `visualization/plots.py::behaviour`.

- **Left:** per-category recall bars, grey = base model with thinking off, teal = fine-tuned model. The legend gives each model's overall accuracy. The note gives `base_format_compliance`: the share of base answers that even contained `Category:`.
- **Middle:** row-normalised confusion matrix of the tuned model on the stratified sample (Section 8.2); rows are actual categories, columns predicted. Diagonal = recall; off-diagonal cells show which category is confused for which. The title gives tuned macro-F1.
- **Right:** answer mix — share of answers each source gives to each category (gold labels, base, tuned). A large gap from gold means the model over- or under-predicts a category. The sample takes up to 10 rows per category, so read it as a trend, not a precise score.

### 12.6 Visual 6 — 3D views (interactive)

Both views are written as standalone HTML as well as shown inline.

- **Surface (iteration × layer × mean ‖ΔW‖_F):** x = checkpoint iteration, y = layer, z and colour = mean ‖ΔW‖_F per layer (the right panel of Visual 4). Drag to rotate. Peaks and ridges mark layer/iteration pairs where the adapter grew fastest. A surface hides cells behind its peaks, so use Visual 4's heatmap for exact values.
- **Checkpoint path (PCA):** each checkpoint is represented by a vector with one ‖ΔW‖_F value per adapted module, standardised and compressed to three principal components (Section 7.7). Each labelled point is one checkpoint (`step`); the line connects checkpoints in training order; marker colour is iteration; axis labels give the % of variance each PC explains and the title gives the total PC1–3 variance. A path that moves, bends once and settles suggests convergence; one that keeps wandering suggests training was still searching. At least 4 distinct checkpoints are needed to draw it.

**3D caveats:** vertical and colour scales are set per model, and the PCA axes come from each model's own checkpoint vectors, so compare shapes within a model, not coordinates across the two models. Adapter norms are absolute; a large norm is not automatically a large behavioural change.

---

## 13. Quick symbol index

| Symbol | Meaning | Where |
|---|---|---|
| $W_0, \Delta W, W$ | Frozen base weight, LoRA update, adapted weight | LoRA / inspection |
| $A, B, r, \alpha, s$ | LoRA factors, rank, alpha, scale ($\alpha/r$) | LoRA / inspection |
| $\lVert A\rVert_F, \lVert B\rVert_F$ | Frobenius norms of factors (`a_norm`, `b_norm`) | `visualization/runs.py` |
| $\lVert\Delta W\rVert_F$ | Frobenius norm of the scaled update (`dw_norm`) | `visualization/runs.py` |
| $\max_{i,j}|(\Delta W)_{ij}|$ | Largest absolute update entry (`dw_max`) | `visualization/runs.py` |
| $\sigma_k(\Delta W)$ | Singular values of the update (`sv`) | `visualization/runs.py` |
| $M_{ij}$ | Row-normalised confusion matrix entry | `evaluation/plots.py` |
| $\mathrm{Accuracy}$ | Fraction of exact matches | `evaluation/*` |
| $P_c, R_c, F1_c$ | Per-category precision, recall, F1 | `evaluation/*` |
| $\mathrm{MacroF1}$ | Unweighted mean of per-category F1 | `evaluation/*` |
| $F$ | Risk flag (Early-Warning) | `labelling/rules.py` |
| $S_{6m}, U, T$ | Synthetic spend, utilisation, spend trend | `data_generation/generate_data.py` |
| $\lambda$ | Near-cutoff jitter scale (`LABEL_NOISE`) | `labelling/label_data.py` |
| $\rho$ | Class rebalancing ratio (`BALANCE_RATIO`) | `dataset_prep/build_dataset.py` |
| $p$ (McNemar) | Exact two-sided McNemar p-value | `evaluation/model_comparison.py` |
| $\Delta_m^{(r)}$ | Bootstrap replicate score difference | `evaluation/model_comparison.py` |
| $\tau$ | Hybrid fallback confidence threshold | `inference/hybrid_predictor.py` |
