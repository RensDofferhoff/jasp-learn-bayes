# Methods Card: Learn Bayes (`jasp-learn-bayes`)

> **Tier 2 Pedagogical Specification** — Unified reference for all 7 interactive Bayesian learning analyses in `jasp-learn-bayes` (`src/jasp_learn_bayes/`). Maps QML options, exact conjugate/combinatorial/geometric equations, MCMC sampling, guardrails, `@jasp.step` caching, tables, plots, and footnotes onto **`jaspBayesCore`** ([Chapter 05: Bayesian Frequency Tests](../../../../../tmp/jaspbayes-rs/docs/methods/05-frequencies.md), Section 1 `Eq. (1.1)`–`Eq. (1.4)`) and shared workflows in **`jasp-bayes`** ([`WORKFLOWS.md`](../../../../packages/jasp-bayes/docs/WORKFLOWS.md), Section 1).

- **Analysis IDs (7):** `LSbinomialestimation`, `LSbinomialtesting`, `LSbinaryclassification`, `LSgameofchance`, `LSgameofskill`, `LSBuffonsneedlesimulation`, `LSBuffonsneedlemanipulation`
- **Source:** `python/modules/jasp-learn-bayes/src/jasp_learn_bayes/{_common, binomial_common, binomial_estimation, binomial_testing, binary_classification, problem_of_points, buffons_needle}.py`
- **Core Engine & Pure-Python Math:** Unconstrained Beta-Binomial marginal log-likelihoods in `LSbinomialtesting` delegate directly to pure-Rust `jaspBayesCore` (`jaspbayes_rs.binomial_bf`, Chapter 05 Eq. `(1.1)`, `@method:freq-binomial-bf`), with BF recoding and headers via `jasp-bayes` (`WORKFLOWS.md` Section 1). All remaining pedagogical conjugate, truncated Beta, Bayes' theorem classification (including 3D Laplace-matched Student $t_4$ Independence MH), Problem of Points, and Buffon's Needle formulas are implemented directly in pure Python (`numpy` / `scipy`).
- **Reference R Implementation:** `jaspLearnBayes 0.96.5` (using `extraDistr`, `HDInterval`, `MCMCpack`, `MGLM`, `posterior`, and JAGS via `runjags` for `LSbinaryclassification`)

---

## 1. Scope & Mathematical Specifications

| Analysis ID | Pedagogical Family | Core Math / Sampling Engine | Primary Tables & Plots |
|---|---|---|---|
| `LSbinomialestimation` | Binomial parameter estimation | Conjugate / truncated Beta & Spike priors, exact Beta-Binomial prediction, exact quantile HPD | Data Summary, Estimation Summary, Sequential Updating tables, Prediction Summary/Table; Prior/Posterior, Sequential, Predictive plots |
| `LSbinomialtesting` | Binomial hypothesis testing | `jaspbayes_rs.binomial_bf` (Ch. 05 Eq. `(1.1)`) + log-space truncation mass, `logsumexp` posteriors, BMA mixtures | Data Summary, Testing Summary, Prior/Posterior Prediction tables, Sequential Table; Conditional/Joint/Marginal Prior/Posterior, Accuracy, Sequential, Predictive plots |
| `LSbinaryclassification` | Diagnostic Bayes' theorem | Exact 18-metric Bayes' theorem; Beta conjugate / rejection / Gibbs & 3D Laplace Student $t_4$ IMH | Statistics (14 or 18 metrics), Confusion Matrix, optional Priors & Posteriors; 12 diagnostic plots (ROC, TOC, PR, SDT, Icon, Area, Alluvial, Estimates, PPV/NPV) |
| `LSgameofchance` | Problem of Points (known skill) | 2-player Negative-Binomial CDF, $K$ player Negative-Multinomial sum, vectorized MC + Beta HPD | Summary Table; Player A cumulative win-rate convergence plot with 95% HPD ribbon |
| `LSgameofskill` | Problem of Points (unknown skill) | $K$ player Dirichlet-Negative-Multinomial sum, vectorized Pólya-urn MC + Beta HPD | Summary Table; Player A cumulative win-rate convergence plot with 95% HPD ribbon |
| `LSBuffonsneedlesimulation` | Buffon's Needle (simulated tosses) | Uniform 2D board geometry ($d = 5$, $l \le d$), conjugate Beta posterior, exact Jacobian map to $\pi$ | Summary Table; Needle Plot, Prior/Posterior for Cross Proportion, Implied Prior/Posterior for $\pi$ |
| `LSBuffonsneedlemanipulation` | Buffon's Needle (manual counts) | Exact conjugate Beta posterior from user $(n, k)$ + exact Jacobian map to $\pi$ | Summary Table; Prior/Posterior for Cross Proportion, Implied Prior/Posterior for $\pi$ |

---

### 1.1 Binomial Estimation & Testing (`LSbinomialestimation`, `LSbinomialtesting`)

Given $k$ successes and $f$ failures ($n = k + f$ total Bernoulli trials), each user-specified model or hypothesis $H_j$ places either a point-mass (Spike) prior at $\theta_0 \in [0, 1]$ or a (possibly truncated) Beta prior $\mathrm{Beta}(\alpha_j, \beta_j)\mathrm{T}[\ell_j, u_j]$ with $\alpha_j, \beta_j > 0$ and $0 \le \ell_j \le u_j \le 1$.

#### Conjugate & Truncated Beta Updating — Eq. `(1)`

Under likelihood $k \mid \theta \sim \mathrm{Binomial}(n, \theta)$, Spike models remain degenerate at $\theta_0$, whereas Beta models update conjugately to $\alpha_j^{\ast} = \alpha_j + k$ and $\beta_j^{\ast} = \beta_j + f$ on the same truncation interval $[\ell_j, u_j]$ (`binomial_common.py :: estimate_binomial_model`, `beta_pdf_trunc`, `beta_cdf_trunc`, `beta_ppf_trunc`):

```math
p(\theta \mid k, f, H_j) =
\begin{cases}
\delta_{\theta_0}(\theta), & \text{Spike}(\theta_0), \\[6pt]
\dfrac{f_{\mathrm{Beta}}(\theta;\, \alpha_j^*, \beta_j^*)}{M(\ell_j, u_j;\, \alpha_j^*, \beta_j^*)}\,\mathbf{1}_{[\ell_j, u_j]}(\theta), & \mathrm{Beta}(\alpha_j, \beta_j)\mathrm{T}[\ell_j, u_j],
\end{cases}
\qquad
M(\ell, u;\, a, b) = \int_{\ell}^{u} f_{\mathrm{Beta}}(t;\, a, b)\, dt.
\tag{1}
```

- **Tail-safe truncation mass (`_beta_log_mass`):** Computes $\ln M(\ell, u; a, b)$ using whichever of $F(u) - F(\ell)$ or $S(\ell) - S(u)$ ($S = 1 - F$) avoids catastrophic upper-tail cancellation, falling back to 64-point Gauss–Legendre quadrature in log-space (`logsumexp`) whenever the difference drops below $10^{-10}$ relative to the tail scale.
- **Moments, quantiles, and modes:** Unconstrained Beta mean is $a/(a+b)$; truncated mean integrates $\int_\ell^u x p(x) dx$ via `scipy.integrate.quad` (64-point Gauss–Legendre fallback). Truncated quantiles invert the CDF or survival function in closed form via `stats.beta.ppf` / `stats.beta.isf`, falling back to `scipy.optimize.brentq` (`xtol = 1e-15`). `beta_mode_trunc` returns exact scalar modes (clamped to $[\ell, u]$ for $a, b > 1$), flat interval strings `"[lo, hi]"` (e.g. `"[0, 1]"`) for $a = b = 1$, and bimodal sets `"{0, 1}"` or `"{lo, hi}"` for symmetric U-shaped $a = b < 1$.

#### Posterior Predictive Distribution — Eq. `(2)`

For $m \ge 1$ future trials ($Y_{\mathrm{new}} \in \lbrace 0, \dots, m \rbrace$, optionally rescaled to sample proportions $Y_{\mathrm{new}} / m$), the predictive PMF (`bbinom_pmf_trunc`, `predict_binomial_model`) is:

```math
P(Y_{\mathrm{new}} = y \mid k, f, H_j) =
\begin{cases}
\displaystyle\binom{m}{y}\,\theta_0^y (1 - \theta_0)^{m - y}, & \text{Spike}(\theta_0), \\[10pt]
\displaystyle\binom{m}{y}\,\frac{B(\alpha_j^* + y,\, \beta_j^* + m - y)}{B(\alpha_j^*, \beta_j^*)}, & \text{unconstrained Beta}, \\[10pt]
\displaystyle\int_{\ell_j}^{u_j} \binom{m}{y}\,\theta^y (1 - \theta)^{m - y}\, p(\theta \mid k, f, H_j)\, d\theta, & \text{truncated Beta } (\ell_j > 0 \text{ or } u_j < 1),
\end{cases}
\tag{2}
```

evaluated via `stats.binom.pmf`, `stats.betabinom.pmf`, and `scipy.integrate.quad` respectively. For unconstrained Beta-Binomial, exact mean $m \alpha^{\ast}/(\alpha^{\ast}+\beta^{\ast})$ and SD $\sqrt{m \alpha^{\ast} \beta^{\ast} (m + \alpha^{\ast} + \beta^{\ast}) / [(\alpha^{\ast}+\beta^{\ast})^2 (\alpha^{\ast}+\beta^{\ast}+1)]}$ are used; truncated models compute moments directly from the discrete PMF vector.

#### Multi-Hypothesis Marginal Likelihoods, Posterior Probabilities & Bayes Factors — Eq. `(3)`

In `LSbinomialtesting`, raw positive prior weights $w_j$ are normalized to $P(H_j) = w_j / \sum_r w_r$. When $n = 0$, every $\ln p(y \mid H_j) = 0$ and $P(H_j \mid y) = P(H_j)$. When $n > 0$ (`binomial_common.py :: test_models_marginal`), Spike models evaluate $\ln p(y \mid H_j) = \ln \mathrm{Binomial}(k; n, \theta_0)$, while Beta models dispatch the unconstrained Beta-Binomial marginal likelihood to pure-Rust **`jaspBayesCore`** (`jaspbayes_rs.binomial_bf`, [Chapter 05](../../../../../tmp/jaspbayes-rs/docs/methods/05-frequencies.md) Section 1 `Eq. (1.1)`, `@method:freq-binomial-bf`) at reference point $\theta_{\mathrm{ref}} = 0.5$ and apply the exact log-space truncation correction (parallel to Chapter 05 `Eq. (1.2)`):

```math
\begin{aligned}
\ln p(y \mid H_j) &= \underbrace{\ln \mathrm{BF}_{10}(k, n;\, 0.5, \alpha_j, \beta_j) + \ln \mathrm{Binomial}(k;\, n, 0.5)}_{\text{unconstrained Beta-Binomial via Chapter 05 Eq. (1.1)}}
  + \ln M(\ell_j, u_j;\, \alpha_j^*, \beta_j^*) - \ln M(\ell_j, u_j;\, \alpha_j, \beta_j), \\[6pt]
P(H_j \mid y) &= \frac{\exp\bigl(\ln P(H_j) + \ln p(y \mid H_j)\bigr)}{\sum_{r:\,\ln p(y \mid H_r) > -\infty} \exp\bigl(\ln P(H_r) + \ln p(y \mid H_r)\bigr)},
\qquad
\mathrm{BF}_{ij} = \exp\bigl(\ln p(y \mid H_i) - \ln p(y \mid H_j)\bigr), \\[6pt]
\mathrm{BF}_{\mathrm{incl}, j} &= \frac{P(H_j \mid y) / \bigl(1 - P(H_j \mid y)\bigr)}{P(H_j) / \bigl(1 - P(H_j)\bigr)}.
\end{aligned}
\tag{3}
```

- Hypotheses with $\ln p(y \mid H_j) = -\infty$ (e.g. a Spike at $0$ when $k > 0$) receive exact posterior probability $0$, while `BF10` / `BF01` / `LogBF10` display recoding and headers delegate to `jasp_bayes.recode_bf` and `jasp_bayes.bf_header` ([`WORKFLOWS.md`](../../../../packages/jasp-bayes/docs/WORKFLOWS.md) Section 1).
- Sequential testing (`_compute_sequential_testing_step`) evaluates Eq. `(3)` prefix-by-prefix for $t = 0, 1, \dots, N$ over ordered binary sequences (analogous to Chapter 05 `Eq. (1.4)` but generalizing from 2 models to arbitrary multi-hypothesis Spike/truncated-Beta sets).
- **Conditional, Joint, and Marginal mixtures:** `conditional` plots show $p(\theta \mid y, H_j)$ or $P(Y_{\mathrm{new}} \mid y, H_j)$ per hypothesis; `joint` scales each component by its model weight $P(H_j)$ (prior) or $P(H_j \mid y)$ (posterior); `marginal` forms the Bayesian model-averaged mixture $\sum_j W_j p(\theta \mid y, H_j)$ (merging identical spike locations) and $\sum_j W_j P(Y_{\mathrm{new}} \mid y, H_j)$.

#### Parameter & Predictive Credible, HPD & Support Intervals — Eq. `(4)`

For single Beta models (`compute_param_ci`), four interval types at mass $c \in (0, 1]$ or threshold $\mathrm{BF}_{\mathrm{crit}} > 0$ are supported:

```math
\begin{aligned}
\text{Central CI:} &\quad \bigl[F_{\mathrm{BetaT}}^{-1}((1 - c)/2),\; F_{\mathrm{BetaT}}^{-1}(1 - (1 - c)/2)\bigr], \\[4pt]
\text{Exact HPD:} &\quad \bigl\{\theta \in [\ell, u] : p(\theta \mid y) \ge \kappa_c\bigr\} \text{ with } \int_{\text{HPD}} p(\theta \mid y)\, d\theta = c, \\[4pt]
\text{Custom interval:} &\quad \text{coverage } F_{\mathrm{BetaT}}(c_{\mathrm{hi}}) - F_{\mathrm{BetaT}}(c_{\mathrm{lo}}), \\[4pt]
\text{Support interval:} &\quad \bigl\{\theta \in [\ell, u] : \frac{p(\theta \mid y)}{p(\theta)} > \mathrm{BF}_{\mathrm{crit}}\bigr\}.
\end{aligned}
\tag{4}
```

- **Exact tail-accurate HPD (`_beta_hdi_quantile`):** Solves equal-log-density endpoints in quantile coordinates via `scipy.optimize.brentq` (`xtol = 1e-300`, `rtol = 4 * eps`, up to 2,000 iterations), handling unimodal ($\max(a, b) \ge 1$) single intervals and split bimodal U-shaped intervals ($a < 1, b < 1$) with exact asymptotic log-tail expansions when $x$ underflows to $0$; falls back to `hdi_density` on a 1,000-point grid (`beta_fine_grid_for_hpd`) only when $c \ge 1$, $\max(a, b) > 10^{15}$, or truncation mass $< 10^{-8}$.
- **Discrete predictive intervals (`compute_pred_ci`, `_marginal_pred_ci`):** Central intervals evaluate `ppf((1 - c)/2 + 1e-5)` to `ppf(1 - (1 - c)/2)`; HPD uses `hdi_discrete` (allowing split segments); marginal Spike+Beta mixtures (`_marginal_param_ci`) allocate HPD mass greedily to descending point masses first before adding continuous density regions.

---

### 1.2 Binary Classification (`LSbinaryclassification`)

#### Exact Bayes' Theorem & 18 Derived Metrics — Eq. `(5)`

Given population prevalence $\pi = P(C = +)$, sensitivity $\mathrm{Se} = P(T = + \mid C = +)$, and specificity $\mathrm{Sp} = P(T = - \mid C = -)$ strictly in $(0, 1)$, `_compute_derived_metrics` computes all 18 classification quantities vectorially (exact scalars in `pointEstimates` mode; applied draw-by-draw to posterior chains in `uncertainEstimates` and `data` modes):

```math
\begin{aligned}
\mathrm{TP} &= \pi\,\mathrm{Se}, &
\mathrm{FP} &= (1 - \pi)(1 - \mathrm{Sp}), &
\mathrm{TN} &= (1 - \pi)\,\mathrm{Sp}, &
\mathrm{FN} &= \pi(1 - \mathrm{Se}), \\[4pt]
\mathrm{PPV} &= \frac{\mathrm{TP}}{\mathrm{TP} + \mathrm{FP}}, &
\mathrm{NPV} &= \frac{\mathrm{TN}}{\mathrm{TN} + \mathrm{FN}}, &
\mathrm{FDR} &= 1 - \mathrm{PPV}, &
\mathrm{FOR} &= 1 - \mathrm{NPV}, \\[4pt]
\mathrm{FPR} &= 1 - \mathrm{Sp}, &
\mathrm{FNR} &= 1 - \mathrm{Se}, &
\mathrm{Acc} &= \mathrm{TP} + \mathrm{TN}, &
\mathrm{Odds}_{\mathrm{pre}} &= \frac{\pi}{1 - \pi}, \\[4pt]
\mathrm{LR}_+ &= \frac{\mathrm{Se}}{1 - \mathrm{Sp}}, &
\mathrm{LR}_- &= \frac{1 - \mathrm{Se}}{\mathrm{Sp}}, &
F_1 &= \frac{2}{\mathrm{Se}^{-1} + \mathrm{PPV}^{-1}}.
\end{aligned}
\tag{5}
```

#### Hierarchical Beta Model, Unclassified Tests & Order Constraint — Eq. `(6)`

In `uncertainEstimates` mode (user counts $\mathrm{tp}, \mathrm{fp}, \mathrm{fn}, \mathrm{tn} \ge 0$) and `data` mode (continuous marker $m_i$ dichotomized as $T_i = \mathbf{1}[m_i \ge \tau]$ against a binary condition variable), independent priors $\pi \sim \mathrm{Beta}(a_{\pi 0}, b_{\pi 0})$, $\mathrm{Se} \sim \mathrm{Beta}(a_{\mathrm{se}0}, b_{\mathrm{se}0})$, and $\mathrm{Sp} \sim \mathrm{Beta}(a_{\mathrm{sp}0}, b_{\mathrm{sp}0})$ (all strictly positive) update with classified counts and optional unclassified test outcomes $(T_+, T_-)$ (Winkler & Smith likelihood, with marginal positive-test rate $\theta = \pi \mathrm{Se} + (1 - \pi)(1 - \mathrm{Sp})$):

```math
\begin{aligned}
p(\pi, \mathrm{Se}, \mathrm{Sp} \mid \text{data}) &\propto
\pi^{a_\pi - 1}(1 - \pi)^{b_\pi - 1}\;
\mathrm{Se}^{a_{\mathrm{se}} - 1}(1 - \mathrm{Se})^{b_{\mathrm{se}} - 1}\;
\mathrm{Sp}^{a_{\mathrm{sp}} - 1}(1 - \mathrm{Sp})^{b_{\mathrm{sp}} - 1} \\
&\quad \times \theta^{T_+}(1 - \theta)^{T_-}\;
\mathbf{1}\bigl[\neg\text{orderConstraint} \;\lor\; (\mathrm{Se} \ge 1 - \mathrm{Sp})\bigr],
\end{aligned}
\tag{6}
```

where $a_\pi = a_{\pi 0} + (\mathrm{tp} + \mathrm{fn}) \mathbf{1}[\text{updatePrevalence}]$, $b_\pi = b_{\pi 0} + (\mathrm{tn} + \mathrm{fp}) \mathbf{1}[\text{updatePrevalence}]$, $a_{\mathrm{se}} = a_{\mathrm{se}0} + \mathrm{tp}$, $b_{\mathrm{se}} = b_{\mathrm{se}0} + \mathrm{fn}$, $a_{\mathrm{sp}} = a_{\mathrm{sp}0} + \mathrm{tn}$, and $b_{\mathrm{sp}} = b_{\mathrm{sp}0} + \mathrm{fp}$.

#### Pure-Python Exact & 3D Laplace Student $t_4$ IMH Samplers — Eq. `(7)`

`_draw_posterior_samples_impl` avoids external JAGS completely by dispatching across three exact/MCMC regimes:
1. **Conjugate regime ($T_+ = T_- = 0$):**
   - `orderConstraint = False`: exact i.i.d. draws $\pi \sim \mathrm{Beta}(a_\pi, b_\pi)$, $\mathrm{Se} \sim \mathrm{Beta}(a_{\mathrm{se}}, b_{\mathrm{se}})$, $\mathrm{Sp} \sim \mathrm{Beta}(a_{\mathrm{sp}}, b_{\mathrm{sp}})$.
   - `orderConstraint = True`: estimates unconstrained acceptance $\hat{p}_{\mathrm{acc}} = P(\mathrm{Se} \ge 1 - \mathrm{Sp})$ from 2,000 probe draws. If $\hat{p}_{\mathrm{acc}} \ge 0.15$, runs exact vectorized i.i.d. rejection sampling; if $\hat{p}_{\mathrm{acc}} < 0.15$, runs an exact truncated-Beta Gibbs sampler alternating $\mathrm{Se} \mid \mathrm{Sp} \sim \mathrm{Beta}(a_{\mathrm{se}}, b_{\mathrm{se}})\mathrm{T}[1 - \mathrm{Sp}, 1]$ and $\mathrm{Sp} \mid \mathrm{Se} \sim \mathrm{Beta}(a_{\mathrm{sp}}, b_{\mathrm{sp}})\mathrm{T}[1 - \mathrm{Se}, 1]$ via inverse-CDF draws.
2. **Unclassified-test regime ($T_+ + T_- > 0$):** Re-parameterizes the posterior onto $\mathbb{R}^3$ via an orthogonalized diffeomorphism $(y_1, y_2, y_3) \mapsto (u_1, u_2, u_3) = (\sigma(y_1), \sigma(y_2), \sigma(y_3))$ ($\sigma(y) = (1 + e^{-y})^{-1}$, clipped to $y \in [-35, 35]$) so the sharp likelihood ridge $\theta = \pi \mathrm{Se} + (1-\pi)(1-\mathrm{Sp})$ aligns with coordinate $u_1$ (`_y_to_x_and_logjac`):

```math
\begin{aligned}
\text{Branch } + \ (\mathrm{Se} + \mathrm{Sp} > 1): &\quad
\theta = u_1,\quad
\mathrm{Se} = \theta + (1 - \theta) u_2,\quad
\mathrm{Sp} = (1 - \theta) + \theta u_3,\quad
\pi = \frac{\theta u_3}{(1 - \theta) u_2 + \theta u_3}, \\[6pt]
\text{Branch } - \ (\mathrm{Se} + \mathrm{Sp} < 1): &\quad
\tilde{\theta} = u_1,\quad
\theta = 1 - \tilde{\theta},\quad
\mathrm{Se} = (1 - \tilde{\theta})(1 - u_2),\quad
\mathrm{Sp} = \tilde{\theta}(1 - u_3),\quad
\pi = \frac{\tilde{\theta} u_3}{(1 - \tilde{\theta}) u_2 + \tilde{\theta} u_3}, \\[6pt]
\ln \lvert J(y) \rvert &= 2\ln u_1 + 2\ln(1 - u_1) + \ln\!\bigl(u_2(1 - u_2)\bigr) + \ln\!\bigl(u_3(1 - u_3)\bigr) - \ln\!\bigl((1 - u_1)u_2 + u_1 u_3\bigr).
\end{aligned}
\tag{7}
```

   BFGS finds the mode $\hat{\mu}_c$ and finite-difference Hessian ($\varepsilon = 10^{-4}$, eigenvalues clipped to $[10^{-3}, 10^6]$, covariance $\Sigma_c = 1.15 H_c^{-1}$) for Branch $+$ (and disjoint Branch $-$ when `orderConstraint = False`, weighted by Laplace evidence $\ln \hat{Z}_c = -f(\hat{\mu}_c) + \frac{3}{2}\ln(2\pi) + \frac{1}{2}\ln\lvert\Sigma_c\rvert$). Proposals draw from a 3D multivariate Student $t_4(\hat{\mu}_c, \Sigma_c)$ mixture in a vectorized Independence Metropolis–Hastings (IMH) sweep across `chains` chains of length `burnin + samples * thinning`. If total IMH acceptance drops below 5%, an automatic logit-space componentwise random-walk MH fallback (`step_sd = 0.2`) runs instead.
3. **Convergence diagnostics (`_common.py :: rank_rhat_and_ess`):** Summarizes every derived metric with Vehtari et al. (2021) split rank-normalized $\hat{R}$ ($\max(\hat{R}_{\mathrm{bulk}}, \hat{R}_{\mathrm{tail}})$ using Blom inverse-normal scores $(r - 0.375)/(S + 0.25)$) and FFT Geyer initial-positive-sequence bulk ESS.

#### Parametric Signal-Detection Curves — Eq. `(8)`

When plotting Signal Detection, ROC, TOC, PR, Test Characteristics, or PPV/NPV by threshold in `pointEstimates` or `uncertainEstimates` mode (`_varying_threshold_parametric`, `_plot_signal_detection`), the negative condition marker is normalized to $\mathcal{N}(0, 1)$ and the positive condition marker to $\mathcal{N}(\mu_+, 1)$:

```math
\tau_0 = \Phi^{-1}(\mathrm{Sp}), \qquad
\mu_+ = \tau_0 + \Phi^{-1}(\mathrm{Se}), \qquad
\mathrm{Se}(\tau) = 1 - \Phi(\tau - \mu_+), \qquad
\mathrm{Sp}(\tau) = \Phi(\tau),
\tag{8}
```

sweeping $\tau$ over a 101-point grid from $\Phi^{-1}(0.01)$ to $\Phi^{-1}(0.99) + \mu_+$ (propagated across all MCMC draws in `uncertainEstimates` mode). In `data` mode, empirical threshold sweeps re-run the posterior sampler (`_compute_varying_threshold_draws_step`) at every unique marker value (if $N < 50$) or 51 marker quantiles plus the user threshold $\tau$ (if $N \ge 50$).

---

### 1.3 Problem of Points (`LSgameofchance`, `LSgameofskill`)

Consider $K \in \lbrace 2, \dots, 9 \rbrace$ players labeled $A, B, \dots$, where player $i$ currently holds $x_i \in \mathbb{Z}_{\ge 0}$ points and the first player to reach $T \ge 1$ points ($x_i < T$ for all $i$) wins the game. Let $k_i = T - x_i \ge 1$ denote the remaining points needed by player $i$.

#### Game of Chance: Negative-Binomial / Negative-Multinomial — Eq. `(9)`

Each player has a fixed non-negative single-point weight $w_i$ normalized to $p_i = w_i / \sum_{j=1}^K w_j$ ($\sum_j w_j > 0$). Player $i$ wins iff they accumulate $k_i$ additional points before any opponent $j \neq i$ reaches $k_j$ additional points (`_compute_chance_analytical`):

```math
P(\text{Player } i \text{ wins}) =
\begin{cases}
\displaystyle F_{\mathrm{NBin}}(k_2 - 1;\, k_1, p_1), & K = 2,\ i = 1 \ (\text{and } 1 - P_1 \text{ for } i = 2), \\[10pt]
\displaystyle \sum_{\substack{0 \le y_j < k_j \\ j \neq i,\, p_j > 0}}
\exp\!\left[
\ln\Gamma\!\left(k_i + \sum_{j \neq i} y_j\right)
- \ln\Gamma(k_i)
- \sum_{j \neq i} \ln\Gamma(y_j + 1)
+ k_i \ln p_i
+ \sum_{j \neq i} y_j \ln p_j
\right], & K \ge 3,
\end{cases}
\tag{9}
```

with $P(\text{Player } i \text{ wins}) = 0$ if $p_i = 0$ and $1$ if all opponents have $p_j = 0$.

#### Game of Skill: Dirichlet-Negative-Multinomial & Pólya Urn — Eq. `(10)`

Unknown player point probabilities follow a conjugate prior $\theta \sim \mathrm{Dirichlet}(\alpha_1, \dots, \alpha_K)$ ($\alpha_j \ge 0$, $\sum_j (\alpha_j + x_j) > 0$), updating from the observed score vector $x$ to posterior $\theta \mid x \sim \mathrm{Dirichlet}(a_1, \dots, a_K)$ with $a_j = \alpha_j + x_j$ and $a_\bullet = \sum_{j : a_j > 0} a_j$. Integrating Eq. `(9)` over $\theta \mid x$ yields the exact Dirichlet-Negative-Multinomial win probability (`_compute_skill_analytical`), and equivalently the predictive Pólya-urn point transition probability (`_simulate_skill_games`) given running score $r = (r_1, \dots, r_K)$:

```math
\begin{aligned}
P(\text{Player } i \text{ wins} \mid x, \alpha) &=
\sum_{\substack{0 \le y_j < k_j \\ j \neq i,\, a_j > 0}}
\frac{\Gamma\!\left(k_i + \sum_{j \neq i} y_j\right)}{\Gamma(k_i)\prod_{j \neq i} \Gamma(y_j + 1)}
\cdot
\frac{\Gamma(a_\bullet)}{\prod_{j:\, a_j > 0} \Gamma(a_j)}
\cdot
\frac{\Gamma(k_i + a_i)\prod_{j \neq i} \Gamma(y_j + a_j)}{\Gamma\!\left(k_i + \sum_{j \neq i} y_j + a_\bullet\right)}, \\[8pt]
P(\text{next point to } i \mid r, \alpha) &= \frac{r_i + \alpha_i}{\sum_{j=1}^K (r_j + \alpha_j)}.
\end{aligned}
\tag{10}
```

All $K \ge 3$ terms in Eq. `(9)` and all terms in Eq. `(10)` are evaluated in log-space via `scipy.special.gammaln` in 50,000-state NumPy chunks.

#### Monte Carlo Simulation & Cumulative Beta-Marginal 95% HPD — Eq. `(11)`

Both analyses simulate $N_{\mathrm{sim}} \ge 100$ games simultaneously in vectorized NumPy (`_simulate_chance_games`, `_simulate_skill_games`), recording simulated win proportions $\hat{p}_{i,\mathrm{sim}} = w_i(N_{\mathrm{sim}}) / N_{\mathrm{sim}}$ and Player A's cumulative trajectory $\hat{p}_{A,g} = w_A(g) / g$ for $g = 1, \dots, N_{\mathrm{sim}}$. Under a uniform $\mathrm{Dirichlet}(1, \dots, 1)$ prior over the $K$ game-winner probabilities, the marginal posterior of Player A's win probability after $g$ simulated games is exact Beta (`_compute_cumulative_hpd`):

```math
p_A \mid w_A(g), g \sim \mathrm{Beta}\!\bigl(w_A(g) + 1,\; (g - w_A(g)) + \max(K - 1, 1)\bigr),
\tag{11}
```

from which 1,000 draws per game $g$ (`seed + 101`) yield the empirical shortest (Chen–Shao) 95% HPD interval (`_common.py :: hdi_samples`).

---

### 1.4 Buffon's Needle (`LSBuffonsneedlesimulation`, `LSBuffonsneedlemanipulation`)

#### Short-Needle Geometry & Finite-Board Simulation — Eq. `(12)`

Parallel horizontal lines are spaced at fixed distance $d = 5$ (`_LINE_DISTANCE = 5.0`), and the user sets the integer percentage $L \in [1, 100]$ (`lengthToDistanceProportion`, default `80`), yielding needle length $l = (L / 100) d \le d$. Because $L \le 100$ strictly enforces the short/equal needle regime ($0 < l \le d$), each toss crosses at most one line with exact geometric probability:

```math
p = \frac{2l}{\pi d},
\qquad\Longleftrightarrow\qquad
\pi = \frac{2l}{p d} \quad \bigl(0 < l \le d\bigr).
\tag{12}
```

*(The general long-needle formula $p = \frac{2l}{\pi d} - \frac{2}{\pi}\bigl[\sqrt{(l/d)^2 - 1} + \arcsin(d/l)\bigr] + 1$ for $l > d$ is never entered because the QML and Pydantic bounds enforce $1 \le L \le 100$.)*

In `LSBuffonsneedlesimulation` (`_simulate_needles_step`), $n$ needle midpoints $(m_{x,i}, m_{y,i}) \sim \mathrm{Uniform}(-10, 10)^2$ and orientations $\alpha_i \sim \mathrm{Uniform}(0, \pi)$ define endpoints $(x_{s,i}, y_{s,i})$ and $(x_{e,i}, y_{e,i}) = (m_{x,i} \pm \frac{l}{2}\cos\alpha_i, m_{y,i} \pm \frac{l}{2}\sin\alpha_i)$ tested against the five lines $y_0 \in \lbrace -10, -5, 0, 5, 10 \rbrace$ via $(y_{e,i} - y_0)(y_{s,i} - y_0) < 0$. Because the three interior lines ($-5, 0, 5$) have full two-sided crossing zones and the two boundary lines ($\pm 10$) each contribute one interior half-zone over board height $20 = 4d$, the effective crossing probability on this finite board equals Eq. `(12)` identically.

#### Conjugate Beta Posterior & Exact Change of Variables to $\pi$ — Eq. `(13)`

Placing prior $p \sim \mathrm{Beta}(\alpha_0, \beta_0)$ ($\alpha_0, \beta_0 \ge 0$, default $\alpha_0 = \beta_0 = 1$) and observing $k$ crossings in $n$ tosses produces the conjugate posterior $p \mid k, n \sim \mathrm{Beta}(\alpha^{\ast}, \beta^{\ast})$ with $\alpha^{\ast} = \alpha_0 + k$ and $\beta^{\ast} = \beta_0 + n - k$. Applying the strictly decreasing bijection $x = 2l / (p d)$ with inverse $p(x) = 2l / (x d)$ and Jacobian $\lvert dp / dx \rvert = 2l / (x^2 d)$ yields the exact implied density, MLE, order-reversed quantiles, and highlighted interval mass (`_compute_buffon_summary`, `_plot_pi_dist`):

```math
\begin{aligned}
f_{\pi}(x \mid k, n) &= \frac{2l}{x^2 d}\, f_{\mathrm{Beta}}\!\left(\frac{2l}{x d};\, \alpha^*, \beta^*\right)
\quad \left(x \ge \frac{2l}{d}\right),
\qquad
\hat{\pi}_{\mathrm{MLE}} = \frac{2nl}{kd}, \\[6pt]
\pi_{0.5} &= \frac{2l}{d\, q_{0.5}}, \qquad
\bigl[\pi_L, \pi_U\bigr] = \left[\frac{2l}{d\, q_{1 - \gamma/2}},\; \frac{2l}{d\, q_{\gamma/2}}\right], \\[6pt]
P(a \le \pi \le b \mid k, n) &= F_{\mathrm{Beta}}\!\left(\min\!\left(1, \frac{2l}{a d}\right);\, \alpha^*, \beta^*\right)
  - F_{\mathrm{Beta}}\!\left(\min\!\left(1, \frac{2l}{b d}\right);\, \alpha^*, \beta^*\right),
\end{aligned}
\tag{13}
```

where $\gamma = 1 - \text{ciLevel}$ and $q_u = F_{\mathrm{Beta}}^{-1}(u; \alpha^{\ast}, \beta^{\ast})$ is evaluated via `stats.beta.isf` (`isf(gamma/2)`, `isf(0.5)`, `isf(1 - gamma/2)`). Boundary cases: $k = 0 \implies \hat{\pi}_{\mathrm{MLE}} = +\infty$; $\alpha^{\ast} \le 0 \implies \pi_{0.5} = \pi_L = \pi_U = +\infty$ and mass $= 0$; $\beta^{\ast} \le 0 \implies$ point mass at $2l/d$ (mass $= 1$ iff $a \le 2l/d \le b$).

---

## 2. QML Option Mapping & Defaults

All Pydantic option models bind QML camelCase keys via `populate_by_name=True, extra="ignore"`, unwrap `{value, types}` envelopes (`unwrap_qml`), evaluate arithmetic formula strings (`jasp.parse_formula_num`), and normalize `CIField` values in $(1, 100]$ by dividing by $100$ (`normalize_ci_level`).

### 2.1 `LSbinomialestimation` & `LSbinomialtesting`

| UI / QML Option | Python Field | Default | Mathematical Role & Dispatch |
|---|---|---|---|
| `dataInputType` | `data_input_type` | `"counts"` *(QML `"variable"` if data loaded)* | `"counts"`, `"sequence"`, or `"variable"` (auto-switches to `"variable"` if `dataVariableSelected` is set and `dataInputType` omitted). |
| `dataCountsSuccesses`, `dataCountsFailures` | `data_counts_{successes,failures}` | `0`, `0` | Direct $(k, f)$ counts ($\ge 0$); disables Sequential Analysis section. |
| `dataSequenceSequenceOfObservations`, `dataSequence{Successes,Failures}` | `data_sequence_*` | `""`, `[]`, `[]` | Ordered tokens split on `,`, `;`, or newline mapped to binary $y_1, \dots, y_N$. |
| `dataVariableSelected`, `dataVariable{Successes,Failures}`, `dataSummary` | `data_variable_*`, `data_summary` | `""`, `[]`, `[]`, `True` | Nominal dataset column + level assignments; emits `Data Summary` table when `dataSummary = True` and mode $\neq$ `"counts"`. |
| `models` (`name`, `type`, `betaPriorAlpha`, `betaPriorBeta`, `spikePoint`, `truncationLower`, `truncationUpper`, `priorWeight`) | `models` (`list[BinomialModelSpec]`) | `[]` (per row: `"beta"`, `"1"`, `"1"`, `"0.5"`, `"0"`, `"1"`, `"1"`) | Prior model/hypothesis list (`evaluate_models`). `priorWeight` is normalized to $\sum P(H_j) = 1$ in `LSbinomialtesting`. |
| `priorAndPosteriorPointEstimate` *(Estimation)* | `prior_and_posterior_point_estimate` | `"mean"` | `"mean"`, `"median"`, or `"mode"` shown in `Estimation Summary`. |
| `priorDistributionPlot*`, `posteriorDistributionPlot*`, `priorAndPosteriorDistributionPlot*` *(Testing)* | `prior_distribution_plot*`, `posterior_distribution_plot*`, `prior_and_posterior_distribution_plot*` | `False`, `"overlying"` / `"conditional"`, CI `"central"` at `0.95`, custom `[0.25, 0.75]`, BF `"1"` | Estimation supports `"overlying"`, `"stacked"`, `"individual"` (plus `posteriorDistributionPloPriorDistribution` overlay and observed proportion); Testing supports `"conditional"`, `"joint"` (`"overlying"`/`"stacked"`), `"marginal"` with Eq. `(4)` intervals. |
| `priorPredictivePerformance*` *(Testing)* | `prior_predictive_performance_*` | `False`, `"conditional"`, BF `"vs"`, `"BF10"` | Prior predictive PMF plots/table, Predictive Accuracy bar plot (`"conditional"`, `"joint"`, `"marginal"`), and Testing Summary BF comparison (`"vs"`, `"inclusion"`, `"best"`) & scale (`"BF10"`, `"BF01"`, `"LogBF10"`). |
| `sequentialAnalysis*` | `sequential_analysis_*` | `False`, `"mean"` / `"conditional"`, CI `"central"` `0.95`, interval `[0.25, 0.75]`, BF `"inclusion"` | Ordered-data prefix updating: Estimation emits point-estimate + CI trajectories, interval probability curves/stacks, stacked posteriors, and updating tables; Testing emits conditional/joint/normalized probabilities or sequential BFs (`"inclusion"`, `"best"`, `"vs"`). |
| `posteriorPrediction*` | `posterior_prediction_*` | $m = 10$, tables/plots `False`, `"mean"`, `"overlying"` / `"conditional"`, `asSampleProportion = False` | Eq. `(2)` future-trial summary table, discrete PMF plots (counts or proportions), discrete CIs (`"central"`, `"HPD"`, `"custom"` `[0, 1]`), and full PMF table. |
| `introductoryText`, `colorPalette` | `introductory_text`, `color_palette` | `False`, `"colorblind"` | Optional introductory text block; palette token accepted for QML parity (Vega-Lite plots stay theme-free). |

### 2.2 `LSbinaryclassification`

| UI / QML Option | Python Field | Default | Mathematical Role & Dispatch |
|---|---|---|---|
| `inputType` | `input_type` | `"pointEstimates"` | `"pointEstimates"` (Eq. `(5)`), `"uncertainEstimates"` (Eq. `(6)` from counts), or `"data"` (marker $\ge \tau$ vs. binary condition). |
| `prevalence`, `sensitivity`, `specificity` | `prevalence`, `sensitivity`, `specificity` | `"0.1"`, `"0.8"`, `"0.8"` | Formula fields strictly in $(0, 1)$ for `pointEstimates` mode. |
| `prior{Prevalence,Sensitivity,Specificity}{Alpha,Beta}` | `prior_*_{alpha,beta}` | `(1, 9)`, `(8, 2)`, `(8, 2)` | Strictly positive Beta prior parameters (`> 0`) for `uncertainEstimates` and `data` modes. |
| `marker`, `labels`, `threshold` | `marker`, `labels`, `threshold` | `""`, `""`, `"0"` | Scale marker, binary condition column, and numeric cutoff $\tau$ (`test_pos = marker >= threshold`) in `data` mode. |
| `truePositive`, `falsePositive`, `falseNegative`, `trueNegative` | `true_positive`, `false_positive`, `false_negative`, `true_negative` | `0`, `0`, `0`, `0` | Observed classified contingency counts ($\ge 0$) in `uncertainEstimates` mode. |
| `positiveTests`, `negativeTests`, `updatePrevalence`, `orderConstraint` | `positive_tests`, `negative_tests`, `update_prevalence`, `order_constraint` | `0`, `0`, `True`, `True` | Unclassified test counts ($T_+, T_- \ge 0$, triggers Eq. `(7)` IMH when $> 0$), prevalence updating switch, and $\mathrm{Se} \ge 1 - \mathrm{Sp}$ constraint. |
| `statistics`, `statisticsAdditional`, `confusionMatrix*`, `priorPosterior` | `statistics*`, `confusion_matrix*`, `prior_posterior` | `True`, `False`, `False` (`"text"`, addInfo `True`), `False` | Controls 14- vs. 18-row Statistics table, Confusion Matrix (`"text"`, `"number"`, `"both"`), and hidden Priors & Posteriors table. |
| Plot toggles (12 plots + realizations & estimates subsets) | `probability_positive_plot*`, `icon_plot`, `area_plot`, `alluvial_plot`, `signal_detection_plot`, `roc_plot*`, `toc_plot`, `pr_plot*`, `test_characteristics_plot`, `ppv_npv_plot`, `predictive_values_by_prevalence`, `estimates_plot*`, `plot_estimates_type` | All `False`; realizations `100`; estimates defaults `Prevalence/Sensitivity/Specificity = True`, `"interval"` | Generates up to 12 diagnostic Vega-Lite plots (Eq. `(8)` parametric curves or empirical threshold sweep in `data` mode). |
| `computeResults`, `ci`, `ciLevel`, `setSeed`, `seed` | `compute_results`, `ci`, `ci_level`, `set_seed`, `seed` | `True`, `True`, `0.95`, `False`, `1` | Execution gate, equal-tailed credible interval toggle/level, and RNG seeding (`eff_seed = seed` if `setSeed` else `1`). |
| `samples`, `burnin`, `thinning`, `chains`; `varyingThreshold{Samples,Burnin,Thinning,Chains}` | `samples`, `burnin`, `thinning`, `chains`; `varying_threshold_*` | `10000`, `500`, `1`, `4`; `1000`, `500`, `1`, `2` | Main-model MCMC controls (`samples >= 10`, `1 <= chains <= 50`) and `data`-mode threshold-sweep controls (`1 <= chains <= 10`). |
| `color{TruePositive,FalseNegative,FalsePositive,TrueNegative}`, `introductoryText` | `color_*`, `introductory_text` | `"darkgreen"`, `"red"`, `"darkorange"`, `"steelblue"`, `False` | Validated CSS3/X11/hex colors (`is_valid_color`) applied across outcome-colored plots; optional intro text. |

### 2.3 `LSgameofchance` & `LSgameofskill`

| UI / QML Option | Python Field | Default | Mathematical Role & Dispatch |
|---|---|---|---|
| `players` | `players` | `[[1.0, 0.0], [1.0, 0.0]]` | Per-player `[weight_or_prior, points_gained]` pairs (`2 <= K <= 9`, labeled `A`..`I`). Row 0 is point probability weight (`LSgameofchance`) or Dirichlet prior skill $\alpha_i$ (`LSgameofskill`). |
| `pointsToWin` | `points_to_win` | `2` | Target score $T \ge 1$; must strictly exceed every player's current points. |
| `numberOfSimulatedGames` | `number_of_simulated_games` | `500` | Simulated games $N_{\mathrm{sim}} \ge 100$ for Monte Carlo estimation & convergence plot. |
| `ci` | `ci` | `True` | Displays Player A's cumulative 95% HPD band (Eq. `(11)`). |
| `seed` | `seed` | `1` | Deterministic RNG seed (not exposed in QML; fixed to `1` in CAS). |

### 2.4 `LSBuffonsneedlesimulation` & `LSBuffonsneedlemanipulation`

| UI / QML Option | Python Field | Default | Mathematical Role & Dispatch |
|---|---|---|---|
| `lengthToDistanceProportion` | `length_to_distance_proportion` | `80` | Integer percentage $L \in [1, 100]$ setting $l = (L/100) \cdot 5 \le d$ (Eq. `(12)`). |
| `numberOfThrows` | `number_of_throws` | `100` | Number of needle tosses $n \ge 1$. |
| `numberOfCrosses` *(Manipulation only)* | `number_of_crosses` | `50` | Observed crossing count $k \in [0, n]$ (validated `0 <= crosses <= n_throws`). |
| `priorAlpha`, `priorBeta` | `prior_alpha`, `prior_beta` | `1.0`, `1.0` | Conjugate Beta prior parameters $\alpha_0, \beta_0 \ge 0$ on crossing proportion $p$ (Eq. `(13)`). |
| `ciLevel` | `ci_level` | `0.95` *(QML `95`)* | Equal-tailed credible interval level $(0, 1]$ for `Summary Table` and plot CI bars. |
| `needlePlot`, `needlePlotCrossingNeedlesColored` *(Simulation only)* | `needle_plot`, `needle_plot_crossing_needles_colored` | `True`, `False` | Renders 2D board (`[-15, 15]^2`) with 5 parallel lines and simulated needles; accepts upstream alias `showNeedlePlot`. |
| `priorPosteriorProportion*`, `priorPosteriorPi*` | `prior_posterior_proportion*`, `prior_posterior_pi*` | Prop `False`, $\pi$ `True`; CI & Legend `False` | Prior/posterior density curves, equal-tailed CI rules, and legends for $p$ and implied $\pi$. |
| `highlight`, `min`, `max` | `highlight`, `min_val`, `max_val` | `False`, `3.0`, `3.2` | Shades $[a, b]$ under implied posterior for $\pi$; `[min, max]` always controls `Interval Mass` in `Summary Table`. |
| `seed` *(Simulation only)* | `seed` | `1` | Deterministic RNG seed for needle toss simulation (not exposed in QML). |

---

## 3. Data Preprocessing, Input Guardrails & `@jasp.step` Caching

### Input Preprocessing & Guardrails

1. **Formula & CI parsing (`_common.py`):** QML `FormulaField` inputs parse safely via `jasp.parse_formula_num`; `format_fraction_input` preserves decimals for numeric literals and rationalizes symbolic inputs (denominator $\le 10{,}000$) in table labels (e.g. `beta(1/2, 1/2)`). `series_to_numeric` and `series_to_factor_labels` defensively coerce Polars numeric, Boolean, Enum, Categorical, and String columns while treating empty/`"na"`/`"nan"` strings as `None`.
2. **Binomial data & model validation (`binomial_common.py`):**
   - Column reads select only `[dataVariableSelected]` via `data.select(...)` (D11-safe; no raw tokens are emitted into labels or node IDs, and plot IDs sanitize via `clean_id`).
   - `_clean_binary_labels` handles asymmetric assignments: if only successes are listed, all other non-null items map to `0`; if only failures are listed, all others map to `1`; if both are listed, unassigned levels are dropped.
   - Empty `models` emits an info callout (`empty_models`) and returns early. Duplicate model/hypothesis names, $\alpha \le 0$, $\beta \le 0$, `priorWeight <= 0`, $\theta_0 \notin [0, 1]$, or invalid truncation bounds raise `ValueError`.
   - In `LSbinomialtesting`: raises `ValueError` if **all** hypotheses yield $-\infty$ log-likelihood; raises `ValueError` on joint/marginal posterior plots if all posterior model probabilities are undefined or zero; emits a warning callout (`sequentialAnalysisPredictivePerformanceWarning`: *"At least 2 hypotheses need to be specified."*) instead of `NaN` rows when sequential BF is requested with $< 2$ hypotheses.
3. **Binary classification validation (`binary_classification.py`):**
   - Validates all 6 Beta prior parameters $> 0$ (even in `pointEstimates` mode, matching `jaspLearnBayes` `.bcParseOptions` precedence) and validates all 4 outcome colors via `is_valid_color` (CSS3/X11 named colors, `gray0`–`gray100`, or `#RGB`/`#RGBA`/`#RRGGBB`/`#RRGGBBAA`).
   - When `computeResults = False` or `data` mode lacks `marker`/`labels`/rows, emits an info callout (`ready_hint`).
   - In `pointEstimates` mode, requires $\pi, \mathrm{Se}, \mathrm{Sp} \in (0, 1)$ strictly.
   - In `data` mode, selects only `[marker, labels]`, filters finite marker + non-null label rows, sorts the distinct string labels lexicographically (`raw_levels = sorted(...)`), assigns `raw_levels[0]` as negative and `raw_levels[1]` as positive, and enforces **exactly 2 levels**, $\ge 1$ observation per level, and $\bar{m}_{\mathrm{pos}} \ge \bar{m}_{\mathrm{neg}}$ (otherwise raising `ValueError`).
4. **Problem of Points & Buffon guardrails (`problem_of_points.py`, `buffons_needle.py`):**
   - Problem of Points enforces $2 \le K \le 9$, $T \ge 1$, finite non-negative weights/priors/points, positive total weight (`LSgameofchance`) or positive total $\sum(\alpha_i + x_i)$ (`LSgameofskill`), no player already at $\ge T$ points, and an overridable soft limit `jasp.check_limit("combinations", total_states, 2_000_000)` on exact $K \ge 3$ state-space summation.
   - Buffon's Needle enforces $1 \le L \le 100$, $n \ge 1$, $0 \le k \le n$, and $\alpha_0, \beta_0 \ge 0$.

### `@jasp.step` Caching Boundaries

| Cached Step Function | Analysis | Cache Policy | Cached Payload & Invalidation Boundary |
|---|---|---|---|
| `_compute_estimation_summary_step` | `LSbinomialestimation` | `cache="auto"` | Prior & posterior summaries for all models; strips UI model `name` from `models_dump` so renaming models hits CAS. |
| `_compute_sequential_estimation_step` | `LSbinomialestimation` | `cache="auto"` | Prefix point estimates, CIs, and custom interval coverages across $0 \dots N$ (name-stripped `models_dump`). |
| `_compute_testing_step` | `LSbinomialtesting` | `cache="auto"` | `jaspbayes_rs.binomial_bf` log marginal likelihoods & posterior model probabilities (name-stripped `models_dump`); changing BF comparison/type or plot toggles reuses cached evidences. |
| `_compute_sequential_testing_step` | `LSbinomialtesting` | `cache="auto"` | Prefix marginal likelihoods & posteriors across $0 \dots N$; switching BF comparison/type (`vs`/`best`/`inclusion`) or display scale hits CAS. |
| `_draw_posterior_samples_step` | `LSbinaryclassification` | `cache="always"` | `(chains, samples)` arrays for `prevalence`, `sensitivity`, `specificity`. **Invoked only when `setSeed = True`**; when `setSeed = False`, runs `_draw_posterior_samples_impl` uncached (still using `eff_seed = 1`). |
| `_compute_varying_threshold_draws_step` | `LSbinaryclassification` | `cache="always"` | Full `data`-mode threshold-sweep draws (invoked only when `setSeed = True` and at least one threshold-sweep plot is checked; uncached when `setSeed = False`). |
| `_compute_chance_analytical`, `_compute_skill_analytical` | `LSgameofchance`, `LSgameofskill` | `cache="auto"` | Exact analytical win-probability vector across players; independent of `numberOfSimulatedGames` and `ci`. |
| `_simulate_chance_games`, `_simulate_skill_games`, `_compute_cumulative_hpd` | `LSgameofchance`, `LSgameofskill` | `cache="always"` | Vectorized Monte Carlo outcomes & cumulative Player A HPD ribbon; toggling `ci` reuses cached game simulations. |
| `_simulate_needles_step`, `_compute_buffon_summary` | `LSBuffonsneedle*` | `cache="always"` / `"auto"` | Simulated needle coordinates & crossing count $k$ (`always`); conjugate $\pi$ summary table stats (`auto`), so changing prior/CI/highlight options reuses simulated tosses. |

---

## 4. Output Tables, Plots & Footnotes

### 4.1 Binomial Estimation & Testing

- **Tables:**
  - `summaryTable` (*Data Summary*, when `dataInputType != "counts"` and `dataSummary = True`): rows `Successes`, `Failures`, `Total` with `Counts` and `Proportion`.
  - `estimatesTable` (*Estimation Summary*, `LSbinomialestimation`): `[Model, Prior (θ), Prior <Est>, Posterior (θ), Posterior <Est>]`. Footnotes report exact success/failure counts and *"Please specify successes and failures."* when variable/sequence input has $n = 0$.
  - `testsTable` (*Testing Summary*, `LSbinomialtesting`): `[Hypothesis, P(H), log(likelihood), P(H|data), <BF symbol>]`. Under `vs`, the reference hypothesis cell (and all cells if reference not found) is blank; if any log-likelihood is `NaN`, posterior and BF cells emit `NaN`.
  - Sequential tables (`tableIterative`, `tableIterativeInterval`, `estimatesSequentialTable`) and Prediction tables (`predictionsTable`, `priorPredictionsTable`, `tablePredictions`): Testing's `predictionsTable` appends a `Marginal` row with BMA parameter and predictive point estimates.
- **Plots (theme-free Altair / Vega-Lite v6):**
  - Parameter curves evaluate a 999-point central-difference density grid (`beta_density_grid`, $x \in [0.001, 0.999]$); shaded CI areas (`plot_overlying_distributions`, `plot_stacked_distributions`) linearly interpolate exact interval endpoints so narrow HPDs inside a single grid cell still render non-empty shading (`clip=True`).
  - Spikes render as vertical rules with triangle-up caps; multi-point bimodal modes (`"{0, 1}"`) parse via `parse_brace_points` and emit dual point markers (and vertical rule indicators on single-point sequential CI bands).
  - Discrete predictive PMFs render as pre-binned bar charts (`plot_discrete_prediction`) or step overlays (`plot_overlying_discrete_predictions`); Predictive Accuracy (`plotsPredAccuracy`) renders conditional, joint, or normalized posterior bars.

### 4.2 Binary Classification

- **Tables:**
  - `statistics` (*Statistics*): first 14 core metrics by default (18 when `statisticsAdditional = True`, appending `Pretest odds`, `Positive likelihood ratio`, `Negative likelihood ratio`, `F-measure`). Columns: `[Statistic, Estimate, Notation, Interpretation]` in `pointEstimates` mode; `[Statistic, Mean, Median, SD, (Lower, Upper), Rhat, Eff. Sample Size, Notation, Interpretation]` in uncertain/data modes, with footnote *"Parameter estimates are based on `<samples * chains>` MCMC samples."*
  - `confusionMatrix` (*Confusion Matrix*): $2 \times 2$ Condition vs. Test layout (`text`, `number`, or `both`, with optional margin/PPV/NPV/Accuracy rows & columns when `confusionMatrixAdditionalInfo = True`, and equal-tailed CI bounds when `eff_ci = True`).
  - `priorPosterior` (*Priors and Posteriors*, hidden QML toggle): displays `beta(a, b)` prior and classified-count updated `beta(a + ..., b + ...)` strings for Prevalence, Sensitivity, and Specificity.
- **Plots (all 12):**
  1. `probabilityPositivePlot`: grouped bars ($\pm$ CI error bars) or IQR/CI box-whisker-median distribution (`probabilityPositivePlotEntireDistribution = True`) comparing `Not tested` ($\pi$) vs. `Tested` ($\mathrm{FOR}$ for Negative, $\mathrm{PPV}$ for Positive).
  2. `iconPlot`: adaptive $10 \times 10$ square grid (when $\min p \ge 10^{-2}$), or coalesced row-run rectangles on $100 \times 100$ ($10^{-4} \le \min p < 10^{-2}$) or $1000 \times 1000$ ($\min p < 10^{-4}$) grids using largest-remainder `_round_preserve_sum`.
  3. `areaPlot` & `alluvialPlot`: unit-square mosaic (`Prevalence` $\times$ `Se`/`1-Sp`) and cosine-interpolated Condition $\to$ Test flow ribbons.
  4. `signalDetectionPlot`: grouped marker histogram + threshold rule (`data` mode) or Eq. `(8)` binormal shaded densities (`pointEstimates` / `uncertainEstimates`).
  5. `rocPlot`, `tocPlot`, `prPlot`: empirical step curves (`data` mode) or Eq. `(8)` smooth curves (`jg.roc_curve` for parametric ROC), optional 48 $\times$ 48 Gaussian KDE 2D credible contour (`rocPlot`), and up to `1000` translucent posterior curve realizations (`rocPlot`, `prPlot`).
  6. `testCharacteristicsPlot`, `ppvNpvPlot`, `predictiveValuesByPrevalence`: curves vs. threshold or prevalence with optional equal-tailed CI ribbons (`clip=True`).
  7. `estimatesPlot`: `jg.forest_plot` interval view (`plotEstimatesType = "interval"`) or vertically stacked Gaussian-KDE half-eye densities with IQR + CI rules (`"halfEye"`).

### 4.3 Problem of Points & Buffon's Needle

- **Problem of Points (`LSgameofchance`, `LSgameofskill`):** `summaryTable` (`[Players, p(win 1 point) / Prior Skill, Points Gained, Analytical, Simulated]`) and `ciPlot` (*Probability of Player A Winning*: solid cumulative simulated trajectory, dashed exact analytical reference line, optional 95% HPD shaded area `clip=True`).
- **Buffon's Needle (`LSBuffonsneedlesimulation`, `LSBuffonsneedlemanipulation`):** `summaryTable` (`[Tosses, Crosses, MLE for π, Interval Mass, Median for π, Lower, Upper]` at `ciLevel`), `needlePlot` (simulation only, optional `Crossing`/`Non-crossing` color grouping), `propDistPlot` (201-point prior dashed / posterior solid curves on $[0, 1]$ with optional CI rule & label), and `piDistPlot` (implied posterior & prior densities via Eq. `(13)`, vertical dashed line at $\pi$, optional shaded `[min, max]` area, and CI rule). When `x_hi - x_lo > 50`, `piDistPlot` automatically switches to a hybrid 180-point linear + 220-point geometric grid so heavy right tails (e.g. upper CI $> 100$) render smoothly without truncation.

---

## 5. Known Differences vs. `jaspLearnBayes` R (`0.96.5`)

| Area | `jaspLearnBayes 0.96.5` R | `jasp-learn-bayes` (Python NEO + `jaspBayesCore`) |
|---|---|---|
| **Module Analysis Scope** | Includes 9 analyses (the 7 analyses above plus `LSgaussianestimation` and `LSgaussiantesting`). | Implements the 7 analyses above (`LSgaussianestimation` and `LSgaussiantesting` are not included in `jasp-learn-bayes`). |
| **Buffon's Needle Prior Consistency (Bug Fix)** | `.buffonsNeedle*SummaryTable` and the CI bar in `.buffonsNeedle*PropDistPlot` call `qbeta`/`pbeta` with `(k, n - k)`, omitting `priorAlpha` and `priorBeta` while the density curves include them. | Fixes this inconsistency: `Summary Table` (`Median for π`, `CI`, `Interval Mass`), proportion plot curves/CI bar, and implied $\pi$ curves/shading all consistently use $\mathrm{Beta}(\alpha_0 + k, \beta_0 + n - k)$ (Eq. `(13)`), plus smooth linear+geometric plotting on wide CIs ($> 50$). |
| **Binomial Testing Marginal Likelihood & Tails** | Uses `extraDistr::dbbinom`, linear-space `pbeta(u) - pbeta(l)` (vulnerable to $1 - 1 = 0$ upper-tail cancellation), maps $-\infty$ log-likelihoods to `NA`, and normalizes via `log(sum(exp(...)))` (can underflow at large $n$). | Delegates unconstrained Beta-Binomial terms to `jaspbayes_rs.binomial_bf` (Ch. 05 Eq. `(1.1)`), uses survival/64-point log-space quadrature (`_beta_log_mass`), normalizes via `logsumexp`, preserves $-\infty$ log-likelihoods as exact $P(H \mid y) = 0$, and emits a warning callout for sequential BF with $< 2$ hypotheses. |
| **Truncated Beta Quantiles** | Inverts `.pbetaLS` via 1D Brent optimization on squared error (`stats::optim`) with $10^{-5}$ tolerance check. | Uses exact closed-form `stats.beta.ppf` / `stats.beta.isf` (switching to survival branch on upper tails) with `scipy.optimize.brentq` (`xtol = 1e-15`) fallback; exact HPD matches upstream PR #332 `.betaHDIQuantileLS`. |
| **Binary Classification Sampler (No JAGS)** | Requires external JAGS (`runjags`) for both the main model and every point in the `data`-mode threshold sweep; uses `posterior` for $\hat{R}$/ESS. | Zero JAGS dependency: exact i.i.d. Beta / rejection / truncated-Beta Gibbs when $T_+ = T_- = 0$, and vectorized 3D orthogonalized Laplace Student $t_4$ IMH (with RW-MH fallback) when $T_+ + T_- > 0$ (Eq. `(7)`), plus built-in Vehtari et al. (2021) split rank-normalized $\hat{R}$ and FFT bulk ESS. |
| **Binary Classification `data` Mode & `priorPosterior` Caveats** | R factors preserve factor-level order; `priorPosterior` uses classified counts. | (1) `data` mode sorts distinct string labels lexicographically (`raw_levels = sorted(...)`) rather than reading Arrow `pl.Enum` order, assigning `raw_levels[1]` as positive and validating $\bar{m}_{\mathrm{pos}} \ge \bar{m}_{\mathrm{neg}}$. (2) The hidden `priorPosterior` table string always prints `beta(a_pi0 + tp + fn, b_pi0 + fp + tn)` regardless of `updatePrevalence` or unclassified tests. (3) Unseeded runs (`setSeed = False`) still use `eff_seed = 1` but bypass `@jasp.step` caching. |
| **Problem of Points Execution & Limits** | Scalar R `for`/`while` loops for simulation and $K \ge 3$ combinations; uses `MCMCpack::rdirichlet` + `HDInterval::hdi` for cumulative 95% HPD. | Vectorized NumPy chunked log-space evaluation (50,000 states/chunk) with a `2,000,000`-state `jasp.check_limit` guard, vectorized simultaneous game simulation, and exact Beta-marginal draws (Eq. `(11)`) with Chen–Shao empirical HPD. |
| **Visualization Stack** | Static `ggplot2` / `ggdist` / `ggalluvial` PNG figures; dense `1000x1000` icon scatter plots. | Theme-free interactive Vega-Lite v6 specs (`altair` / `jasp-graphs`) with tooltips, `clip=True`, exact-endpoint CI shading interpolation, and row-run coalesced rectangles for $100 \times 100$ and $1000 \times 1000$ icon plots. |
