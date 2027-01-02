# Method

What each component does by default, and the options that change it. The
[options page](options.md) holds every option.

## Presolve

Each row $L_i \le a_i^\top x \le U_i$ has a least activity $\alpha_i$ over the
column bounds $l \le x \le u$, and a greatest, $\beta_i$. With
$\alpha_{ij}$ the least activity without column $j$:

$$ \alpha_i = \sum_{a_{ij} > 0} a_{ij} l_j + \sum_{a_{ij} < 0} a_{ij} u_j, \qquad a_{ij} > 0 \;\Longrightarrow\; x_j \le \frac{U_i - \alpha_{ij}}{a_{ij}} $$

and likewise for the other signs and for $L_i$ and $\beta_i$; bounds of
integer columns are rounded inwards.

```{pcode}
\begin{algorithm}
\caption{Presolve}
\begin{algorithmic}
\Repeat
  \State remove fixed and empty columns, singleton rows and columns, forcing, redundant and parallel rows
  \State substitute a column out of each two-entry equation
  \State turn rows that cannot be slack into equations; tighten column bounds by row activities; dual fixing
  \State MIP: round and strengthen rows of integer columns
  \If{nothing above changed, or this is the last round}
    \State aggregator: substitute implied-free columns out of equations
    \State MIP: sparsify, adding multiples of equations to rows to cancel entries
    \State LP, once: drop equations that others imply
  \EndIf
  \If{MIP and nothing holds these back}
    \State fix parities; enumerate short binary rows; probe binary columns
    \State mostly covering or partitioning rows: fix dominated columns
  \EndIf
\Until{nothing changed, or after 20 rounds}
\State LP: put back the tightened bounds that the remaining rows imply
\end{algorithmic}
\end{algorithm}
```

- The rules are largely those of [Achterberg et al. (2020)](https://doi.org/10.1287/ijoc.2018.0857), several of them translated from HiGHS. On a MIP, aggregator changes that remove at most 0.05% of the rows and of the columns, and those of sparsify, do not hold the later stages back. Also on a MIP, where a pass of the aggregator would end because its substitutions add too many entries, it tries more of them and keeps the result only if that at least halves the entries left.
- **Probing** propagates each binary column at 1 and at 0, the most promising first. A side that fails fixes the column; a binary column that a side fixes gives a clique of two; a column that both sides fix, at different values, is substituted; any other column takes the union of its two ranges. It stops on a count of its work, not on time.
- **Dominated columns:** a column is fixed where another one costs no more and does at least as much in every row. This runs only where at least half of the rows left ask for at least or exactly one of their binary columns. It can remove most columns of a set covering model, but a few models take longer with it.
- **Postsolve** maps a solution of the reduced model back through the recorded reductions. `mipx-solve` checks an LP's point in the model as loaded, and solves that without presolve if presolve added a violation above $10^{-6}$.
- The rules also depend on the LP method: with `--pdlp`, `--concurrent-root` or a barrier that may use the GPU, an LP is presolved without the aggregator; with `--barrier`, without the bound tightening by activities.

| Name | Default | Options |
|---|---|---|
| `--presolve` | on | on, off |
| `--presolve-aggregator` | on | on, off |
| `--presolve-dual-fixing` | on | on, off |
| `--presolve-dependent-equations` | on (LP only) | on, off |
| `--presolve-integer-row-strengthening` | off; on for a MIP | on, off |
| `--presolve-sparsify` | off; on for a MIP | on, off |
| `--presolve-parity-fixing` | off; on for a MIP | on, off |
| `--presolve-enumeration` | on (MIP only) | on, off |
| `--presolve-probing` | off; on for a MIP | on, off |
| `--presolve-probing-time` | none | seconds |
| `--presolve-covering-dominated-columns` | off; on for a MIP | on, off |

Each switch is `--presolve-x` for on and `--no-presolve-x` for off.

## Dual simplex

With a slack $s_i$ per row, $\min c^\top x$, $[A \mid -I]\,(x, s) = 0$, all
variables within bounds. For a basis $B$, $d$ the reduced costs, $v_i$ the
bound violation of the $i$th basic variable and $\rho_p = B^{-\top} e_p$:

$$ p = \arg\max_i \frac{v_i^2}{w_i}, \quad w_i \approx \lVert \rho_i \rVert^2, \qquad \alpha = \rho_p^\top [A \mid -I], \qquad \theta = \min_j \frac{|d_j|}{|\alpha_j|} $$

over the nonbasic $j$ whose $\alpha_j$ has the sign that repairs row $p$.

```{pcode}
\begin{algorithm}
\caption{Dual simplex (LP)}
\begin{algorithmic}
\State scale the LP; $B \gets$ the slack basis, or the basis given
\State if a $d_j$ asks for a bound that is infinite, solve the LP boxed first; $B \gets$ its basis
\State perturb the costs (cold start, or after the boxed LP)
\Repeat
  \While{a basic variable violates a bound by $> 10^{-7}$}
    \State choose row $p$; compute $\rho_p$ and $\alpha$
    \State ratio test: pass each $j$ that can flip to its other bound while row $p$ stays violated; $q \gets$ the column that blocks
    \State if there is no $q$, the LP is infeasible
    \State flip the columns passed; exchange $q$ with the basic variable of row $p$; update $x$, $d$, $w$ and the factors of $B$
  \EndWhile
  \State take the cost shifts and the perturbation off; pivot by the primal simplex while some $d_j$ has the wrong sign
\Until{no cost is moved, and $B$ is primal and dual feasible}
\end{algorithmic}
\end{algorithm}
```

- **Pricing:** dual steepest edge, falling back to Devex ([Forrest and Goldfarb, 1992](https://doi.org/10.1007/BF01581089)) when its solves are much denser than the others or its weights drift; Devex from the first pivot in a MIP's search.
- **Ratio test:** Harris's two passes with bound flips ([Maros, 2003](https://doi.org/10.1007/978-1-4615-0257-9)), translated from HiGHS ([Huangfu and Hall, 2018](https://doi.org/10.1007/s12532-017-0130-5)).
- **Perturbation:** $c_j$ moves by $(1 + u_j)(1 + |c_j|)\, 5 \cdot 10^{-7}\, C$ towards its dual feasible side, $u_j \in [0, 1)$ a fixed pseudorandom number and $C$ a damped $\max_j |c_j|$. A warm start is perturbed only after 128 zero dual steps in a row.
- **Tolerances:** an LP ends with a clean-up that holds $d$ and the bounds to $10^{-9}$; a MIP's LPs keep $10^{-7}$.

| Name | Default | Options |
|---|---|---|
| `--dual-pricing` | `auto`; `devex` for a MIP | `auto`, `dse`, `devex` |
| `--dual-dse-fallback` | `highs` | `cost`, `highs` |
| `--dual-scaling` | `ruiz` | `auto`, `equilibration`, `geomean`, `ruiz`, `pow2` |
| `--dual-box-phase1` | on | on, off |
| `--dual-bfrt` | on | on, off |
| `--dual-final-dual-tol` | 1e-09; 0 for a MIP | below 1e-7; 0 is off |
| `--dual-final-primal-tol` | 1e-09; 0 for a MIP | below 1e-7; 0 is off |
| `--lp-folding` | on (LP only) | on, off |
| `--sifting` | off (LP only) | on |
| `--dual-option` | none | `NAME=VALUE` |

On a MIP, of the `--dual` options above only `--dual-option` takes effect; it sets a field of the solver's option struct by name. The two final tolerances stay off on a MIP all the same.

## Basis factorization

$$ P B Q = L U, \qquad \text{pivot } (i, j) \text{ of least } (r_i - 1)(c_j - 1) \text{ with } |b_{ij}| \ge 0.1 \max_k |b_{kj}| $$

with $r_i$ and $c_j$ the entries left in row $i$ and column $j$. When column
$a_q$ enters at position $p$, $B$ is updated in one of two forms:

$$
\begin{aligned}
\text{Forrest–Tomlin (default):} \quad & U \gets R\,U', && U' = U \text{ with the spike of } a_q \text{ as column } p \\
\text{product form:} \quad & B \gets B\,E, && E = I \text{ with } B^{-1} a_q \text{ as column } p
\end{aligned}
$$

```{pcode}
\begin{algorithm}
\caption{Factorization}
\begin{algorithmic}
\State pivot the unit columns of $B$, then row singletons, then column singletons
\While{rows are left}
  \If{at most 2048 rows are left and they are at least 70\% dense}
    \State finish by dense LU with partial pivoting
  \Else
    \State search the columns, then the rows, with 2 entries, then 3, and so on, for the admissible pivot of least $(r_i - 1)(c_j - 1)$
    \State stop the search after 9 columns and rows once there is a pivot, or when none can be better
    \State eliminate
  \EndIf
\EndWhile
\end{algorithmic}
\end{algorithm}
```

- **Small bases:** under 500 rows, the search reads only columns, at most 8 of each count, and stops after a count once its best pivot has $(r_i - 1)(c_j - 1)$ of at most 5% of the rows left, or 1.
- **Updates:** [Forrest–Tomlin](https://doi.org/10.1007/BF01584548) stores the spike in $U$ and one row eta $R$; the product form stores the whole column $B^{-1} a_q$.
- **Refactorization:** with Forrest–Tomlin, after at least 50 updates, once their work in the solves reaches 4 times that of a factorization; when they hold over twice the entries of the factors; or after 5000 updates. With the product form, after 75 updates below 2000 rows and 150 from there on; below 256 rows also when they hold over twice the entries of the factors. With both, also on an entry above $10^{12}$ in $U$, and when the pivot computed by row and by column disagree. When a basis turns out singular, the solve goes back to the last one that factorized.
- **Node LPs:** one whose starting basis is that of the factors in memory goes on with them, updates included, unless a refactorization is due; any other starts with a factorization.

| Name | Default | Options |
|---|---|---|
| `--dual-lu-update` | `ft` | `pf`, `ft` |
| `--dual-lu-update-limit` | 0 (automatic) | updates |
| `--dual-lu-work-refactor` | -1 (4 with `ft`, off with `pf`) | ratio; 0 is off |
| `--dual-lu-dense-switch` | 0.7 | density; 0 is off |
| `--dual-lu-prepass` | `on` | `on`, `off` |
| `--dual-lu-threshold-search` | `on` | `on`, `off` |

These options act on an LP; on a MIP, `--dual-option` sets the same fields.

## Barrier

The LP in standard form is $\min c^\top x$, $Ax = b$, $x \ge 0$: a finite
upper bound becomes a row $x_j + t = u_j - l_j$, and a free variable the
difference of two columns. $A$ is then $m \times n$, and $e$ is the vector of ones. With $y$ and $s$ the duals, $X$ and $S$ the diagonal
matrices of $x$ and $s$, $r_p = b - Ax$, $r_d = c - A^\top y - s$,
$\Theta = X S^{-1}$ and $\delta = 10^{-8}$, a Newton step for a given $r_c$ is

$$ (A \Theta A^\top + \delta I)\, \Delta y = r_p - A\,(S^{-1} r_c - \Theta r_d), $$

$$ \Delta s = r_d - A^\top \Delta y, \qquad \Delta x = S^{-1} r_c - \Theta\, \Delta s $$

```{pcode}
\begin{algorithm}
\caption{Predictor–corrector barrier}
\begin{algorithmic}
\State scale the standard form; $(x, y, s) \gets$ Mehrotra's starting point
\While{$\frac{\lVert r_p \rVert_\infty}{1 + \lVert b \rVert_\infty}$, $\frac{\lVert r_d \rVert_\infty}{1 + \lVert c \rVert_\infty}$ or $\frac{x^\top s}{1 + |c^\top x|}$ is $\ge 10^{-8}$}
  \State $\mu \gets x^\top s / n$; factorize $A \Theta A^\top + \delta I$
  \State predictor: the step $\Delta^a$ for $r_c = -X S e$
  \State $\mu_a \gets$ the $\mu$ after the longest feasible predictor steps in $x$ and in $s$; $\sigma \gets \min(1, (\mu_a / \mu)^3)$
  \State corrector: the step $\Delta$ for $r_c = \sigma \mu e - X S e - \Delta X^a \Delta S^a e$
  \State $\alpha_p \gets \min(1,\, 0.995 \max\{\alpha : x + \alpha \Delta x \ge 0\})$; $\alpha_d$ likewise from $s$
  \State $x \gets x + \alpha_p \Delta x$; $(y, s) \gets (y, s) + \alpha_d (\Delta y, \Delta s)$
  \State shift both halves of each split free variable down by the same amount if they have grown large
\EndWhile
\State crossover: guess a basis from $x$ and $s$; push the point to a basis from there; run the dual simplex from it
\end{algorithmic}
\end{algorithm}
```

- **Method:** Mehrotra's [predictor–corrector](https://doi.org/10.1137/0802028). After 100 iterations, or 10 in a row without progress, the best point still goes to crossover if it is within $10^{-6}$; otherwise the run has failed.
- **Newton system:** a sparse supernodal Cholesky factorization, ordered by approximate minimum degree. Columns with more than $\max(0.1\,m, 16)$ entries, at most 100, are handled by a Schur complement. If the run fails, the augmented system is tried, then HiPO's starting point. With `--no-gpu`, `--barrier-ne` or `--barrier-augmented`, only the one system is tried.
- **Crossover:** the candidates are the slacks and variables further than $10^{-6}$ from their nearest bound, less the one-sided variables within $10^{-3}$ of it whose reduced cost is not zero. A rank-revealing LU keeps an independent subset, and slacks complete the basis. Pushes as in HiGHS's IPX then move the reduced costs of the basic variables to zero and the nonbasic variables to a bound, with a pivot where a bound blocks the move, and the dual simplex cleans up what is left. If the dual simplex fails from there, it starts again from the slack basis. When the interior point method stopped short of its tolerance, an optimum from there gets a second dual simplex from the slack basis, which looks for a proof that the LP is infeasible, unless its point misses no row or bound by more than $10^{-11} \max(1, \lvert \text{side} \rvert)$.
- **Elsewhere:** a build with cuDSS runs the loop on the GPU by default, and falls back to the CPU. On a MIP, the barrier solves only the root LP, and the dual simplex goes on from its basis. If the barrier or PDLP fails there, the dual simplex solves the root LP.

| Name | Default | Options |
|---|---|---|
| `--barrier` | off | on |
| `--barrier-ne` | `sparse` on the CPU | `dense`, `sparse` |
| `--barrier-augmented` | off | on |
| `--barrier-ordering` | `auto` (`amd` on the CPU) | `auto`, `amd`, `nd`, `cudss`, `screened` |
| `--barrier-dualize` | `off` | `off`, `on`, `auto` |
| `--barrier-dense-cols` | 100 | columns; 0 is off |
| `--barrier-gondzio` | 0 | correctors per iteration |
| `--barrier-hsd` | off | on |
| `--barrier-crossover-pushes` | on | off |
| `--barrier-skip-probe` | on | off |
| `--gpu` | on, where the build has it | on, off |

On a MIP, of the `--barrier-` options only `--barrier-ordering` and `--barrier-dualize` take effect.

## PDLP

For $\min c^\top x$, $\underline a \le Ax \le \overline a$, $l \le x \le u$, with
$z = (x, y)$ and $\Pi$ the projection onto an interval, one step
$\hat z = (\hat x, \hat y) = T(z)$ of the primal-dual hybrid gradient method is

$$ \hat x = \Pi_{[l, u]}\big(x - \tau (c + A^\top y)\big), \qquad v = y + \sigma A (2 \hat x - x), \qquad \hat y = v - \sigma\, \Pi_{[\underline a, \overline a]}(v / \sigma) $$

$$ \tau_j = \frac{\eta}{\omega \lVert A_{\cdot j} \rVert_2}, \qquad \sigma_i = \frac{\eta\, \omega}{\lVert A_{i \cdot} \rVert_2}, \qquad \eta = \frac{0.998}{\lVert A \rVert_2} $$

```{pcode}
\begin{algorithm}
\caption{PDLP: restarted, reflected Halpern iteration}
\begin{algorithmic}
\State scale the LP; estimate $\lVert A \rVert_2$ by power iteration; $z, z^0 \gets 0$; $k \gets 0$; $\omega \gets 1$
\Repeat
  \For{200 iterations}
    \State $\hat z \gets T(z)$; $k \gets k + 1$
    \State $z \gets \frac{k}{k + 1} (2 \hat z - z) + \frac{1}{k + 1} z^0$
  \EndFor
  \State $r \gets$ the fixed-point error $\lVert z - T(z) \rVert$ of the last step; $r_0 \gets$ its value at the first check since the restart
  \If{this is the first check, or $r \le 0.2\, r_0$, or $r \le 0.5\, r_0$ and $r$ has grown since the last check, or $k \ge 0.36$ of all iterations}
    \State move $\omega$ towards $\lVert \hat y - y^0 \rVert / \lVert \hat x - x^0 \rVert$
    \State restart: $z, z^0 \gets \hat z$; $k \gets 0$
  \EndIf
\Until{the relative row and dual residuals and the gap of $\hat z$ are $\le 5 \cdot 10^{-5}$}
\State polish $\hat z$
\end{algorithmic}
\end{algorithm}
```

- **Method:** the first-order approach of [PDLP](https://arxiv.org/abs/2106.04756), with the [restarted Halpern iteration](https://arxiv.org/abs/2407.16144) in its reflected form instead of averaging. Restarts on the fixed-point error and a controller for the primal weight $\omega$ are as in [cuPDLPx](https://arxiv.org/abs/2507.14051).
- **Scaling:** 10 Ruiz iterations, then $c$ and the row sides by their norms. The step sizes hold a diagonal preconditioner of Pock and Chambolle's kind.
- **Accuracy:** the residuals are relative to $c$ and to the row sides, in the 2-norm; each row, and each reduced cost that asks for an infinite bound, is also tested on its own. Polishing goes on with the same iteration until both residuals are $\le 10^{-8}$, for at most 500,000 iterations, and its point is kept only if it gets there.
- **Result:** a point without a basis. On a MIP, PDLP solves only the root LP, and the dual simplex goes on from a basis guessed from its point, as in the barrier's crossover.

| Name | Default | Options |
|---|---|---|
| `--pdlp` | off | on |
| `--pdlp-opt-norm` | `l2` | `l2`, `linf` |
| `--pdlp-restart-gap-decay` | off | in (0, 1) |
| `--pdlp-restart-kkt-decay` | off | in (0, 1) |
| `--pdlp-adaptive-eval-frequency` | off | on |
| `--gpu` | on, where the build has it | on, off |
| `--gpu-min-rows` | 512 | rows |
| `--gpu-min-nnz` | 10000 | nonzeros |

PDLP uses the GPU only on an LP that reaches both limits, a MIP's root LP too. Of the `--pdlp-` options, none acts on a MIP.

## Cutting planes

A cut $\alpha^\top x \le \beta$ holds for every integer solution and is violated by the LP point $\bar x$.
Violated cuts are scored by

$$
e(\alpha, \beta) = \frac{\alpha^\top \bar x - \beta}{|A| \, \lVert \alpha_A \rVert_2},
$$

where $A$ holds the columns whose term is above its least activity at $\bar x$.

```{pcode}
\begin{algorithm}
\caption{Root cut loop}
\begin{algorithmic}
\State solve the root LP for $\bar x$, set the pool $P \gets \emptyset$
\Repeat
  \State separate $\bar x$ with each cut family and add the cuts to $P$
  \State $S \gets \emptyset$
  \For{$c \in P$ violated by $\bar x$, by decreasing $e(c)$}
    \If{$e(c)$ is not far below the best and $\cos(c, s) \le 0.1$ for all $s \in S$}
      \State $S \gets S \cup \{c\}$
    \EndIf
  \EndFor
  \State add $S$ to the LP and solve it again for $\bar x$
  \State every fifth round, move cuts that have been slack for over 10 rounds back to $P$
\Until{$\bar x$ is integral, $S = \emptyset$, or the loop stalls for 3 rounds}
\State remove every slack cut from the LP
\end{algorithmic}
\end{algorithm}
```

- The families on by default are Gomory, tableau, [mixed-integer rounding](https://doi.org/10.1287/opre.49.3.363.11211) and its complemented form, strong Chvátal-Gomory, cover, lifted cover, clique, implied bound, zero-half, mod-k, mixing and path cuts.
- The number of rounds is limited by the model's size, and no new round starts after the first once the loop has used 20% of the time limit.
- A family whose cuts bring little bound gain for their work is paused and tried again later.
- On one thread, tree nodes separate path and tableau cuts that hold in the whole tree, at most as many as the model has rows and within a share of the work of the node LPs. Root cuts that left the LP can return there when a node's point violates them.

| Name | Default | Options |
|---|---|---|
| `--cuts` | on | on, off |
| `--cut-effort` | `auto` | `conservative`, `auto`, `aggressive` |
| `--root-cut-rounds` | by model size | number of rounds; 0 takes the limit of the effort |
| `--root-cut-time-share` | 0.2 | share of the time limit; 0 for no limit |
| `--root-cut-orthogonal-selection` | on | on, off |
| `--root-cut-removal` | on | on, off |
| `--path-cuts` | on | on, off |
| `--tableau-cuts` | on | on, off |
| `--clique-search` | on | on, off |
| `--node-cuts` | on | on, off; off with `--tree-cuts` |
| `--node-tableau-cuts` | on | on, off; with `--node-cuts` |
| `--tree-cuts` | off | on, off |

## Branch-and-bound

With $f_j$ the fractional part of $\bar x_j$ and $\Psi_j^-, \Psi_j^+$ the pseudocosts, a node with LP value $z$ has the estimate

$$
\hat z = z + \sum_{j : f_j > 0} \min \{ f_j \Psi_j^-, \; (1 - f_j) \Psi_j^+ \}.
$$

A branching column is scored from its expected gains $\Delta_j^-, \Delta_j^+$, with $\bar\Psi$ the average pseudocost:

$$
s_j = \varphi(\Delta_j^- \Delta_j^+ / \bar\Psi^2) + 10^{-2} \varphi_{\mathrm{conflict}} + 10^{-4} (\varphi_{\mathrm{cutoff}} + \varphi_{\mathrm{inference}}),
\qquad \varphi(t) = 1 - \frac{1}{1 + t}.
$$

The other three terms are formed like the first, $\varphi$ of the product of the two sides over the squared average: of the column's conflict scores, its shares of branchings that were cut off, and its mean numbers of bounds tightened.

```{pcode}
\begin{algorithm}
\caption{Tree search on one thread}
\begin{algorithmic}
\State $Q \gets \{ \mathrm{root} \}$, $z^* \gets \infty$
\While{$Q \ne \emptyset$ and the gap is above its tolerance}
  \State without an incumbent, dive: take a child of the last node; otherwise take the best node of $Q$
  \State apply the node's bounds and solve its LP for $\bar x$ and $z$
  \State tighten bounds by propagation; if one changed, solve the LP again
  \If{the LP is feasible and $z < z^* - 10^{-6}$}
    \If{$\bar x$ is integral}
      \State $x^* \gets \bar x$, $z^* \gets z$
    \Else
      \State shortlist 8 fractional columns by $s_j$
      \State probe the best one with short dual simplex solves, and score again, until the best, $j$, is reliable or probed
      \State add $x_j \le \lfloor \bar x_j \rfloor$ and $x_j \ge \lceil \bar x_j \rceil$ to $Q$
    \EndIf
  \EndIf
\EndWhile
\end{algorithmic}
\end{algorithm}
```

- Nodes are taken best bound first, then by best estimate and later by depth while no better incumbent is found. Until there is an incumbent, the search dives for up to 100 nodes at a time.
- Branching follows [reliability branching](https://doi.org/10.1016/j.orl.2004.04.002): a column is reliable after 4 observations on each side, fewer once probing has used much of its LP iteration budget. At the root, the whole shortlist is probed.
- Four parts of the tree search were tuned together and are on together: cuts at nodes (`--node-cuts`, `--node-tableau-cuts`), probing until the best column is reliable, cliques propagated before the node LP, and conflicts learned from propagation reasons. They pay on models with a large tree. A small model that is solved in seconds may take longer with them; each can be turned off by its own option.
- If all objective values lie on a grid, a node is pruned unless it can reach the next grid point below the incumbent.
- If root fixings settle at least 2.5% of the integer columns, and there is an incumbent, presolve and the root run again, one time in a solve. Symmetric columns are found after presolve and handled by added rows and by bounds at each node. Where that adds no row and there is symmetry beyond full orbitopes (sets of columns that can be swapped whole), each node instead fixes the columns that the symmetry maps onto a column branched to its lower bound.

| Name | Default | Options |
|---|---|---|
| `--search-stable`, `--search-default`, `--search-aggressive` | default on one thread, aggressive on more | one of the three |
| `--incumbent-dive` | 100 | nodes per dive; 0 for none |
| `--branch-score` | `hybrid` | `max`, `balanced`, `product`, `hybrid` |
| `--strong-branch-reliability` | 4 | observations per side |
| `--probe-until-best-reliable` | on | on, off; off probes only if no column is reliable |
| `--root-restart` | on | on, off |
| `--no-symmetry` | symmetry on | flag |
| `--auto-orbital-fixing` | on | on, off; acts only where the rule above holds |
| `--objective-integrality` | on | on, off |
| `--gap-tol` | 1e-4 | relative gap |
| `--node-limit` | 10000000 | number of nodes |
| `--time-limit` | 3600 on a MIP | seconds |

## Bound propagation

Let $\alpha$ be the least activity of a row $a^\top x \le b$ over the bounds, as in [presolve](#presolve). The node is infeasible if $\alpha > b$. Otherwise each column $k$ of the row gets the bound

$$
x_k \le l_k + \frac{b - \alpha}{a_k} \quad (a_k > 0),
\qquad
x_k \ge u_k + \frac{b - \alpha}{a_k} \quad (a_k < 0).
$$

With an incumbent of value $z^*$, the cutoff $c^\top x \le z^*$ is propagated as one more row. An integer column at a bound of the node LP, with LP value $z$ and reduced cost $d_j$, gets

$$
x_j \le l_j + \left\lfloor \frac{z^* - z}{d_j} \right\rfloor \quad (d_j > 0),
\qquad
x_j \ge u_j - \left\lfloor \frac{z^* - z}{|d_j|} \right\rfloor \quad (d_j < 0).
$$

```{pcode}
\begin{algorithm}
\caption{Bounds at a node; an empty domain prunes it at any step}
\begin{algorithmic}
\State apply the bounds of the branching, the symmetry, the root cutoff and the parent
\State propagate the cliques of the columns they fix
\State propagate rows, cliques, the cutoff and the learned conflicts in turn
\State solve the LP for $\bar x$, $z$ and $d$
\If{tree presolve is due}
  \State propagate rows, cliques and the cutoff
\EndIf
\If{there is an incumbent}
  \State tighten columns by $d$
  \State if that changed a bound, propagate rows, cliques and the cutoff
\EndIf
\State if a bound changed, solve the LP again
\end{algorithmic}
\end{algorithm}
```

- Rows are propagated first, then cliques (at most one of their binaries is 1), then the cutoff, until no bound moves by more than 1e-8. The limits are 100 visits per row on average and 32 passes of the cutoff. A finite bound of a continuous column is replaced only if it tightens by more than 1e-3 and by at least 30% of the column's range.
- Before the node LP, the learned conflicts are read again after the rows until neither tightens a bound, and the LP and the children get the bounds of the integer columns. Where no conflicts are learned from propagation, as by default on more than one thread, nothing but the cliques is propagated before the LP.
- Tree presolve runs only on models without continuous columns, down to depth 24, at every third depth or with at least 8 fractional columns, and less often where it has tightened little. All-binary models with at most 512 rows and 512 columns get it at depth 6 only.
- Each new incumbent propagates its cutoff from the root's bounds once, and the result holds at all nodes. Children start from the integer bounds that their parent tightened.
- After the root, an incumbent also allows reduced-cost fixing for the whole tree, and up to 3 passes of cutoff probing, which repeat while they tighten the root LP.

| Name | Default | Options |
|---|---|---|
| `--objective-propagation` | on | on, off |
| `--pre-lp-propagation` | off | on, off: propagate rows before the node LP without `--bound-conflict-learning` too |
| `--pre-lp-propagation-bounds` | off | on, off: the node LP and the children also get the bounds that this finds for integer columns |
| `--inherit-bounds` | on | on, off |
| `--tree-presolve` | on | on, off |
| `--tree-presolve-max-depth` | 24 | depth |
| `--tree-presolve-min-frac` | 8 | fractional columns |
| `--tree-presolve-depth-frequency` | 3 | depth interval |
| `--clique-table` | on | on, off; `--clique-max-binaries` |
| `--node-clique-propagation` | on | on, off: propagate cliques before the node LP |
| `--cutoff-probing` | on | on, off |

## Conflict analysis

The branching bounds $\ell_1, \dots, \ell_k$ on the path to an infeasible node cannot all hold:

$$
\neg (\ell_1 \wedge \ell_2 \wedge \dots \wedge \ell_k).
$$

```{pcode}
\begin{algorithm}
\caption{Learning and using path conflicts}
\begin{algorithmic}
\If{every bound of some conflict $C$ in the pool holds at the node}
  \State prune the node before its LP and set the age of $C$ to 0
\EndIf
\If{the node is infeasible by its bounds, by propagation or by its LP}
  \State $C \gets$ the branching bounds on the path to the node
  \State keep only the tightest bound per column and side in $C$
  \State add $C$ to the pool and raise the conflict score of its columns
\EndIf
\State age the pool and drop conflicts that are too old
\end{algorithmic}
\end{algorithm}
```

- Conflicts prune nodes, tighten bounds and steer branching. They add no rows to the LP.
- A node pruned because its LP reached the incumbent's value teaches no conflict by default.
- By default the pool holds 512 conflicts and drops one after 64 nodes without use. Where propagation proves a node infeasible, a shorter conflict is learned from its reasons, as in [conflict analysis](https://doi.org/10.1016/j.disopt.2006.10.006); it may hold bounds that propagation set, not only those of the branching.

| Name | Default | Options |
|---|---|---|
| `--conflicts` | on | on, off |
| `--bound-conflict-learning` | on | on, off |
| `--conflict-replay` | off | on, off: where a conflict rests on a bound of `--inherit-bounds`, propagate the node again without those and learn from that |
| `--node-propagation-loop` | on | on, off: before a node's LP, propagate rows and learned conflicts in turn until neither tightens a bound, and keep the integer bounds |
| `--conflict-max-age` | 64 | nodes without use after which a conflict goes, `none` for no limit |
| `--conflict-pool-size` | 512 | the most conflicts held |
| `--conflict-ray-shortening` | off | on, off |
| `--conflict-back-off` | off | on, off: learn at fewer nodes while conflicts prune and tighten little |
| `--conflict-lp-proofs` | off | on, off |
| `--reconvergence-cuts` | off | on, off |
| `--conflict-restart-threshold` | 0 | 0 for no restarts |

## Primal heuristics

Most of the effort goes into sub-MIPs: the model with the cutoff $c^\top x < c^\top x^*$ and the integer columns $I$ held to a neighbourhood $N$ of an LP point $\bar x$ and the incumbent $x^*$.

$$
\begin{aligned}
N_{\mathrm{RENS}} &= \{ x : \lfloor \bar x_j \rfloor \le x_j \le \lceil \bar x_j \rceil, \; j \in I \}, \\
N_{\mathrm{RINS}} &= \{ x : x_j = x^*_j \text{ if } \bar x_j = x^*_j, \; j \in I \}.
\end{aligned}
$$

- The fixing rate is the share of the integer columns still open that a neighbourhood fixes.
- RENS and RINS fix further columns in a dive, solving an LP at each step, up to a fixing rate of 60% at first; later calls adapt the rate to earlier results.
- The reduced-cost sub-MIP keeps $x$ within the bounds that the root's reduced costs give under a cutoff $\theta$. It lowers $\theta$ up to a fixing rate of 50%, and is skipped below 30%.
- A sub-MIP has the cuts, reductions and branching rule of a whole solve, but no tableau cuts, no clique table above 2000 binary columns, and none of the four parts of the tree search that are on together. Its root cuts may use 1% of the work of the search so far, and at least a small fixed amount.

With $H$ the LP iterations spent on sub-MIPs, each scaled by the share of columns left open, and $N_{\mathrm{LP}}$ those of the whole solve:

```{pcode}
\begin{algorithm}
\caption{When the heuristics run}
\begin{algorithmic}
\State $x^* \gets$ feasibility jump on the presolved model
\State if there is no $x^*$, $x^* \gets$ LocalMIP on the presolved model
\State solve the root LP with cuts for $\bar x$, and round $\bar x$
\State if $\bar x$ has at most 12 fractional and 96 integer columns, run the small LP heuristics
\If{$\bar x$ is fractional}
  \State reduced-cost sub-MIP, then RENS sub-MIP, each if there is no $x^*$ or $H < 0.05 N_{\mathrm{LP}} + 10^4$
\EndIf
\For{each node of the tree, once there is an $x^*$}
  \State RINS sub-MIP, at least $100 \cdot 2^r$ nodes after the last, $r$ its failures in a row, if $H$ is within about 5\%
  \State linked-columns sub-MIP, at least 100 nodes after the last, under the same limit on $H$
\EndFor
\end{algorithmic}
\end{algorithm}
```

| Heuristic | When | What it does |
|---|---|---|
| [Feasibility jump](https://doi.org/10.1007/s12532-023-00234-8) | before the root LP, for at most 3 seconds or a quarter of the time left; again after the cuts | moves one column at a time to reduce the row violations, without an LP |
| [LocalMIP](https://doi.org/10.4230/LIPIcs.CP.2024.19) | after that jump, when it found no point, for at most 5 seconds or a quarter of the time left | moves one column at a time, with weights on the violated rows and on the objective, without an LP |
| Roundings | after the cuts | round $\bar x$ to the nearest integers, by shifts, at random, along cliques, or with propagation; one version solves an LP for the continuous columns |
| [Feasibility pump](https://doi.org/10.1007/s10107-004-0570-3), RENS LP | small root, no incumbent | a few short LPs, then rounding |
| [Local branching](https://doi.org/10.1007/s10107-003-0395-5), crossover, proximity | small root, with an incumbent | one short LP near $x^*$, then rounding; local branching adds $\sum_j \lvert x_j - x^*_j \rvert \le k$ over the binaries, $k = 8, 16, 24$ |
| 1-opt, 2-opt | after the cuts, with an incumbent | move one or two integer columns of $x^*$ by 1 |
| Reduced-cost and [RENS](https://doi.org/10.1007/s12532-013-0060-9) sub-MIPs | after the roundings, also without an incumbent | branch-and-cut on the neighbourhood, at most 200 nodes |
| RINS LP | in a tree on several threads, with an incumbent, at least 64 nodes after the last | one short LP on $N_{\mathrm{RINS}}$, then rounding |
| [RINS](https://doi.org/10.1007/s10107-004-0518-7) sub-MIP | in a tree on one thread, with an incumbent | branch-and-cut on $N_{\mathrm{RINS}}$ at the node's LP point |
| Linked-columns sub-MIP | in a tree on one thread, with an incumbent | branch-and-cut with the integer columns nearest to a drawn one over the rows left free, and the others fixed at $x^*$ |

| Name | Default | Options |
|---|---|---|
| `--pre-root-fj` | on | on, off |
| `--pre-root-local-mip` | on | on, off |
| `--pre-root-local-mip-improve` | off | on, off; on starts LocalMIP from the best point too |
| `--pre-root-set-search` | off | on, off; on runs a [local search](https://arxiv.org/abs/1604.08448) on set covering and partitioning models |
| `--root-feasjump-restarts` | 4 | passes after the cuts, 0 to 4 |
| `--root-lp-rounding-iterations` | 10000 | LP iterations; 0 for none |
| `--root-heur-max-int-inf` | 12 | fractional columns |
| `--root-heur-max-int-vars` | 96 | integer columns |
| `--root-submip` | on | on, off; off also turns off `--submip-rins` and `--submip-rows` |
| `--submip-rins` | on | on, off |
| `--submip-rows` | on | on, off |
| `--submip-defaults-share` | 0.01 | share of the work so far that a sub-MIP's root cuts may use; 0 gives sub-MIPs a plain cut loop, fewer reductions and a simpler branching rule |
| `--submip-stall-nodes` | 12 | nodes in a row without a better estimate; 0 for no limit |
| `--seed` | 1 | seed of the heuristics |

## Parallel search

With $p$ threads, the deterministic mode takes up to $p$ nodes at a time from one queue $Q$ and applies their results in a fixed order.

```{pcode}
\begin{algorithm}
\caption{Deterministic tree search on $p$ threads}
\begin{algorithmic}
\State solve the root on one thread and put its children in $Q$
\While{$Q \ne \emptyset$ and the gap is above its tolerance}
  \State take the first $k = \min \{ p, |Q| \}$ nodes of $Q$
  \State process them in parallel, with $z^*$ and the pseudocosts as they are now
  \For{each of the $k$ nodes, in the order taken}
    \State update the pseudocosts
    \State update $x^*$ and $z^*$ if the node gave a better point
    \State add the node's children to $Q$
  \EndFor
\EndWhile
\end{algorithmic}
\end{algorithm}
```

- The default is one thread. More need a build with oneTBB, which the Python package is not, and are capped at the machine's logical processors. Without oneTBB a higher `--threads` gives a warning, and the search is the one of a single thread.
- The deterministic mode repeats its search at the same number of threads, unless a time limit ends it. Another number of threads searches another tree.
- In the opportunistic mode a thread takes its next node as soon as it is free and sees the newest incumbent and pseudocosts, so runs differ. A thread that finds $Q$ empty stops, unless `--persistent-tree-workers` is given.
- Each thread has its own LP, with the model's rows but not the root cuts. By default, more than one thread also means no conflict learning, no new cuts at tree nodes, no dives for a first incumbent, the RINS LP in place of the sub-MIPs in the tree and no removal of slack root cuts, and no tree presolve in the deterministic mode.

| Name | Default | Options |
|---|---|---|
| `--threads` | 1 | number of threads |
| `--parallel-mode` | `deterministic` | `deterministic`, `opportunistic` |
| `--persistent-tree-workers` | off | flag, opportunistic mode |
| `--deterministic-tree-presolve` | off | flag |
| `--parallel-conflicts` | off | flag |
| `--parallel-root-cuts` | off | flag |
| `--parallel-strong-branching` | off | flag: idle threads probe branching columns |
| `--portfolio-arms` | 0 | number of differing searches of the tree; 0 for one |

## Final checks

A MIP's final point is tested on the model as loaded, before presolve; for an LP, see [presolve](#presolve). Every row, bound and integrality condition must hold to $10^{-6}$:

$$
\begin{aligned}
L - 10^{-6} &\le A x \le U + 10^{-6}, \\
l - 10^{-6} &\le x \le u + 10^{-6}, \\
|x_j - \mathrm{round}(x_j)| &\le 10^{-6}, \quad j \in I.
\end{aligned}
$$

```{pcode}
\begin{algorithm}
\caption{Check of a MIP's final point}
\begin{algorithmic}
\State map the point of the presolved model back to $x$
\If{$x$ holds in the loaded model}
  \Return $x$
\EndIf
\State fix $x_j$ to $\mathrm{round}(x_j)$ for $j \in I$ and solve the loaded model's LP for $\hat x$
\If{$\hat x$ holds, and is within the gap tolerance if the status is optimal}
  \Return $\hat x$
\EndIf
\State solve the loaded model without presolve in the time and nodes left
\Return its point, or $\hat x$ if $\hat x$ holds and is better
\end{algorithmic}
\end{algorithm}
```

- The tolerance is absolute and in the units of the model.
- Each incumbent found in the search passes the same test on the model being searched.
- If the second solve has no time or nodes left, the status is the limit reached, not optimal.

| Name | Default | Options |
|---|---|---|
| `--exact-refine-off`, `--exact-refine-auto`, `--exact-refine-on` | off | one of the three; checks the root LP's solution |
| `--exact-warning-tol` | 1e-7 | tolerance |
| `--exact-cert-tol` | 1e-8 | tolerance |

## Tolerances

| Tolerance | Default | What it decides |
|---|---|---|
| LP feasibility, primal and dual | 1e-7 | When the dual simplex stops: the largest violation of a bound or row, and of a reduced cost's sign, in the scaled LP. Fixed. |
| LP check in the model's units | 1e-6 | An optimal point that misses a row or bound by more is solved on without scaling. Fixed. |
| LP final clean-up | 1e-9 | An LP's last pivots hold it to this, for at most 500 iterations each for primal and dual; not on a MIP. `--dual-final-primal-tol`, `--dual-final-dual-tol`; 0 turns it off. |
| Feasibility of a MIP solution | 1e-6, absolute | Whether a point is accepted: largest violation of a row or bound. Fixed. |
| Integrality | 1e-6, absolute | Largest distance of an integer column from an integer, in an accepted point and when branching. Fixed. |
| Row slack in propagation | 1e-8, relative to the row's magnitude | Whether a row proves a node infeasible. It does not decide what is accepted. Fixed. |
| MIP gap | 1e-4, relative | The search stops once the gap is below it. `--gap-tol`; in Python `gap_tolerance` and `set_gap_tolerance`. |
| Pruning | 1e-6, absolute | A node is dropped unless it can improve the incumbent by more. Fixed; with `--objective-integrality` the next grid point counts instead. |
| Barrier | 1e-8, relative | When the interior point method stops: primal and dual infeasibility and duality gap. The crossover then holds bounds to 1e-7 and reduced costs to 1e-9. `primal_dual_tol` in C++. |
| PDLP | 5e-5, relative | When PDLP stops: primal and dual residual and duality gap. `primal_tol`, `dual_tol` and `optimality_tol` in C++; `--pdlp-opt-norm` sets the norm. |
| PDLP polishing | 1e-8, relative | Target for the two residuals in the extra iterations after PDLP stops; if missed, the first point stands. |

With $z^*$ the incumbent's objective and $z_b$ the best bound, the gap is

$$
\frac{|z^* - z_b|}{\max(1, |z^*|)}.
$$

- For $|z^*| \le 1$ the gap is absolute. There is no separate option for an absolute gap.
- If all objective values lie on a grid, $z_b$ is first rounded up to it.
- `Optimal` means within the gap tolerance. With `--gap-tol 0` the search ends only when no open node is left.
- The 1e-6 tolerances do not scale with the model. If smaller differences matter in a row or in the objective, rescale it.
