# Basis evaluation algorithm

How `minimal_kan.basis` evaluates minimal splines on an arbitrary grid,
how `minimal_kan.fit.qi` constructs quasi-interpolation, and how `minimal_kan.nn` assembles a layer. Implementation:
`src/minimal_kan/basis/` (`generating.py`, `_families.py`, `spline.py`), `src/minimal_kan/fit/qi.py`,
`src/minimal_kan/nn/layer.py`.

## General order

For m other than two, extend both ends by m−1 steps to obtain the interior
knots of every support meeting the domain. For polynomials, `basis/higher.py`
evaluates the m+1 local values by Cox–de Boor. For derivative d, use the
derivative recurrence in the last d stages. Chain coordinates use the update
eᵣ ← eᵣ + u eᵣ₋₁ for each shifted knot u.

For a general vector, compute the knot normals and normalized chain described
in [the mathematics](../math.md). Apply the two expansions of
[Makarov (5.13)](https://github.com/user-attachments/files/36377866/makarov2011.3.pdf)
by triangular substitution. Start with residual R = φ⁽ᵈ⁾(t) independently from each side.
From the rightmost active column descend through j = k, k−1, … using i = j.
From the leftmost ascend through j = k−m, k−m+1, … using i = j+m+1.
At each step take ωⱼ⁽ᵈ⁾ = (dᵢ · R)/(dᵢ · aⱼ) and subtract aⱼ ωⱼ⁽ᵈ⁾ from R.
Stop each expansion at the middle, computing each column once.

For theta, subdivide every interval into m parts. On each clipped support solve
the transposed local collocation system for the minimum-norm weights extracting
its coefficient. If clipping causes excessive residuals, widen the boundary stencil
up to m+1 cells. Check the resulting left inverse on the whole grid. Refinement
uses at least m+1 interior samples per new interval. The following sections
describe the specialized quadratic implementation.

## 1. Quadratic minimal-spline basis via interval kernels

Generating space $V=\operatorname{span}\{1,\rho,\sigma\}$, $W\ne0$.
Grid $x_{-1}<x_0<\dots<x_n<x_{n+1}$, $h_k=x_{k+1}-x_k$, $I_k=[x_k,x_{k+1}]$,
with exterior steps $h_{-1}=h_0$, $h_n=h_{n-1}$ (nodes $x_{\pm2}$ on $[a,b]$ are not needed).

For each interval $I=[l,r]$, $h=r-l$, $u=t-l$, $v=r-t$:
- **left kernel** $K_L\in V$: $K_L(0)=K_L'(0)=0$ (a double zero at $l$), as a function of $u$;
- **right kernel** $K_R\in V$: a double zero at $r$, as a function of $v$, with derivatives with respect to $v$;
- each kernel may be normalized by an arbitrary positive factor, constant
  on the interval (chosen to prevent overflow).

Write $P_k=K_L(h_k)$, $P_k'=K_L'(h_k)$, $Q_k=K_R(h_k)$, $Q_k'=K_R'(h_k)$
for the kernels of interval $I_k$. On $I_k$, $k=0..n-1$, the nonzero functions are
$\omega_{k-2},\omega_{k-1},\omega_k$:
$$\omega_k=\frac{K_L(u)\,Q_{k+1}'}{P_kQ_{k+1}'+P_k'Q_{k+1}},\qquad
\omega_{k-2}=\frac{K_R(v)\,P_{k-1}'}{Q_kP_{k-1}'+Q_k'P_{k-1}},\qquad
\omega_{k-1}=1-\omega_k-\omega_{k-2}.$$
Derivatives with respect to $t$: $\partial_t^d\omega_k\propto K_L^{(d)}(u)$,
$\partial_t^d\omega_{k-2}\propto(-1)^dK_R^{(d)}(v)$, $\partial_t^d\omega_{k-1}=-(\dots)$.

**Relation to the determinant definition.**
$\mathbf d_j\cdot\boldsymbol\varphi(t)=\det(\varphi_j,\varphi_j',\varphi(t))$ is an
element of $V$ with a double zero at $x_j$; $\mathbf a_j^N$ lies on the tangents at
$x_{j+1}$ and $x_{j+2}$, hence $\mathbf a_j^N=\varphi(x_{j+1})+\beta^-_{j+1}\varphi'(x_{j+1})$,
$\beta^-_k=Q_k/Q_k'$, $\beta^+_k=P_k/P_k'$. Substitution into (wj_left)/(wj_right)
gives the formulas above; the middle function follows from partition of unity ($1\in V$).
The formulas are homogeneous of degree zero in the normalization of each interval kernel.
Agreement with the definition is checked against the mpmath reference (`minimal_kan.basis.reference`,
`tests/library/basis/test_basis_package.py`).

**Approximation identities (for reproduction tests):**
$\sum_j[\mathbf a_j^N]_i\,\omega_j=\varphi_i$, $\mathbf a_j^N=\varphi(x_{j+1})+(Q_{j+1}/Q'_{j+1})\varphi'(x_{j+1})$.

## 2. Family kernels (local coordinates, evaluation only inside the interval)

$\varphi_k(z)=\sum_{m\ge0}z^m/(m+k)!$ (exponential-integrator functions),
$e^{-s}\varphi_k(z)$ is evaluated by a series for $|z|<1$ and explicitly for $|z|\ge1$;
$s$ is the interval normalization ($s\ge\operatorname{Re}z$ ⇒ no overflow).

| Family | $V$ | $K_L(u)$ | $K_R(v)$ | $K_R$ normalization |
|---|---|---|---|---|
| B | $1,t,t^2$ | $u^2/2$ | $v^2/2$ | 1 |
| T$_\gamma$ | $1,\sin\gamma t,\cos\gamma t$ | $2\sin^2(\gamma u/2)/\gamma^2$ | same expression in $v$ | 1 |
| H$_{\varkappa,\varkappa}$ | $1,\operatorname{sh},\operatorname{ch}$ | $\tfrac12e^{\varkappa(u-h)}\operatorname{expm1}(-\varkappa u)^2/\varkappa^2$ | same expression in $v$ | $e^{-\varkappa h}$ (both) |
| TE$_\lambda$ | $1,t,e^{-\lambda t}$ | $u^2\varphi_2(-\lambda u)$ | $v^2e^{-\lambda h}\varphi_2(\lambda v)$ | $e^{-\lambda h}$ |
| EP$_{p,q}$, $0<p<q$ | $1,e^{-pt},e^{-qt}$ | $u^2\frac{q\varphi_2(-qu)-p\varphi_2(-pu)}{q-p}$ | $v^2e^{-qh}\frac{q\varphi_2(qv)-p\varphi_2(pv)}{q-p}$ | $e^{-qh}$ |
| ET$_{\alpha,\beta}$ | $1,e^{-\alpha t}\cos\beta t,e^{-\alpha t}\sin\beta t$ | $u^2\operatorname{Im}(r\varphi_2(ru))/\beta$, $r=-\alpha+i\beta$ | $v^2e^{-\alpha h}\operatorname{Im}(\tilde r\varphi_2(\tilde rv))/\beta$, $\tilde r=\alpha+i\beta$ | $e^{-\alpha h}$ |
| H$_{p,q}$, $p\ne q$; CUSTOM | arbitrary | $\det(\varphi(l),\varphi'(l),\varphi(l+u))$ | $\det(\varphi(r),\varphi'(r),\varphi(r-v))$ | 1 |

Derivatives: $\frac{d}{du}[u^2\varphi_2(cu)]=u\varphi_1(cu)$, $\frac{d^2}{du^2}=e^{cu}$.
H$_{p\ne q}$ and CUSTOM without declared shift invariance use global
coordinates.

## 3. Quasi-interpolation (QI) operators

Objects: points $\tau\in\mathbb R^M$, sparse $\Lambda\in\mathbb R^{N\times M}$,
$c=\Lambda v$, $v_m\approx f(\tau_m)$. Evaluation matrix $A_{mi}=\omega_i(\tau_m)$.
- `theta`: $T_j$, $I_j$ are the nodes and interval midpoints from
  the projection-operator definition; weights solve $M_jw=e_j$,
  $M_j=(\omega_i(t))_{i\in I_j,t\in T_j}$ (numerically). $\tau$ contains nodes and midpoints, $M=2n+1$. Projector: $\Lambda A=I$.
- `interp`: $\tau=\{x_0,\bar x_0,\dots,\bar x_{n-1},x_n\}$, $M=N$, $\Lambda=A^{-1}$ (dense).
- `schoenberg`: $\tau_j$ is the midpoint of $I_{j+1}$, clipped to $[a,b]$; $\Lambda=I$.
- `nodes`: $\tau$ contains nodes ($M=n+1$), $c_j=\tfrac12(v_{j+1}+v_{j+2})$ with indices
  clipped to $[0,n]$ (local, rank $n+1<N$).

## 4. Layer

$g_{q,p}(t)=\sum_jc_{q,p,j}\,\omega^{(p)}_j(t)$ (+ optional $w^b\,\mathrm{silu}$);
`param='coef'` means trainable $c$; `param='nodal'` means trainable $v_{q,p}\in\mathbb R^M$,
$c_{q,p}=\Lambda_pv_{q,p}$. Each input $p$ has its own basis (generating function and grid).
