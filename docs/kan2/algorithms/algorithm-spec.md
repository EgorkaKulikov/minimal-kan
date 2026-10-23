# Спецификация алгоритма: библиотека `kan2` (роль 10)

Статус: `draft` (до независимой валидации роли 12). Реализация — `src/minimal_kan/kan2/`.

## 1. Базис квадратичных минимальных сплайнов через ядра интервалов

Порождающее пространство $V=\operatorname{span}\{1,\rho,\sigma\}$, $W\ne0$.
Сетка $x_{-1}<x_0<\dots<x_n<x_{n+1}$, $h_k=x_{k+1}-x_k$, $I_k=[x_k,x_{k+1}]$,
внешние шаги $h_{-1}=h_0$, $h_n=h_{n-1}$ (узлы $x_{\pm2}$ на $[a,b]$ не нужны).

Для каждого интервала $I=[l,r]$, $h=r-l$, $u=t-l$, $v=r-t$:
- **левое ядро** $K_L\in V$: $K_L(0)=K_L'(0)=0$ (двойной нуль в $l$), по $u$;
- **правое ядро** $K_R\in V$: двойной нуль в $r$, как функция $v$, производные по $v$;
- нормировка каждого ядра — произвольный положительный множитель, постоянный
  на интервале (выбирается из соображений отсутствия переполнения).

Обозначим $P_k=K_L(h_k)$, $P_k'=K_L'(h_k)$, $Q_k=K_R(h_k)$, $Q_k'=K_R'(h_k)$
(ядра интервала $I_k$). На $I_k$, $k=0..n-1$, отличны от нуля
$\omega_{k-2},\omega_{k-1},\omega_k$:
$$\omega_k=\frac{K_L(u)\,Q_{k+1}'}{P_kQ_{k+1}'+P_k'Q_{k+1}},\qquad
\omega_{k-2}=\frac{K_R(v)\,P_{k-1}'}{Q_kP_{k-1}'+Q_k'P_{k-1}},\qquad
\omega_{k-1}=1-\omega_k-\omega_{k-2}.$$
Производные по $t$: $\partial_t^d\omega_k\propto K_L^{(d)}(u)$,
$\partial_t^d\omega_{k-2}\propto(-1)^dK_R^{(d)}(v)$, $\partial_t^d\omega_{k-1}=-(\dots)$.

**Эквивалентность канону (`papers/new-kan1/src/minimal_spline_basis.py`).**
$\mathbf d_j\cdot\boldsymbol\varphi(t)=\det(\varphi_j,\varphi_j',\varphi(t))$ —
элемент $V$ с двойным нулём в $x_j$; $\mathbf a_j^N$ лежит на касательных в
$x_{j+1}$ и $x_{j+2}$, откуда $\mathbf a_j^N=\varphi(x_{j+1})+\beta^-_{j+1}\varphi'(x_{j+1})$,
$\beta^-_k=Q_k/Q_k'$, $\beta^+_k=P_k/P_k'$. Подстановка в (wj_left)/(wj_right)
даёт формулы выше; средняя функция — по разбиению единицы ($1\in V$).
Формулы однородны нулевой степени по нормировке ядра каждого интервала.
Проверка совпадения с каноном — тест регрессии против new-kan1 и эталона mpmath.

**Аппроксимационные соотношения (для тестов воспроизведения):**
$\sum_j[\mathbf a_j^N]_i\,\omega_j=\varphi_i$, $\mathbf a_j^N=\varphi(x_{j+1})+(Q_{j+1}/Q'_{j+1})\varphi'(x_{j+1})$.

## 2. Ядра семейств (локальная координата, без вычисления вне интервала — DE-7)

$\varphi_k(z)=\sum_{m\ge0}z^m/(m+k)!$ (функции экспоненциальных интеграторов),
$e^{-s}\varphi_k(z)$ вычисляется рядом при $|z|<1$ и явно при $|z|\ge1$;
$s$ — нормировка интервала ($s\ge\operatorname{Re}z$ ⇒ нет переполнения).

| Семейство | $V$ | $K_L(u)$ | $K_R(v)$ | нормировка $K_R$ |
|---|---|---|---|---|
| B | $1,t,t^2$ | $u^2/2$ | $v^2/2$ | 1 |
| T$_\gamma$ | $1,\sin\gamma t,\cos\gamma t$ | $2\sin^2(\gamma u/2)/\gamma^2$ | то же от $v$ | 1 |
| H$_{\varkappa,\varkappa}$ | $1,\operatorname{sh},\operatorname{ch}$ | $\tfrac12e^{\varkappa(u-h)}\operatorname{expm1}(-\varkappa u)^2/\varkappa^2$ | то же от $v$ | $e^{-\varkappa h}$ (обе) |
| TE$_\lambda$ | $1,t,e^{-\lambda t}$ | $u^2\varphi_2(-\lambda u)$ | $v^2e^{-\lambda h}\varphi_2(\lambda v)$ | $e^{-\lambda h}$ |
| EP$_{p,q}$, $0<p<q$ | $1,e^{-pt},e^{-qt}$ | $u^2\frac{q\varphi_2(-qu)-p\varphi_2(-pu)}{q-p}$ | $v^2e^{-qh}\frac{q\varphi_2(qv)-p\varphi_2(pv)}{q-p}$ | $e^{-qh}$ |
| ET$_{\alpha,\beta}$ | $1,e^{-\alpha t}\cos\beta t,e^{-\alpha t}\sin\beta t$ | $u^2\operatorname{Im}(r\varphi_2(ru))/\beta$, $r=-\alpha+i\beta$ | $v^2e^{-\alpha h}\operatorname{Im}(\tilde r\varphi_2(\tilde rv))/\beta$, $\tilde r=\alpha+i\beta$ | $e^{-\alpha h}$ |
| H$_{p,q}$, $p\ne q$; CUSTOM | любое | $\det(\varphi(l),\varphi'(l),\varphi(l+u))$ | $\det(\varphi(r),\varphi'(r),\varphi(r-v))$ | 1 |

Производные: $\frac{d}{du}[u^2\varphi_2(cu)]=u\varphi_1(cu)$, $\frac{d^2}{du^2}=e^{cu}$.
Для H$_{p\ne q}$ и CUSTOM без объявленной инвариантности к сдвигу — глобальные
координаты (как в new-kan1 при `shift=False`).

## 3. Квазиинтерполяционные (QI) операторы

Объект: точки $\tau\in\mathbb R^M$, разреженная $\Lambda\in\mathbb R^{N\times M}$,
$c=\Lambda v$, $v_m\approx f(\tau_m)$. Матрица вычисления $A_{mi}=\omega_i(\tau_m)$.
- `theta`: $T_j$, $I_j$ по `papers/new-01/manuscript/main.tex` §4.1
  (`eq:theta-points`, `eq:theta-system`); веса — решение $M_jw=e_j$,
  $M_j=(\omega_i(t))_{i\in I_j,t\in T_j}$ (численно, без замкнутой формулы
  `prfunc` — DE-5). $\tau$ = узлы и середины, $M=2n+1$. Проектор: $\Lambda A=I$.
- `interp`: $\tau=\{x_0,\bar x_0,\dots,\bar x_{n-1},x_n\}$, $M=N$, $\Lambda=A^{-1}$ (плотная).
- `schoenberg`: $\tau_j$ — середина $I_{j+1}$, отсечённая на $[a,b]$; $\Lambda=I$.
- `nodes`: $\tau$ = узлы ($M=n+1$), $c_j=\tfrac12(v_{j+1}+v_{j+2})$ с отсечением
  индексов на $[0,n]$ (локальный, ранг $n+1<N$ — архитектурное ограничение);
  `nodes_pinv`: $\Lambda=A^+$ (плотная, интерполирует узловые значения).
- Кубические B-сплайны: `cubic_qi3` — трёхточечные веса по узлам, точные на
  $\mathbb P_2$ через полярную форму; на равномерной сетке внутри совпадают с
  $(-1,8,-1)/6$ (точны на $\mathbb P_3$).

## 4. Слой

$g_{q,p}(t)=\sum_jc_{q,p,j}\,\omega^{(p)}_j(t)$ (+ необязательный $w^b\,\mathrm{silu}$);
`param='coef'` — обучаемые $c$; `param='nodal'` — обучаемые $v_{q,p}\in\mathbb R^M$,
$c_{q,p}=\Lambda_pv_{q,p}$. Базис по входу $p$ — свой (порождающая, сетка).
