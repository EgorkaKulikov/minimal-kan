# src/basis
* `generating.py` содержит абстрактный класс `GeneratingFunction`, отвечающий за генерацию базисных функций. (Наследюется от `nn.Module`). Все семейства являются наследниками этого класса. Содержит основные методы для работы с семействами:
  * `phi(self, t: Tensor, deriv: int = 0)` вычисляет базисные функции семейства. По дефолту не реализован. `t: Tensor` - тензор точек, где вычисляется `phi`. `deriv` - порядок производной (0 = $\phi(t)$, 1 =  $\phi'(t)$, 2 = $\phi''(t)$)
  * `wronskian_bound(self, lo: float, hi: float)` вычисляет нижнюю границу вронскиана на интервале $[lo, hi]$. Возвращает упорядоченную двойку (Знак $W$, нижняя оценка $|W|$).
  * `wronskian_log_bound(self, lo: float, hi: float)` вычисляет логорифм нижней границы вронсиана на интервале $[lo, hi]$. Возвращает упорядоченную двойку (Знак $W$, нижняя оценка $\log|W|$)
  * `step_check(self, h_max: float)` проевряет существует ли базис. Для некторых семйеств ненулевой вронскиан не гарантирует это, например, тригонометрическое семейство.
  * `def kernels(self, l: Tensor, r: Tensor, u: Tensor, v: Tensor, deriv: int)` считает ядра по определнию. Вся математика в [basis-algorithm.md](../algorithms/basis-algorithm.md). Так же отедльно расчитываются ядра для инваринтных семейств относительно сдвига. `l: Tensor` - левые границы интервалов $x_j$. `r: Tensor` - правые границы интервалов $x_{j + 1}$. `u: Tensor` - локальная координата от левого края ($u=t-l$). `v: Tensor` - локальная координата от правого края ($v=r-t$). `deriv: int` - порядок производной.
  * `chain_column(self, s0: Tensor, g: Tensor)` вычисляет стобец цепочки по определнию из [basis-algorithm.md](../algorithms/basis-algorithm.md). `s0: Tensor` - расстояние от начала локальных координат $с$ до узла $x_{j+1}$, $s_0=x_{j+1}-c$, `g: Tensor` - длина следующего интервала $h = h_{j+1} = x_{j+2} - x_{j+1}$. 
  * `extra_repr(self)` возвращает строку, подробно описывающую семйество.
  * `shape_params(self)` возвращает словарь с названием парметров.
  * `is_trainable(self)` возвращает тренируемо ли семейство.
  * `scale(self)` возвращает характерный масштаб семейства $\lambda$.
  
  Также в `generating.py` реализованы три семейства:
   * `Poly` $(1, t, t^2)$ (квадратичные сплайны)
   * `Trig` $(1, sin gt, cos gt)$ (тригонометрическое)
   * `Custom` пользовательское семейство, куда нужно передать $\rho, \sigma$ и их производные.
* `_families.py` содержит реализацию экспоненциальных сейместв `Hyp`, `ExpPair`, `TExp`, `ExpTrig`. Более подробно про математику в [basis-algorithm.md](../algorithms/basis-algorithm.md). 
  
  Также в этой файле реализована вспомогательная функция `_em1z`, вычисляющая $e^z - z - 1$. В случае если $|z| < 1$ значение вычисляется с помощью ряда тейлора и схемы горнера, иначе используются стандартные функции. Это сделана для ттого, чтобы не потерять точность при маленьки значениях $z$.
* `_local.py` содержит хорошо обусловленные локальные реперы (frames) тригонометрического и гиперболического пространств, а также экспоненциальные семейства в разделённо-разностных реперах: `LocalTrig`, `LocalHyp`, `ExpRates` (EP), `DampedTrig` (ET). Вся математика и основная идея в [basis-algorithm.md](../algorithms/basis-algorithm.md).

  Пороговые константы:
  * `_SERIES_X = 0.5` — порог по $|x| = |\lambda t|$: ниже него вместо замкнутых форм берутся ряды Тейлора.
  * `_NTERMS = 10` — число членов ряда Тейлора.
  * `_EXP_SERIES_H = 0.02` — порог по $\lambda h$ для EP/ET: на интервалах короче него ядра считаются через ряды (обычные разделённые разности теряют $\sim \varepsilon/(\lambda h)$, выше порога ошибка $\le 2\cdot10^{-14}$), на более длинных замкнутые формы сохраняются побитово.

  Вспомогательные функции:
  * `_series(x2: Tensor, coefs)` — схема Горнера для многочлена от $x^2$ с коэффициентами `coefs`.
  * `_S(x: Tensor, hyp: bool)` и `_C(x: Tensor, hyp: bool)` — устойчивые при малых $|x|$ функции $S(x) = \frac{x\cos x - \sin x}{x^3}$ и $C(x) = \frac{x\sin x - 2(1 - \cos x)}{x^3}$ (при `hyp = True` — гиперболические аналоги). При $|x| < 0.5$ считаются рядом, иначе — замкнутой формой, причём $2(1-\cos x)$ заменяется на $4\sin^2(x/2)$, чтобы не терять точность. Нужны для производных по параметру формы.
  * `_grad_via_series(direct, series, small)` — трюк «значение из замкнутой формы, градиент из ряда»: возвращает `direct.detach() + (series - series.detach())` там, где `small`. Значение совпадает с замкнутой формой побитово, а autograd дифференцирует ряд, в котором нет сокращения. Это нужно потому, что прямое дифференцирование $\sin(\gamma t)/\gamma$ по $\gamma$ даёт $\frac{x\cos x - \sin x}{\gamma^2}$ и теряет точность как $\varepsilon/(\gamma t)^2$ — дефект классического репера переезжает в производную по параметру формы.
  * `local_frame_phi(g: Tensor, t: Tensor, deriv: int, hyp: bool)` — $\varphi^{(deriv)}(t)$ репера $(1,\, s(\lambda t)/\lambda,\, 2s^2(\lambda t/2)/\lambda^2)$, где $s = \sin$ при `hyp = False` и $s = \sinh$ при `hyp = True`. Значения — замкнутые формы, градиенты по $g$ и $t$ при $|\lambda t| < 0.5$ берутся из рядов через `_grad_via_series`. Публичная функция (входит в `__all__`).
  * `trig_kernel_stable(g: Tensor, w: Tensor, d: int)` — ядро семейства $T_\gamma$: $\frac{2\sin^2(\gamma w/2)}{\gamma^2}$, $\frac{\sin \gamma w}{\gamma}$, $\cos\gamma w$ при `d` $= 0, 1, 2$ соответственно. Тот же приём с градиентами. Используется классом `Trig` из `generating.py` (в `__all__` не входит).
  * `_phi1_dd(z1: Tensor, z2: Tensor)` — разделённая разность $[z_1, z_2]\varphi_1$ функции $\varphi_1(z) = \frac{e^z - 1}{z} = \sum_k \frac{z^k}{(k+1)!}$ при малых $|z|$. Считается как $\sum_{k\ge1} \frac{h_{k-1}(z_1,z_2)}{(k+1)!}$, где $h_k$ — полные однородные симметрические многочлены ($h_0 = 1$, $h_k = z_2 h_{k-1} + z_1^k$).
  * `_phi1_complex(z: Tensor)` — та же $\varphi_1(z)$ для комплексного $z$ (схема Горнера), нужна для ET.
  * `_param(module, name, val, dtype, trainable)` — регистрирует параметр как `nn.Parameter` (если `trainable`) или как буфер. Аналог `GeneratingFunction._reg`, но вынесен наружу, чтобы вызывать для нескольких параметров.

  Также в `_local.py` реализованы семейства:
  * `_LocalFrame` — приватный общий базовый класс `LocalTrig` / `LocalHyp`. Атрибуты: `hyp` (тригонометрические функции или гиперболические), `_name` / `_names` (имя параметра формы), `shift_invariant = True`.
    * `__init__(self, lam: float, trainable: bool = False, dtype=torch.float64)` — требует $\lambda > 0$.
    * `phi(self, t, deriv=0)` — делегирует в `local_frame_phi`.
    * `dphi_ds(self, t: Tensor, deriv: int, name: str)` — аналитическая производная $\partial_s \varphi^{(deriv)}(t)$ по параметру формы, `deriv` $\in \{0, 1\}$. Это вход $d_s\varphi$ для eq:ds-omega (paper M, P5). Компоненты выражаются через `_S` и `_C$: $\partial_\lambda[s(\lambda t)/\lambda] = \lambda t^3 S(x)$, $\partial_\lambda[2s^2(\lambda t/2)/\lambda^2] = t^3 C(x)$.
    * `wronskian_bound(self, lo, hi)` возвращает `(1, 1.0)`: в этом репере $W = \cos^2 x \pm \sin^2 x \equiv 1$ независимо от $\lambda$. Вронскиан проверяется именно в локальной координате $u$, а не в глобальном $t$ — там $\sinh/\cosh$ глобального репера переполняются и численная проверка отвергает допустимые $\kappa h$ (review NU-02).
  * `LocalTrig` — $T_\gamma$ в репере $(1,\, \sin(\gamma u)/\gamma,\, 2\sin^2(\gamma u/2)/\gamma^2)$, то же пространство, что у `Trig`. `family = "T"`, параметр `gamma`.
    * `step_check(self, h_max)` — то же правило допустимости, что у `Trig`: $\gamma h_{\max} \le 2\pi -$ `GH_MARGIN` ($= 0.05$).
  * `LocalHyp` — $H_{\kappa,\kappa}$ в репере $(1,\, \sinh(\kappa u)/\kappa,\, 2\sinh^2(\kappa u/2)/\kappa^2)$. `family = "H"`, параметр `kappa`. Свойства `p` и `q` — read-only алиасы на `kappa`, чтобы код, написанный под `Hyp`, работал без изменений.
  * `ExpRates` (EP) — $V = \mathrm{span}\{1, e^{l_1 t}, e^{l_2 t}\}$, $l_1 \ne l_2$, оба ненулевые, знаки любые. Репер разделённых разностей: $f_1(u) = \frac{e^{l_1 u}-1}{l_1} \sim u$, $f_2(u) = \frac{1}{l_2 - l_1}\left(\frac{e^{l_2 u}-1}{l_2} - \frac{e^{l_1 u}-1}{l_1}\right) \sim u^2/2$. Вронскиан $W = e^{(l_1+l_2)t} \ne 0$ всюду. `family = "EP"`.
    * `phi(self, t, deriv=0)` — все «экспонента минус единица» берутся через `torch.expm1`.
    * `dphi_ds(self, t, deriv, name)` — производная по параметру формы, `name` — `"l1"` или `"l2"`, `deriv` $\in \{0,1\}$.
    * `_stable(self, w, h, d, generic)` — при $\max(|l_1|,|l_2|)\,h < 0.02$ заменяет ядро на устойчивую форму: $K = w^2 [l_1 w, l_2 w]\varphi_1$ при `d = 0` и $K' = e^{l_1 w}\frac{e^{(l_2-l_1)w}-1}{l_2-l_1}$ при `d = 1`; при `d = 2` остаётся `generic`. Обычная разделённая разность теряла точность как $\varepsilon/(\lambda h)$ (review NU-05).
    * `kernels(self, l, r, u, v, deriv)` — сначала считает ядра общим путём (`super().kernels`), затем прогоняет через `_stable`. Для правого ядра учитывается знак $(-1)^{deriv}$: в `_stable` передаётся $-v$, а результат домножается на $(-1)^{deriv}$.
    * `wronskian_log_bound(self, lo, hi)` — $\log|W| = (l_1+l_2)t$ линейна по $t$, поэтому минимум достигается на конце: `(1, min(s*lo, s*hi))`, где $s = l_1 + l_2$.
  * `DampedTrig` (ET) — $V = \mathrm{span}\{1, e^{-\mu t}\cos\gamma t,\ e^{-\mu t}\sin\gamma t\}$, $\gamma > 0$, $\mu$ любое. Репер: $\rho(u) = e^{-\mu u}\cos\gamma u - 1$, $\sigma(u) = e^{-\mu u}\sin\gamma u$, причём $\rho$ считается как `expm1(-mu*t)*cos - 2*sin(gamma*t/2)**2` — без сокращения. Вронскиан $W = \gamma(\mu^2+\gamma^2)e^{-2\mu t}$. `family = "ET"`.
    * `phi(self, t, deriv=0)` и `dphi_ds(self, t, deriv, name)` — `name` — `"mu"` или `"gamma"`, `deriv` $\in \{0,1\}$.
    * `_stable(self, w, h, d, generic)` — при $\sqrt{\mu^2+\gamma^2}\,h < 0.02$ берёт $K = (\mu^2+\gamma^2)\,w\,\mathrm{Im}\,\varphi_1(rw)$ и $K' = (\mu^2+\gamma^2)e^{-\mu w}\sin\gamma w$, где $r = -\mu + i\gamma$. В общем виде $K = -\gamma\rho - \mu\sigma$, и при малых $w$ члены порядка $O(w)$ сокращаются, отсюда потеря $\varepsilon/(\lambda h)$ (review NU-05).
    * `kernels(self, l, r, u, v, deriv)` — устроено так же, как у `ExpRates`.
    * `wronskian_log_bound(self, lo, hi)` — $\log|W| = \log(\gamma(\mu^2+\gamma^2)) - 2\mu t$, минимум в точке $\max(\mu\,lo, \mu\,hi)$.
    * `step_check(self, h_max)` — делегирует в `_undamped_step_check` из `_families.py`: в незатухающем случае ($|\mu| h_{\max} <$ `GH_MARGIN`) применяется правило `Trig` по $\gamma$.

  Семейство TE $(1, t, e^{-\lambda t})$ в локальном (разделённо-разностном) репере здесь сознательно не реализовано.
* `_phi.py`
* `checks.py`
* `grid.py`
* `refernce.py`
* `spline.py`