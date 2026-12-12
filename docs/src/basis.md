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
* `_families.py` содержит реализацию экспоненциальных сейместв `Hyp`, `ExpPair`, `TExp`, `ExpTrig`, точную при больших $\lambda h$. Более подробно про математику в [basis-algorithm.md](../algorithms/basis-algorithm.md). 
  
  Также в этой файле реализована вспомогательная функция `_em1z`, вычисляющая $e^z - z - 1$. В случае если $|z| < 1$ значение вычисляется с помощью ряда тейлора и схемы горнера, иначе используются замкнутая форма. Это сделана для ттого, чтобы не потерять точность при маленьки значениях $z$.
* `_local.py` содержит реализацию тех же семейств, что и `_families.py`, однако используются другие численные методы, благодаря чему они точнее на малых $\lambda h$. 

  Пороговые константы:
  * `_SERIES_X = 0.5` — порог по $|x|$: если число выше порого, то значение считается напрямую, используя замкнутую форму. Если число ниже порога, то используется ряд Тейлора. 
  * `_NTERMS = 10` — число членов ряда в ряде Тейлора.
  * `_EXP_SERIES_H = 0.02` — порог по $\lambda h$ для `ExpPair`/`ExpTrig`: на интервалах меньше него ядра считаются через ряды.

  Вспомогательные функции:
  * `_series(x2: Tensor, co`_grad_via_series(direct, series, small)`efs)` вычесляет многочлен от $x^2$ схемой Горнера с коэффициентами `coefs`.
  * `_S(x: Tensor, hyp: bool)` и `_C(x: Tensor, hyp: bool)` вычисляют $S(x) = \frac{x\cos x - \sin x}{x^3}$ и $C(x) = \frac{x\sin x - 2(1 - \cos x)}{x^3}$. (при `hyp = True` — гиперболические аналоги). При $|x| < 0.5$ считаются рядом, иначе — по определению.
  *  `_grad_via_series(direct: Tensor, series: Tensor, small: Tensor)` — функция, которая изменяет путь вычисления градиентов: при малых $x$ через ряд, а при больших через замкунтую форму, при этом сам `direct` не изменяется.
  * `local_frame_phi(g: Tensor, t: Tensor, deriv: int, hyp: bool)` вычисляет $\varphi^{(deriv)}(t)$ для $\varphi(t) = (1,\, \sin(\lambda t)/\lambda,\, 2\sin^2(\lambda t/2)/\lambda^2)$ (При `hyp = True` гиперболический синус), используя ряды при малых значениях и перенаправляя вычисление градиентов.
  * `trig_kernel_stable(g: Tensor, w: Tensor, d: int)` ядро семейства `Trig` и его первые две производные, перенапрвляя вычисление градиентов.
  * `_phi1_dd(z1: Tensor, z2: Tensor)` вычисляет $\frac{\varphi_1(z_1) - \varphi_1(z_2)}{z_1 - z_2}$ при малых модулях $|z_1|, |z_2|$, где $\varphi_1(z)=\frac{e^z-1}{z}$
  * `_phi1_complex(z: Tensor)` та же $\varphi_1(z)$ для комплексных $z$.
  * `_param(module, name, val, dtype, trainable)` — регистрирует параметр как `nn.Parameter` (если `trainable`) или как буфер.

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
  
* `_phi.py`
* `checks.py`
* `grid.py`
* `refernce.py`
* `spline.py`