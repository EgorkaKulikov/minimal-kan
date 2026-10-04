## 5. Гипотезы (опровержимые)
H-Q1 (Q1-a, Q3-a). K≥N, рег. нет, GD до |∇|<1e-10: coef, theta, interp,
schoenberg дают dist≤1e-8 (E=E_lsq); nodes — E≥E_lsq с разрывом, равным ошибке
приближения из F_Λ. Опровергается вариантом ранга N с dist>1e-6. Adam — по dist
в конце бюджета (Q3-c).
H-Q2 (Q3-a). (a) λmax(interp)/λmax(theta)≥3 при всех n и обоих порождающих;
(b) при GD-common порядок k_tol вариантов ранга N совпадает с порядком λmax
в ≥80 % клеток (λmin^+ фиксируется); (c) GD расходится при η=1.05·2/λmax и
сходится при 0.95·2/λmax.
H-Q3 (Q4-a, Q5-a). Проверки: GD nodal из v0=0 при K<N даёт c_R; минимизаторы
nodal+μ|Dv|^2 и coef+μR_Λ совпадают (dist≤1e-10). Гипотеза: при K<N или σ>0 E
различается между coef (c_min, μ|c|^2) и nodal (c_R, μ|v|^2, μ|Dv|^2) по
знаковому критерию с p<0.05; знак не предрешается.
H-Q4 (Q3-b), режим A: interp и nodes (AΛ=I_M) — d/|v|≤1e-13, δ≤1e-13;
theta — |Λ-A^+|>1e-8 и d/|v|>1e-8 хотя бы в одной клетке с f∉S или σ>0;
schoenberg (ΛA≠I) — δ>1e-8, т. е. v_j не значения f_v; зависимость δ от n
фиксируется без заданного порядка.

## 6. Исходы
Пара «nodal — coef» в клетке: WIN, если отношение медиан E≥2 и медиана лучшего
ниже минимума худшего; иначе PARITY; в режиме A (одна реплика) — отношение ≥2.
При E<1e-13 у любого из двух — «совпадают», без отношения (правило 7).
Различие вариантов — знаковый критерий по всем клеткам части, с p (правило 5).

## 7. Части (блок = 5 вариантов × 2 порождающих × 3 цели = 30)
Схема однофакторная от базы n=10, K=2N, σ=0, GD-own, режим A; в сравнении
меняется только параметризация.
EQ1-a (рег. нет, K≥N). A: n×опт. (9) + K∈{N,8N}×опт. (6) + σ∈{0.01,0.05}×опт.
(6) = 21×30 = 630; B: 3 опт.×5 seeds×30 = 450; порог расходимости (f2):
5×2×3×2 = 60; удвоение 108. Итого 1248 прогонов.
EQ1-b (регуляризация, минимизаторы прямым решением; при K<N «нет» — lstsq).
Настройки: K∈{0.5N,N,2N}×σ∈{0.01,0.05} при n=10 и n∈{5,20} при K=N, σ=0.01 — 8.
На пару (порождающая, цель): coef 16 (нет; |c|^2; R_Λ, D=I, 3 Λ; R_theta, D
разностная — по 3 μ), nodal 4×7 (нет; |v|^2; |Dv|^2 — по 3 μ) = 44; noise_seed
1..5: 8×6×44×5 = 10560 решений; контроль GD (Q4-a): 3 Λ×2 D×3 μ×6 = 108.
EQ1-c (K=0.5N, рег. нет). A: n×σ∈{0,0.01}×{GD-own, Adam} = 12×30 = 360;
B: n=10, σ=0, 2 опт.×5 seeds×30 = 300; удвоение 66. Итого 726.
Часть длиннее 8 мин делится по n.

## 8. JSON
Запись на прогон: part, generator, target, n, N, M, variant, K, K_val,
data_seed, noise_seed, sigma, optimizer, eta, init_mode, init_seed, reg, D_kind,
mu, mu_selected, steps, stop_reason, grad_norm, time_s, E, E_deriv, E_lsq,
E_cmin, E_cR, dist, k_tol, lambda_max, lambda_min_pos, d_rel, delta_nod,
ker_proj, budget_doubled. Файлы `experiments/results/EQ1-<part>.json`,
`reproducibility-notes-EQ1-<part>.md`: experiment, paper=new-kan2, stochastic,
depth=1, seeds, replicates, replicate_kind (A — none; B — seeds, 5≥3 по
правилу 3), metric, normalization=linf, precision=float64, noise_floor.
Открыто: реплики EQ1-b по noise_seed вне перечня {seeds, timing, none} —
решение за человеком; [a,b] и τ для interp, schoenberg — по `problem-Q.md`.
