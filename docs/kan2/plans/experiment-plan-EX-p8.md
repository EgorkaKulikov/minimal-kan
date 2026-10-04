# План EX, часть 8: готовность к заморозке (2026-10-04, после критики роли 09 r1, r2; A-45–A-47; статус draft)

Проверено ранее (вне клеток гипотез, без изменений): тождества EX3 (`raw/probe/EX3-identities.txt` L2–L13); калибровка (i), (ii) (`EX3-probe.txt` L3–L22, `EX-probe.txt` L34); `--save-edges`, D по npz = D JSON (`EX3-probe.txt` L24–L27); норма EX1, RBF c=1 = EC1 (`EX1-forecast.txt` L3, L6); ветки EX1 (`EX12-smoke.txt` L5–L19); отказ EX2-t при других процессах (`EX12-smoke.txt` L41–L48); A-43 (a)–(d) (`ex3_rule.py`, p6).

| находка | код | план | проба |
|---|---|---|---|
| B1: τ_t попарно; недостижение — «не сравнимо», не WIN | `ex_sum_lib.t_col` | p3 п. 3; p4; p9 | `raw/probe/EX12-smoke-A45.txt` L16; `EX-summary-probe.txt` L13 |
| M1: <5 неничейных ⇒ «не проверяема» (EX1) | `ex_sum_ex1.py` L10–L11, L20 | p2 L4 | `EX12-smoke-A45.txt` L7; `EX-summary-probe.txt` L2, L6–L7 |
| M2: e_θ^fit непрерывно; прямое чтение — только спец. | `ex2_interp.formula`, `.direct`; `ex_sum_lib.i_col` | p4 п. 4; p9 | `EX12-smoke-A45.txt` L9–L15; `EX-summary-probe.txt` L15 |
| M3: c RBF-w по зашумлённой валидации в клетках θ̂ₙ | `ex1_rbfw.py` L11, L33–L37, L59; `run_ex1.py` L61–L64; `ex1_cells.py` L43 | p7 (EX1: 13 записей) | `EX12-smoke-A45.txt` L3–L6 |
| M4: текст против A-44/A-45 | — | p3 L4, L10, L12; p4 переписана | — |
| M5, A-46: основной фильтр E≤1e-3, E≤1e-2 описательно | `ex3_rule.combine`, `NOTE`; `ex3_extended.py` | p6 L16, L18; p10 | `EX3-filter-calib.txt` L2–L13; `EX3-extended-check.txt` L30–L36 |
| знаковый неисполним ⇒ «не проверяем (знаковый)», не PARITY | `ex_sum_lib.e_col`, `UNS`; `ex2_row` (рекомендация «неполно») | p4; p9 | `raw/probe/EX2-synth-sign.txt` L2–L8 (PASS); `EX-summary-probe.txt` L10, L16–L17 |
| m1: записи EX1 13, EX2_lsq 14, обучение 110, EX3 160; 22 части | `summarize_ex.py` L17; `rerun_ex.sh` L14–L17 | p7 | `raw/probe/EX-rerun-list-A46.txt` («parts: 22») |
| m2: EX2_train — 3 части | `rerun_ex.sh` L15 | p7; p9 | там же |
| m3: нижняя медиана при чётном n | `ex_sum_lib.med` | p4 | — |
| m4: вклад сверх EC3x; p7 L13, L15; «не достиг никто» | `ex_sum_lib.t_col` | p10; p7; p4, p9 | — |
| N1: проверяемость EX3 до прогона | `ex3_seed_count.py` | p10; p6 L20; `-EX.md` | `raw/probe/EX3-seed-count.txt` L2–L5 |
| N2: интерпретируемость описательно, e_θ^fit/E; три величины + описание | `ex_sum_lib.i_col`, `ex2_row`; `summarize_ex.py` L34, L38 | p4 п. 4; p9 | `EX-summary-probe.txt` L10, L12, L15 |
| N3: M3 в тексте; прогноз θ̂ₙ по M3 | `ex1_forecast.py --noisy` (`ex1_forecast_m3.py`) | `-EX.md` §1; p2 | `raw/probe/EX1-forecast-M3.txt` L2–L12 |
| n1: знаковый θ̂ₙ попарно по зерну | `ex1_cells.sign_cell` L27–L32, L71 | p2 L4; `-EX.md` §1 | `EX2-synth-sign.txt` L8–L12 (PASS) |
| n2: LOSS t_tol = цена шага 2.9 | — | p9 L17 | `EX12-smoke.txt` L44–L47 |
| n3: E≤1e-2 — только числа | `ex3_extended.py` L49; `summarize_ex.py` L50 | — | `EX3-extended-check.txt` L31–L34; `EX-summary-probe.txt` L19–L22 |

`--probe` после правок A-46 и знакового (сравнение с `backups/A46-EX-20261004-010607/`): `ex3_extended.py` rc=0, изменены только L1, L30–L36 (заголовок, строки правила), числа D^ext, D те же, «L2-L22 identical: True» (L37); `summarize_ex.py` rc=0, INTEGRITY PASS, изменены только L10, L15–L16, L18–L21.

`--probe` после правок A-47 (сравнение с `backups/A47-EX-20261004-012735/`): `ex3_extended.py` rc=0, изменены только L31–L34 (строка E≤1e-2 без статуса), JSON records/cells/H равны, «L2-L22 identical: True» (L37); `summarize_ex.py` rc=0, INTEGRITY PASS (L25), изменены только L9–L12, L15–L17, L19–L22 (подписи, описательные строки; числа те же); `ex_sum_sign_synth.py` PASS (10 случаев); `ex1_forecast.py` без флага — вывод равен прежнему (кроме TIME).

Не готово: — (проверка правок A-47 супервизором, затем заморозка).
