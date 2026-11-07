# Why adaptive verification is NOGO on the B base

Source: docs/reports/adaptive-verification-b.md. The bar it is measured against → lever-sizing.

benefit → (verify rows saved) × c_v; tokens are not on the benefit side (dropping a row the draft would have passed loses that token) ← MODEL
cost → extra launches + one host readback per step, on the critical path; the readback breaks the post-forward graph ← MODEL
K 5/6/7 on B → step 4961/5139/5317 µs, +178 µs per increment ← MEASURED(run 58 rk5/rk6/rk7)
+178 µs → c_v (one verify row) + c_d (one drafter position), not c_v alone; using it as c_v is the error this report prevents ← MEASURED(run 58)
c_d from A's draft-graph split (874/1122 = 77.9% drafting, 632 µs over 5 positions) → c_d ≈ 127, c_v ≈ 51 µs/row, range [18, 78] ← MODEL
verify graph flat in rows → dense GEMM "7–8 rows ≈ 6 rows" ← MEASURED(log 11-06 dt3r2); MoE 34.8% of chain reads the same expert weights at any row count ← MEASURED(run 56, run 26)
oracle ceiling → (6 − AL) × c_v = 2.935 × c_v ← MODEL (AL 3.065, run 58 rk5)
break-even → c_v = 33.8 µs/row ← MODEL
predictor is not an oracle → realised = f × 2.935 × c_v; f > 0.66 at c_v 51 just to reach the bar ← MODEL
drop-only-the-last-row variant → 0.784 × c_v = 40 µs/step, own break-even c_v = 127 > the whole measured 178 → hopeless ← MODEL
the one measurement that settles it → verify graph µs/step on B at 5 vs 6 verify rows, drafting held k=5, served mix; graph span via run 56's cpath_ts.py, no serving A/B ← one nsys window per width

## Where the model is weakest

arms unpaired, separate servers, AL non-monotonic 3.065 → 2.869 → 3.177 → the two +178 µs agreeing to 1 µs is better than the data deserves; read c_v + c_d as ±tens of µs ← MEASURED(run 58)
c_d carried from A, whose draft graphs total 1122 µs against B's 812 → the one assumption the measurement above removes
E[rows] = AL assumes the oracle's width is the mean accepted count → with .712/.503/.361/.273/.216 the mass sits at low widths, so the ceiling is an under-estimate, not an over-estimate ← MODEL
