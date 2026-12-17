# Analysis plan and changes to the design

This summary follows Sections 3.2–3.6 of the paper. Supplementary material S1.1 gives the SHA-256 checksum of the [original plan](https://github.com/stickman1257/gr-open-records-evaluation/blob/5aa36c5a8817c859f1319f37c05973018f56c26b/plan/analysis_plan.md) and documents the changes.

## Original plan

We fixed the plan before estimating the main panel results and did not register it with a third party. We planned to use stacked difference-in-differences to compare log monthly electricity use per square metre in the 12 months before works began and the 12 months after completion. Table D.2 reports a feasible version of this design.

## Comparison group and estimation

We compared retrofitted buildings with buildings of the same type listed under later selection years. We used only months before each comparison building’s recorded start of works and excluded the last three months before that date. Only health posts met the coverage requirement for the main estimate.

Following a design review, we chose imputation as the primary estimator before the final data were available. After examining the main results, we chose the stacked event study as the main estimator. It uses up to 36 months of pre-works observations and measures changes before and after the works against a common reference period. Table 3 reports both estimates. We interpret the first-year difference as a conditional change in metered electricity.

## Reliability checks

To assess reporting bias, we assigned placebo retrofit dates to comparison buildings during periods recorded as untreated. Most reliability checks in Section 4 were added after the main results were known. Section 3.6 and Supplementary material S1.2 describe when each analysis was specified.
