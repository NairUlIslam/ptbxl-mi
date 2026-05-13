# Defensibility Report

Generated: 2026-05-05 07:23:36
Rows audited: 40
Hard-fail rows: 0
Mean defensibility score: 0.942

## Check Failure Counts
- Source_Metrics_Complete_OK: 0
- Split_Provenance_OK: 0
- Split_Metadata_OK: 0
- Calibration_Available_OK: 0
- Decision_Threshold_OK: 0
- Prediction_Artifact_OK: 0
- Coverage_OK: 0
- Bootstrap_Diagnostics_OK: 0
- Abstention_Parity_OK: 0
- Fairness_Support_OK: 0
- Fairness_Gap_OK: 7
- Threshold_Fairness_OK: 4
- Device_Bias_OK: 2
- Clinical_Subgroup_Support_OK: 10
- Clinical_Confounder_OK: 10
- Harm_Artifact_OK: 0
- Harm_Basis_OK: 0

## Lowest-Scoring Rows
```
shape: (8, 15)
┌───────────┬───────────┬───────────┬───────────┬───┬───────────┬───────────┬───────────┬──────────┐
│ Run       ┆ Target    ┆ Defensibi ┆ Hard_Fail ┆ … ┆ Device_Bi ┆ Clinical_ ┆ Bootstrap ┆ Bootstra │
│ ---       ┆ ---       ┆ lity_Scor ┆ ---       ┆   ┆ as_OK     ┆ Confounde ┆ _Unit     ┆ p_Diagno │
│ str       ┆ str       ┆ e_0_1     ┆ i64       ┆   ┆ ---       ┆ r_OK      ┆ ---       ┆ stics_OK │
│           ┆           ┆ ---       ┆           ┆   ┆ i64       ┆ ---       ┆ str       ┆ ---      │
│           ┆           ┆ f64       ┆           ┆   ┆           ┆ i64       ┆           ┆ i64      │
╞═══════════╪═══════════╪═══════════╪═══════════╪═══╪═══════════╪═══════════╪═══════════╪══════════╡
│ Benchmark ┆ posterior ┆ 0.785714  ┆ 0         ┆ … ┆ 0         ┆ 1         ┆ patient_c ┆ 1        │
│ _Canonica ┆ _inferopo ┆           ┆           ┆   ┆           ┆           ┆ luster    ┆          │
│ l         ┆ sterior_M ┆           ┆           ┆   ┆           ┆           ┆           ┆          │
│           ┆ I         ┆           ┆           ┆   ┆           ┆           ┆           ┆          │
│ Rigorous_ ┆ posterior ┆ 0.785714  ┆ 0         ┆ … ┆ 0         ┆ 1         ┆ patient_c ┆ 1        │
│ Canonical ┆ _inferopo ┆           ┆           ┆   ┆           ┆           ┆ luster    ┆          │
│ Ablation  ┆ sterior_M ┆           ┆           ┆   ┆           ┆           ┆           ┆          │
│           ┆ I         ┆           ┆           ┆   ┆           ┆           ┆           ┆          │
│ Rigorous_ ┆ anterior_ ┆ 0.857143  ┆ 0         ┆ … ┆ 1         ┆ 0         ┆ patient_c ┆ 1        │
│ Canonical ┆ septal_MI ┆           ┆           ┆   ┆           ┆           ┆ luster    ┆          │
│ Ablation  ┆           ┆           ┆           ┆   ┆           ┆           ┆           ┆          │
│ Benchmark ┆ target_MI ┆ 0.928571  ┆ 0         ┆ … ┆ 1         ┆ 0         ┆ patient_c ┆ 1        │
│ _Canonica ┆           ┆           ┆           ┆   ┆           ┆           ┆ luster    ┆          │
│ l         ┆           ┆           ┆           ┆   ┆           ┆           ┆           ┆          │
│ Rigorous_ ┆ target_MI ┆ 0.928571  ┆ 0         ┆ … ┆ 1         ┆ 0         ┆ patient_c ┆ 1        │
│ Canonical ┆           ┆           ┆           ┆   ┆           ┆           ┆ luster    ┆          │
│ Ablation  ┆           ┆           ┆           ┆   ┆           ┆           ┆           ┆          │
│ Benchmark ┆ target_MI ┆ 0.928571  ┆ 0         ┆ … ┆ 1         ┆ 1         ┆ patient_c ┆ 1        │
│ _Paired   ┆           ┆           ┆           ┆   ┆           ┆           ┆ luster    ┆          │
│ Rigorous_ ┆ target_MI ┆ 0.928571  ┆ 0         ┆ … ┆ 1         ┆ 1         ┆ patient_c ┆ 1        │
│ AblationO ┆           ┆           ┆           ┆   ┆           ┆           ┆ luster    ┆          │
│ nly       ┆           ┆           ┆           ┆   ┆           ┆           ┆           ┆          │
│ Benchmark ┆ anatomic_ ┆ 0.928571  ┆ 0         ┆ … ┆ 1         ┆ 0         ┆ patient_c ┆ 1        │
│ _Canonica ┆ MI        ┆           ┆           ┆   ┆           ┆           ┆ luster    ┆          │
│ l         ┆           ┆           ┆           ┆   ┆           ┆           ┆           ┆          │
└───────────┴───────────┴───────────┴───────────┴───┴───────────┴───────────┴───────────┴──────────┘
```
