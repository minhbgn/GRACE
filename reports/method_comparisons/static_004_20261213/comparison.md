# Measured token-method comparison

Proposed screening only; scientific gate pass: **false**. Human review required.

| Configuration | Nominal r | Actual final K/N | Prefill visual counts by layer | Total decoder rows by layer (mean) | Total token-layer work | Decode recomputation work | Selector mean s | Selection calls mean |
|---|---:|---:|---|---|---:|---:|---:|---:|
| qat_w8/hallusionbench/baseline_r100 | 1 | 1 | 0–27: 399.75 | 0–27: 442.25 | 1.1776e+07 | 0 | unknown | unknown |
| qat_w8/hallusionbench/fastv_r050 | 0.5 | 0.50003 | 0–1: 399.75; 2–27: 199.88 | 0–1: 442.25; 2–27: 242.39 | 6.8345e+06 | 0 | 0.0017535 | 1 |
| qat_w8/mmbench/baseline_r100 | 1 | 1 | 0–27: 150.87 | 0–27: 226.96 | 2.751e+07 | 0 | unknown | unknown |
| qat_w8/mmbench/fastv_r050 | 0.5 | 0.49989 | 0–1: 150.87; 2–27: 75.417 | 0–1: 226.96; 2–27: 151.51 | 1.9018e+07 | 0 | 0.0017091 | 1 |
| qat_w8/scienceqa/baseline_r100 | 1 | 1 | 0–27: 160.63 | 0–27: 250.52 | 1.4148e+07 | 0 | unknown | unknown |
| qat_w8/scienceqa/fastv_r050 | 0.5 | 0.50051 | 0–1: 160.63; 2–27: 80.395 | 0–1: 250.86; 2–27: 170.63 | 9.9601e+06 | 0 | 0.0017818 | 1 |
| qat_w8/ai2d/baseline_r100 | 1 | 1 | 0–27: 272.79 | 0–27: 327.08 | 2.8281e+07 | 0 | unknown | unknown |
| qat_w8/ai2d/fastv_r050 | 0.5 | 0.50002 | 0–1: 272.79; 2–27: 136.4 | 0–1: 327.08; 2–27: 190.69 | 1.7331e+07 | 0 | 0.0017184 | 1 |
| qat_w8/mmmu/baseline_r100 | 1 | 1 | 0–27: 268.61 | 0–27: 376.58 | 9.2473e+06 | 0 | unknown | unknown |
| qat_w8/mmmu/fastv_r050 | 0.5 | 0.50007 | 0–1: 268.61; 2–27: 134.32 | 0–1: 376.57; 2–27: 242.29 | 6.1851e+06 | 0 | 0.0017612 | 1 |
| qat_w8/seedbench_img/baseline_r100 | 1 | 1 | 0–27: 546.08 | 0–27: 602.09 | 2.3995e+08 | 0 | unknown | unknown |
| qat_w8/seedbench_img/fastv_r050 | 0.5 | 0.50033 | 0–1: 546.08; 2–27: 273.22 | 0–1: 602.09; 2–27: 329.23 | 1.3897e+08 | 0 | 0.0016229 | 1 |
| qat_w8/mmstar/baseline_r100 | 1 | 1 | 0–27: 190.13 | 0–27: 268.53 | 1.1278e+07 | 0 | unknown | unknown |
| qat_w8/mmstar/fastv_r050 | 0.5 | 0.49992 | 0–1: 190.13; 2–27: 95.049 | 0–1: 268.53; 2–27: 173.46 | 7.5704e+06 | 0 | 0.0016366 | 1 |
| qat_w8/tempcompass/baseline_r100 | 1 | 1 | 0–27: 2715.3 | 0–27: 2869.7 | 4.8211e+07 | 0 | unknown | unknown |
| qat_w8/tempcompass/fastv_r050 | 0.5 | 0.5 | 0–1: 2715.3; 2–27: 1357.7 | 0–1: 2869.7; 2–27: 1512 | 2.7031e+07 | 0 | 0.011048 | 1 |
| qat_w8/videomme/baseline_r100 | 1 | 1 | 0–27: 78649 | 0–27: 81662 | 2.2865e+08 | 0 | unknown | unknown |
| qat_w8/videomme/fastv_r050 | 0.5 | 0.5 | 0–1: 78649; 2–27: 39324 | 0–1: 81662; 2–27: 42338 | 1.2641e+08 | 0 | 0.068875 | 1 |
| qat_w8/videommmu_perception/baseline_r100 | 1 | 1 | 0–27: 1.1185e+05 | 0–27: 1.1702e+05 | 8.8468e+08 | 0 | unknown | unknown |
| qat_w8/videommmu_perception/fastv_r050 | 0.5 | 0.5 | 0–1: 1.1185e+05; 2–27: 55927 | 0–1: 1.1702e+05; 2–27: 61094 | 4.9207e+08 | 0 | 0.045668 | 1 |
| qat_w8/videommmu_comprehension/baseline_r100 | 1 | 1 | 0–27: 1.1179e+05 | 0–27: 1.1699e+05 | 9.3359e+08 | 0 | unknown | unknown |
| qat_w8/videommmu_comprehension/fastv_r050 | 0.5 | 0.5 | 0–1: 1.1179e+05; 2–27: 55896 | 0–1: 1.1699e+05; 2–27: 61096 | 5.1941e+08 | 0 | 0.044379 | 1 |
| qat_w8/videommmu_adaptation/baseline_r100 | 1 | 1 | 0–27: 1.1418e+05 | 0–27: 1.1928e+05 | 1.6699e+08 | 0 | unknown | unknown |
| qat_w8/videommmu_adaptation/fastv_r050 | 0.5 | 0.5 | 0–1: 1.1418e+05; 2–27: 57088 | 0–1: 1.1928e+05; 2–27: 62188 | 9.2773e+07 | 0 | 0.051572 | 1 |

| Configuration | Score delta pp | Actual speedup | Fixed-output speedup | Control/method work | Output lengths equal | Control/method peak memory |
|---|---:|---:|---:|---:|---|---:|
| qat_w8/hallusionbench/fastv_r050 | -1.8927 | 1.1194 | 1.0427 | 1.7231 | True | 1.0038 |
| qat_w8/mmbench/fastv_r050 | -3.6082 | 0.95535 | 1.0578 | 1.4466 | False | 1.002 |
| qat_w8/scienceqa/fastv_r050 | -2.6277 | 0.90447 | 1.0037 | 1.4205 | False | 1.0019 |
| qat_w8/ai2d/fastv_r050 | -3.044 | 1.0626 | 1.104 | 1.6319 | True | 1.0044 |
| qat_w8/mmmu/fastv_r050 | -1.9384 | 1.0426 | 0.99097 | 1.4951 | False | 1.0134 |
| qat_w8/seedbench_img/fastv_r050 | -2.8666 | 1.2118 | 1.0776 | 1.7266 | True | 1.0053 |
| qat_w8/mmstar/fastv_r050 | -6.2 | 1.0207 | 1.0229 | 1.4898 | True | 1.0123 |
| qat_w8/tempcompass/fastv_r050 | -1.5 | 1.2477 | 1.1228 | 1.7835 | True | 1.1643 |
| qat_w8/videomme/fastv_r050 | 1 | 1.8227 | 1.9954 | 1.8088 | True | 1.6125 |
| qat_w8/videommmu_perception/fastv_r050 | 1.111 | 1.9837 | 1.9303 | 1.7979 | False | 1.5647 |
| qat_w8/videommmu_comprehension/fastv_r050 | 0.702 | 1.9834 | 1.7161 | 1.7974 | False | 1.5914 |
| qat_w8/videommmu_adaptation/fastv_r050 | 0 | 1.9906 | 2.0187 | 1.8 | False | 1.5871 |

Layer indices are zero-based. Ratios >1 favor the method. Work uses actual answer lengths, not the separate fixed-output timing runs.

| Configuration | Net decoder s saved (mean) | Algebraic saving excluding method selector s | Selector erases saving? |
|---|---:|---:|---|
| qat_w8/hallusionbench/fastv_r050 | 0.019017 | 0.02077 | False |
| qat_w8/mmbench/fastv_r050 | -0.0058615 | -0.0041524 | False |
| qat_w8/scienceqa/fastv_r050 | -0.024199 | -0.022417 | False |
| qat_w8/ai2d/fastv_r050 | 0.0088186 | 0.010537 | False |
| qat_w8/mmmu/fastv_r050 | 0.0077722 | 0.0095334 | False |
| qat_w8/seedbench_img/fastv_r050 | 0.035225 | 0.036848 | False |
| qat_w8/mmstar/fastv_r050 | 0.0022296 | 0.0038662 | False |
| qat_w8/tempcompass/fastv_r050 | 0.24662 | 0.25767 | False |
| qat_w8/videomme/fastv_r050 | 26.353 | 26.422 | False |
| qat_w8/videommmu_perception/fastv_r050 | 43.431 | 43.477 | False |
| qat_w8/videommmu_comprehension/fastv_r050 | 43.373 | 43.417 | False |
| qat_w8/videommmu_adaptation/fastv_r050 | 45.095 | 45.147 | False |

Selector subtraction is bookkeeping, not a causal ablation. Pairwise equal-work checks are in comparison.json.

| Configuration | Original visual-token bin | N | Actual speedup | Control/method work | Output lengths equal | Profile N | Fixed-output speedup |
|---|---|---:|---:|---:|---|---:|---:|
| qat_w8/hallusionbench/fastv_r050 | 385..576 | 552 | 1.1995 | 1.751 | True | 3 | 1.0427 |
| qat_w8/hallusionbench/fastv_r050 | 129..256 | 170 | 0.96764 | 1.6409 | True | 0 | unknown |
| qat_w8/hallusionbench/fastv_r050 | 257..384 | 134 | 1.0532 | 1.6893 | True | 0 | unknown |
| qat_w8/hallusionbench/fastv_r050 | 0..128 | 95 | 0.91948 | 1.4729 | True | 0 | unknown |
| qat_w8/mmbench/fastv_r050 | 0..128 | 1319 | 0.91565 | 1.2357 | False | 3 | 1.0578 |
| qat_w8/mmbench/fastv_r050 | 129..256 | 3010 | 0.97281 | 1.5209 | True | 0 | unknown |
| qat_w8/scienceqa/fastv_r050 | 0..128 | 1127 | 0.89717 | 1.1976 | False | 1 | 1.0621 |
| qat_w8/scienceqa/fastv_r050 | 257..384 | 514 | 1.0233 | 1.6526 | True | 2 | 0.97501 |
| qat_w8/scienceqa/fastv_r050 | 129..256 | 277 | 0.82891 | 1.4674 | False | 0 | unknown |
| qat_w8/scienceqa/fastv_r050 | 385..576 | 99 | 1.1355 | 1.7187 | True | 0 | unknown |
| qat_w8/ai2d/fastv_r050 | 257..384 | 501 | 1.0846 | 1.6541 | True | 2 | 1.1119 |
| qat_w8/ai2d/fastv_r050 | 129..256 | 974 | 0.98985 | 1.565 | True | 1 | 1.0885 |
| qat_w8/ai2d/fastv_r050 | 0..128 | 774 | 0.94963 | 1.3982 | True | 0 | unknown |
| qat_w8/ai2d/fastv_r050 | 385..576 | 839 | 1.2041 | 1.7238 | True | 0 | unknown |
| qat_w8/mmmu/fastv_r050 | 129..256 | 224 | 0.96629 | 1.4014 | False | 1 | 1.034 |
| qat_w8/mmmu/fastv_r050 | 0..128 | 285 | 0.91785 | 1.2304 | False | 2 | 0.96927 |
| qat_w8/mmmu/fastv_r050 | 257..384 | 85 | 1.0752 | 1.5388 | True | 0 | unknown |
| qat_w8/mmmu/fastv_r050 | 385..576 | 283 | 1.1947 | 1.6231 | False | 0 | unknown |
| qat_w8/seedbench_img/fastv_r050 | 385..576 | 14233 | 1.2118 | 1.7266 | True | 3 | 1.0776 |
| qat_w8/mmstar/fastv_r050 | 129..256 | 828 | 1.0128 | 1.5113 | True | 3 | 1.0229 |
| qat_w8/mmstar/fastv_r050 | 0..128 | 443 | 0.93276 | 1.2459 | True | 0 | unknown |
| qat_w8/mmstar/fastv_r050 | 385..576 | 145 | 1.2266 | 1.6573 | True | 0 | unknown |
| qat_w8/mmstar/fastv_r050 | 257..384 | 84 | 1.1027 | 1.5813 | True | 0 | unknown |
| qat_w8/tempcompass/fastv_r050 | >576 | 588 | 1.2476 | 1.7839 | True | 3 | 1.1228 |
| qat_w8/tempcompass/fastv_r050 | 257..384 | 5 | 0.99995 | 1.6551 | True | 0 | unknown |
| qat_w8/tempcompass/fastv_r050 | 385..576 | 7 | 1.3914 | 1.7047 | True | 0 | unknown |
| qat_w8/videomme/fastv_r050 | >576 | 100 | 1.8227 | 1.8088 | True | 3 | 1.9954 |
| qat_w8/videommmu_perception/fastv_r050 | >576 | 270 | 1.9837 | 1.7979 | False | 3 | 1.9303 |
| qat_w8/videommmu_comprehension/fastv_r050 | >576 | 285 | 1.9834 | 1.7974 | False | 3 | 1.7161 |
| qat_w8/videommmu_adaptation/fastv_r050 | >576 | 50 | 1.9906 | 1.8 | False | 3 | 2.0187 |

Length bins are descriptive; sparse profile samples do not represent complete bin populations or per-bin quality.

Cross-suite proposed screens (no pooled accuracy or automatic winner):

- qat_w8/fastv r=0.5: {"bounded_quality_tradeoff": "fails_proposed_screen", "no_observed_quality_loss": "fails_proposed_screen"}; missing suites: none

Methods with missing suite evidence: dart, dynamic_fastv, sparsevlm, sparsevlm_fixed

Evidence gaps:

- qat_w8/hallusionbench/baseline_r100: missing_or_invalid_selector_seconds, missing_or_invalid_final_kv_bytes
- qat_w8/mmbench/baseline_r100: missing_or_invalid_selector_seconds, missing_or_invalid_final_kv_bytes
- qat_w8/scienceqa/baseline_r100: positive_output_cutoffs_quality_review_required, missing_or_invalid_selector_seconds, missing_or_invalid_final_kv_bytes
- qat_w8/scienceqa/fastv_r050: positive_output_cutoffs_quality_review_required
- qat_w8/ai2d/baseline_r100: missing_or_invalid_selector_seconds, missing_or_invalid_final_kv_bytes
- qat_w8/mmmu/baseline_r100: missing_or_invalid_selector_seconds, missing_or_invalid_final_kv_bytes
- qat_w8/seedbench_img/baseline_r100: missing_or_invalid_selector_seconds, missing_or_invalid_final_kv_bytes
- qat_w8/mmstar/baseline_r100: missing_or_invalid_selector_seconds, missing_or_invalid_final_kv_bytes
- qat_w8/tempcompass/baseline_r100: missing_or_invalid_selector_seconds, missing_or_invalid_prefill_token_layer_workload, missing_or_invalid_decoder_token_layer_workload, missing_or_invalid_decode_recompute_token_layer_workload
- qat_w8/tempcompass/fastv_r050: missing_or_invalid_prefill_token_layer_workload, missing_or_invalid_decoder_token_layer_workload
- qat_w8/videomme/baseline_r100: missing_or_invalid_selector_seconds, missing_or_invalid_prefill_token_layer_workload, missing_or_invalid_decoder_token_layer_workload, missing_or_invalid_decode_recompute_token_layer_workload
- qat_w8/videomme/fastv_r050: missing_or_invalid_prefill_token_layer_workload, missing_or_invalid_decoder_token_layer_workload
- qat_w8/videommmu_perception/baseline_r100: missing_or_invalid_selector_seconds, missing_or_invalid_prefill_token_layer_workload, missing_or_invalid_decoder_token_layer_workload, missing_or_invalid_decode_recompute_token_layer_workload
- qat_w8/videommmu_perception/fastv_r050: missing_or_invalid_prefill_token_layer_workload, missing_or_invalid_decoder_token_layer_workload
- qat_w8/videommmu_comprehension/baseline_r100: positive_output_cutoffs_quality_review_required, missing_or_invalid_selector_seconds, missing_or_invalid_prefill_token_layer_workload, missing_or_invalid_decoder_token_layer_workload, missing_or_invalid_decode_recompute_token_layer_workload
- qat_w8/videommmu_comprehension/fastv_r050: positive_output_cutoffs_quality_review_required, missing_or_invalid_prefill_token_layer_workload, missing_or_invalid_decoder_token_layer_workload
- qat_w8/videommmu_adaptation/baseline_r100: positive_output_cutoffs_quality_review_required, missing_or_invalid_selector_seconds, missing_or_invalid_prefill_token_layer_workload, missing_or_invalid_decoder_token_layer_workload, missing_or_invalid_decode_recompute_token_layer_workload
- qat_w8/videommmu_adaptation/fastv_r050: positive_output_cutoffs_quality_review_required, missing_or_invalid_prefill_token_layer_workload, missing_or_invalid_decoder_token_layer_workload
- qat_w8/hallusionbench/fastv_r050 screening details: {"bounded_quality_tradeoff": {"failed_checks": ["fixed_output_speedup", "score_delta_pp"], "human_review_required": true, "missing_evidence": [], "scientific_gate_pass": false, "status": "fails_proposed_screen"}, "no_observed_quality_loss": {"failed_checks": ["fixed_output_speedup", "score_delta_pp"], "human_review_required": true, "missing_evidence": [], "scientific_gate_pass": false, "status": "fails_proposed_screen"}}
- qat_w8/mmbench/fastv_r050 screening details: {"bounded_quality_tradeoff": {"failed_checks": ["actual_generation_speedup", "fixed_output_speedup", "score_delta_pp"], "human_review_required": true, "missing_evidence": [], "scientific_gate_pass": false, "status": "fails_proposed_screen"}, "no_observed_quality_loss": {"failed_checks": ["actual_generation_speedup", "score_delta_pp"], "human_review_required": true, "missing_evidence": [], "scientific_gate_pass": false, "status": "fails_proposed_screen"}}
- qat_w8/scienceqa/fastv_r050 screening details: {"bounded_quality_tradeoff": {"failed_checks": ["actual_generation_speedup", "fixed_output_speedup", "positive_output_cutoffs", "score_delta_pp"], "human_review_required": true, "missing_evidence": [], "scientific_gate_pass": false, "status": "fails_proposed_screen"}, "no_observed_quality_loss": {"failed_checks": ["actual_generation_speedup", "fixed_output_speedup", "positive_output_cutoffs", "score_delta_pp"], "human_review_required": true, "missing_evidence": [], "scientific_gate_pass": false, "status": "fails_proposed_screen"}}
- qat_w8/ai2d/fastv_r050 screening details: {"bounded_quality_tradeoff": {"failed_checks": ["score_delta_pp"], "human_review_required": true, "missing_evidence": [], "scientific_gate_pass": false, "status": "fails_proposed_screen"}, "no_observed_quality_loss": {"failed_checks": ["score_delta_pp"], "human_review_required": true, "missing_evidence": [], "scientific_gate_pass": false, "status": "fails_proposed_screen"}}
- qat_w8/mmmu/fastv_r050 screening details: {"bounded_quality_tradeoff": {"failed_checks": ["fixed_output_speedup", "score_delta_pp"], "human_review_required": true, "missing_evidence": [], "scientific_gate_pass": false, "status": "fails_proposed_screen"}, "no_observed_quality_loss": {"failed_checks": ["fixed_output_speedup", "score_delta_pp"], "human_review_required": true, "missing_evidence": [], "scientific_gate_pass": false, "status": "fails_proposed_screen"}}
- qat_w8/seedbench_img/fastv_r050 screening details: {"bounded_quality_tradeoff": {"failed_checks": ["fixed_output_speedup", "score_delta_pp"], "human_review_required": true, "missing_evidence": [], "scientific_gate_pass": false, "status": "fails_proposed_screen"}, "no_observed_quality_loss": {"failed_checks": ["score_delta_pp"], "human_review_required": true, "missing_evidence": [], "scientific_gate_pass": false, "status": "fails_proposed_screen"}}
- qat_w8/mmstar/fastv_r050 screening details: {"bounded_quality_tradeoff": {"failed_checks": ["fixed_output_speedup", "score_delta_pp"], "human_review_required": true, "missing_evidence": [], "scientific_gate_pass": false, "status": "fails_proposed_screen"}, "no_observed_quality_loss": {"failed_checks": ["fixed_output_speedup", "score_delta_pp"], "human_review_required": true, "missing_evidence": [], "scientific_gate_pass": false, "status": "fails_proposed_screen"}}
- qat_w8/tempcompass/fastv_r050 screening details: {"bounded_quality_tradeoff": {"failed_checks": ["score_delta_pp"], "human_review_required": true, "missing_evidence": ["suite_outside_proposed_image_screen"], "scientific_gate_pass": false, "status": "fails_proposed_screen"}, "no_observed_quality_loss": {"failed_checks": ["score_delta_pp"], "human_review_required": true, "missing_evidence": ["suite_outside_proposed_image_screen"], "scientific_gate_pass": false, "status": "fails_proposed_screen"}}
- qat_w8/videomme/fastv_r050 screening details: {"bounded_quality_tradeoff": {"failed_checks": [], "human_review_required": true, "missing_evidence": ["suite_outside_proposed_image_screen"], "scientific_gate_pass": false, "status": "insufficient_evidence"}, "no_observed_quality_loss": {"failed_checks": [], "human_review_required": true, "missing_evidence": ["suite_outside_proposed_image_screen"], "scientific_gate_pass": false, "status": "insufficient_evidence"}}
- qat_w8/videommmu_perception/fastv_r050 screening details: {"bounded_quality_tradeoff": {"failed_checks": [], "human_review_required": true, "missing_evidence": ["suite_outside_proposed_image_screen"], "scientific_gate_pass": false, "status": "insufficient_evidence"}, "no_observed_quality_loss": {"failed_checks": [], "human_review_required": true, "missing_evidence": ["suite_outside_proposed_image_screen"], "scientific_gate_pass": false, "status": "insufficient_evidence"}}
- qat_w8/videommmu_comprehension/fastv_r050 screening details: {"bounded_quality_tradeoff": {"failed_checks": ["positive_output_cutoffs"], "human_review_required": true, "missing_evidence": ["suite_outside_proposed_image_screen"], "scientific_gate_pass": false, "status": "fails_proposed_screen"}, "no_observed_quality_loss": {"failed_checks": ["positive_output_cutoffs"], "human_review_required": true, "missing_evidence": ["suite_outside_proposed_image_screen"], "scientific_gate_pass": false, "status": "fails_proposed_screen"}}
- qat_w8/videommmu_adaptation/fastv_r050 screening details: {"bounded_quality_tradeoff": {"failed_checks": ["positive_output_cutoffs"], "human_review_required": true, "missing_evidence": ["suite_outside_proposed_image_screen"], "scientific_gate_pass": false, "status": "fails_proposed_screen"}, "no_observed_quality_loss": {"failed_checks": ["positive_output_cutoffs"], "human_review_required": true, "missing_evidence": ["suite_outside_proposed_image_screen"], "scientific_gate_pass": false, "status": "fails_proposed_screen"}}
- Transferred payload integrity checked; absent raw predictions, scoring, model/data bytes not verified.
- Accuracy is the recorded task score; no cross-suite accuracy average or quality confidence interval.
- Selector time overlaps decoder/prefill; actual-generation speedup depends on answer lengths.
- Memory ratio compares per-cell maximum allocated bytes, not sums or reserved memory.
- Recorded metadata pairing is not independent attestation of source question order.
- Token-layer work counts decoder rows, not FLOPs: selector probes, SVD/clustering and vision are separate costs.
- Actual-answer work is not fixed-output profile work; profile runs have no recorded layer traces.
- Nominal retention is method-specific. Do not tune/rank configurations by nominal r alone.
- Equal layer work also requires equal per-question output lengths. No interpolation to an equal-work claim.
- Length bins report descriptive paired timing, not quality by length or a causal speedup.
- Subtracting selector time is bookkeeping, not a measured selector-disabled ablation.
- Proposed screens do not approve thresholds, quantify score uncertainty, or authorize GPU work.
- This snapshot is not retroactive preregistration of historical or already-running experiments.
