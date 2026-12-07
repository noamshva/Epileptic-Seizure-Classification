# Archive: the scripts of the full experiments

The notebook in `notebook/` shows the final system on one example patient and does not need these scripts. They are kept here because they produced the results of the thesis on all 24 patients. Nothing was deleted.

The scripts still run from this folder, for example:

```bash
python archive/3c.run_classify_snn_chbmit.py chb01
```

## Which script produced which result

| Thesis | Result | Script | Result file |
|---|---|---|---|
| Section 4.3, 4.8 | Encoding of all the recordings into spike trains | `1.signal2spikes_chbmit.py`, `sctn_fast.py` | `dataset/spikes_raw*` |
| Section 4.4 | Windows, spike counts, SCTN features, FFT features | `features.py`, `cache_features.py` | `dataset/*_cache*` |
| Figure 5.1 (first version) | SCTN spikegram and FFT spectrogram | `2.analyze_chbmit.py` | `analysis/figures/` |
| Table 5.1 | SCTN features and FFT band power with the SVM | `compare_fft_vs_sctn.py`, `3.run_classify_chbmit.py` | `analysis/stats/fft_vs_sctn_per_patient_fs100.csv` |
| Section 5.2 | FFT with clipped input, full scale of 200 µV | one-time script, not saved | `analysis/stats/scale_robustness_200uv.csv` |
| Section 5.2, 5.8 | 280 features, Gamma band | `svm_feature_sets.py` | `analysis/stats/svm_feature_sets.csv` |
| Table 5.2 | SCTN classifier, three seeds (`NEURON=sctn INPUT=bins READOUT=membrane LR=0.002 CLIP=1 EPOCHS=60`) | `3c.run_classify_snn_chbmit.py` | `output_data/results/snn_classifier_report_sctn_bins_mem_e60_s*.csv` |
| Section 4.8 | Check of the classifier against the SCTN library | `verify_sctn_classifier.py` | printed output |
| Table 5.3 | Rounded weights | `snn_quantization.py` | `analysis/stats/sctn_quantization_bins.csv` |
| Table 5.4 | Seizures detected and false detections (`FINAL=1 ALARM_RUN=5`) | `eval_false_alarms.py` | `analysis/stats/false_alarms_*_final*_k5.csv` |
| Table 5.4 | Detection delay | `detection_delay.py` | `analysis/stats/detection_delay_k5.csv` |
| Table 5.4 | 95% intervals | `fa_ci.py` | `analysis/stats/fa_ci_final.csv` |
| Table 5.5, Figure 5.6 | Detections near seizures (`ALARM_RUN=5`, and for the SCTN classifier the settings of Table 5.2 with `SEED=0`) | `eval_peri.py`, `fa_context_ci.py` | `analysis/stats/peri_*_k5.csv`, `analysis/stats/fa_context_ci_k5.csv` |
| Section 5.7 | Operation counts | `cost_estimate.py` | printed output |
| Table 5.6 | Classifier with LIF neurons (default `NEURON=lif`) | `3c.run_classify_snn_chbmit.py` | `output_data/results/snn_classifier_report_fs100_*.csv` |
| Table 5.6 | STDP classifier | `3d.run_classify_stdp_chbmit.py` | `output_data/results/stdp_classifier_report_*.csv` |
| Table 5.6 | 2D topographic map | branch `topo-map-test` | `output_data/results/snn_classifier_report_sctn_bins_map_*.csv` |

## Scripts that are not used in the thesis

- `3b.run_classify_rf_chbmit.py`: Random Forest check.
- `cross_patient.py`: training on other patients.
- `eval_free_unseen.py`, `fa_tradeoff.py`: more tests of the false detections.
- `run_pipeline.ipynb`: the old notebook that ran the scripts.

The result files are not in git. They are in `analysis/stats/` and `output_data/results/` on the computer that ran the experiments. The small files that the notebook needs are copied to `notebook/results/`.
