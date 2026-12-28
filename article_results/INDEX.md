# Article figure data

The data files behind the figures in the paper (as exported for TikZ/pgfplots), unchanged.
Each validation notebook compares its result with the matching file in its last cell.

| File | Paper figure | Columns | Checked in |
|---|---|---|---|
| `psd_all (1).dat`, `matched_filter_all (1).dat` | Fig. 3, 4 — single null | chirp, proposed, linearized | `02_fig3_fig4_single_null.ipynb` |
| `pareto_all_trials.dat`, `pareto_front.dat`, `pareto_front_unique.dat`, `pareto_front_norm.dat`, `pareto_dominated.dat`, `pareto_selected_871_1259.dat` | Fig. 6 | raw / normalised objectives per trial | `01_table1_fig6_pareto.ipynb` |
| `psd_all (2).dat`, `psd_all_tikz (1).dat` | Fig. 7 | chirp, B (#871), A (#1259), linearized | `05_fig7_psd.ipynb` |
| `matched_filter_all (2).dat` | Fig. 8 | chirp, B, A, linearized | `04_table2_fig8_matched_filter.ipynb` |
| `SER_all_wideband.dat` | Fig. 9 | theory, linearized, A, B | `06_fig9_ser.ipynb` |
| `RMSE_all_wideband_new.dat` | Fig. 10 | chirp, B, A, linearized — **no receiver filter** | `07_fig10_rmse.ipynb` |
| `ambiguity_all.dat`, `ambiguity_all_tikz.dat` | Fig. 14 | LFM, linearized, B, C (all after the LPF) | `08_fig14_ambiguity.ipynb`, `14_fig14d_ambiguity_C.ipynb` |
| `SER_lpf_considered.dat` | Fig. 11 | theory, linearized, C | `11_fig11_ser_C.ipynb` |
| `RMSE_871_lpf_considered.dat` | Fig. 13 | chirp, C, linearized — after the receiver LPF | `13_fig13_rmse_C.ipynb` |
| `matched_filter_all.dat` | Fig. 12 | chirp, C, linearized — after the receiver LPF | `12_fig12_matched_filter_C.ipynb` |
| `psd_all.dat`, `psd_all_tikz.dat`, `psd_all_tikz_2048.dat` | spectrum of solution C (not a figure in the paper) | chirp, C, linearized | — (matches `data/simulation_results_lpf_considered.npz` to 5·10⁻⁷ dB) |

**December 2026 update:** the A column of `SER_all_wideband.dat` (Fig. 9) and the C column of `SER_lpf_considered.dat` (Fig. 11) were replaced by the results of notebooks 06 and 11 on the final stored waveforms (see README §7).
