# Evaluation metrics

A run compares a simulated trajectory with observed visits for the same city and week. Below, $P$ denotes simulated shares and $Q$ empirical shares; $w_i$ is the weight of visit $i$.

| Output key | Measure |
|---|---|
| `trip_distance_kl` | Trip-distance divergence: $D_{\rm KL}(P\parallel Q)=\sum_b P_b\ln(P_b/Q_b)$ over distance bins. |
| `od_flow_cpc_tract` | Overlap of normalized tract-to-tract flows: $\sum_{o,d}\min(P_{od},Q_{od})$. Identical flows score 1. |
| `visitation_density_mse` | $\frac{1}{n}\sum_d(x_d-y_d)^2$, where $x_d,y_d$ are normalized log visitation counts for destination CBG $d$. |
| `poi_proportion_kl` | $D_{\rm KL}(P_k\parallel Q_k)$ for the distribution of home-CBG visit shares in category $k$, averaged across defined categories in each aligned draw and then across draws. |
| `stratified_od_cpc` | Mean tract OD CPC across groups within each demographic dimension, then across dimensions (income, education, race, industry, sex and age). |
| `cbg_paired_js_empirical_weight` | $\sum_h v_h\,{\rm JS}_2(P_h,Q_h)/\sum_h v_h$ for home CBGs with category visits in both datasets. $v_h$ is the empirical classified visit weight; $P_h,Q_h$ are the six category shares. |
| `income_rank_correlation` | Weighted Pearson correlation of home and destination CBG income ranks: $\mathrm{corr}_w(r_{\rm home},r_{\rm dest})$. |
| `experienced_segregation` | One minus the mean income dissimilarity between two visitors drawn from the same POI, weighting each POI by its visit volume. |
| `home_cbg_visit_share` | $\sum_i w_i\,\mathbf{1}(h_i=d_i)/\sum_i w_i$, with home CBG $h_i$ and destination CBG $d_i$. |

For example, 30 weighted visits within the visitor's home CBG out of 120 weighted visits give a home-CBG visit share of 0.25.

In `metrics.json`, `runs` contains the values for each seed; `summary` gives the mean, standard deviation and 95% t interval across runs. `empirical` gives the observed income-rank correlation, experienced segregation and home-CBG visit share.

With CBG boundaries configured, visits from high- and low-income home CBGs are analyzed separately. For each eligible destination CBG, simulated weighted visit counts are averaged over all requested runs, including zero counts. The observed counts and simulated mean counts each define one hotspot map per group, using local Getis–Ord $G_i$ with binary Queen neighbors (excluding the focal CBG), positive $z$, and an unadjusted two-sided $p<0.05$.

The top-level `hotspots` entry reports the number of runs and the overlap between the empirical ($E$) and simulated ($S$) hotspot sets: recall $=\lvert E\cap S\rvert/\lvert E\rvert$, precision $=\lvert E\cap S\rvert/\lvert S\rvert$, and Jaccard $=\lvert E\cap S\rvert/\lvert E\cup S\rvert$. Each row in `metrics_hotspots.csv` identifies the destination CBG, visitors' home-CBG income group, source, weighted visits, local statistic, z score, two-sided p value, and hotspot flag.

## Reference weeks

In `config.yaml`, supply one pair of files for the same city and week:

```yaml
paths:
  weekly_patterns: /path/to/weekly_visits.csv
  home_panel_summary: /path/to/weekly_home_panel.csv
```

For a multiweek baseline, calculate each reference week's measures separately for the same geographic area. In the Manhattan storm analysis, the median of the four regular-week values for each measure served as the baseline for comparison with the event week.
