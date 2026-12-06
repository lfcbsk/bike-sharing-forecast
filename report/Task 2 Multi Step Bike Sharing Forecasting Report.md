# 2. Task 2 – Forecasting Multiple Consecutive Future Time Points

## 2.1. Problem Description

### 2.1.1. Title

Five consecutive hourly bike rental forecasts using an LSTM encoder-decoder with Bahdanau attention.

### 2.1.2. Research Objectives

We forecast total bike rentals for five consecutive hours from one 24-hour history. Our architecture combines an LSTM [2], an encoder-decoder [3] and additive attention [4]. We evaluate each forecast horizon and compare the model with simple demand baselines and alternative decoder context mechanisms.

### 2.1.3. Input

At forecast origin $t$, the input contains 24 observed hourly records from $t-23$ through $t$. We chose 24 hours to include a full daily cycle. Each record has 19 values: `season`, `yr`, `mnth`, `hr`, `holiday`, `weekday`, `workingday`, `weathersit`, `temp`, `atemp`, `hum`, `windspeed`, six sine/cosine calendar encodings, and historical `cnt`. The original calendar values remain alongside their cyclic encodings; `season` and `weathersit` remain numeric category codes. We remove `instant`, the date string, `casual` and `registered` from the model input. Only observed weather and counts enter the model.

The source is the UCI Bike Sharing dataset [1]; its [download archive](https://archive.ics.uci.edu/static/public/275/bike%2Bsharing%2Bdataset.zip) contains `hour.csv`. That file has 17,379 observed hourly rows from 1 January 2011 to 31 December 2012 and no blank cells or duplicate timestamps. The data contains 75 gaps comprising 165 unrecorded hours. In training data, average demand is highest at 17:00 (390.9 rentals) and lowest at 04:00 (5.2); the train, validation and test means are 159.9, 281.0 and 235.7. These patterns informed our calendar features and chronological split.

![Distribution, training hourly and monthly patterns, and chronological split means](../outputs/figures/eda_overview.png)

*Figure 2.1. Training demand patterns and mean counts across the chronological splits.*

### 2.1.4. Output

The model returns $(cnt_{t+1},\ldots,cnt_{t+5})$. The last observed count $cnt_t$ starts the decoder; at inference, later steps receive its own predictions. No future rental count or weather value is supplied.

### 2.1.5. Summary of Main Steps

We sort the hourly rows, encode calendar cycles, split them chronologically and fit both scalers on training rows. The 12,165 training rows span 1 January 2011 00:00 to 27 May 2012 01:00; the 2,607 validation rows span 27 May 2012 02:00 to 12 September 2012 16:00; and the 2,607 test rows span 12 September 2012 17:00 to 31 December 2012 23:00. Each sample then pairs 24 observed hours with five future targets in its assigned split. A 29-hour window cannot begin at every row, and windows crossing missing hours are discarded. This leaves the forecast origins in Table 2.1.

*Table 2.1. Valid forecast origins after window filtering.*

| Split | Valid forecast origins |
|---|---:|
| Training | 10,404 |
| Validation | 2,603 |
| Test | 2,469 |
| **Total** | **15,476** |

We train the encoder-decoder, choose its checkpoint by autoregressive validation error, and score five test horizons after inverse scaling. The [EDA notebook](../notebooks/EDA.ipynb) records the gap and split calculations.

## 2.2. Model Architecture and Design

### 2.2.1. Overall Model Architecture

The encoder converts the 24 historical feature vectors into a sequence of hidden states. At each forecast step, attention summarizes those states for the decoder. The decoder then predicts one count and proceeds to the next step.

![Simplified LSTM encoder, Bahdanau attention, and decoder](../outputs/figures/architecture_overview.png)

*Figure 2.2. Encoder states, decoder query, context and five-step feedback loop.*

### 2.2.2. LSTM Encoder

The two-layer encoder has 64 hidden units per layer. For a batch of $B$ samples, its input shape is $(B,24,19)$ and its sequence of outputs has shape $(B,24,64)$. The final hidden and cell states initialize the decoder. We used 64 units and two layers as a moderate capacity starting configuration; their optimality was not established by a hyperparameter search.

### 2.2.3. Bahdanau Attention Mechanism

At decoder step $k$, the previous top-layer decoder state $s_{k-1}$ scores each encoder state $h_i$. The implementation uses linear layers **without biases**:

$$e_{k,i}=v_a^\top\tanh(W_s s_{k-1}+W_h h_i),\qquad
\alpha_{k,i}=\frac{\exp(e_{k,i})}{\sum_{j=1}^{24}\exp(e_{k,j})},\qquad
c_k=\sum_{i=1}^{24}\alpha_{k,i}h_i.$$

The weights $\alpha_{k,i}$ sum to one across the 24 historical hours. The context vector $c_k$ is the weighted summary passed to the decoder. These weights describe model behavior; they do not establish a causal effect of attention on accuracy.

### 2.2.4. LSTM Decoder

At each step, the decoder LSTM receives the concatenation $[y_{k-1},c_k]$ with 65 values: one preceding count and a 64-dimensional context. Its output $o_k$ has 64 values. The readout computes $\hat y_k=W_2\operatorname{ReLU}(W_1[o_k,c_k,y_{k-1}]+b_1)+b_2$, with 129 inputs, 64 hidden units and one output. It starts from the observed $cnt_t$; at inference, later steps use the preceding prediction.


### 2.2.5. Training Configuration

*Table 2.2. Model and training configuration.*

| Setting | Value |
|---|---:|
| Encoder / decoder LSTM layers | 2 / 2 |
| Hidden units per layer | 64 |
| Trainable parameters | 138,497 |
| Loss / optimizer | Five-step MSE / AdamW |
| Initial learning rate / weight decay | 0.001 / 0.00001 |
| Batch size / dropout | 128 / 0.2 |
| Gradient norm clipping | 1.0 |
| Initial teacher forcing ratio | 0.5 |
| Maximum epochs / early-stop patience | 35 / 8 |
| Random seed | 42 |

### 2.2.6. Teacher Forcing Strategy

During training, the decoder sometimes receives the true count from the preceding forecast step instead of its own prediction. At epoch $e$ of at most 35, the probability is $\max(0,0.5[1-(e-1)/35])$. Validation and test use no teacher forcing. At the selected epoch 5, the training probability was about 0.44.

### 2.2.7. Model Optimization and Checkpoint Selection

We chose AdamW as a standard optimizer for this neural network and minimized mean squared error over all five forecast steps. `ReduceLROnPlateau` uses factor 0.5 and patience 3; early stopping uses patience 8. We selected the checkpoint by fully autoregressive validation MSE and restored it for test evaluation. The main run selected epoch 5 (validation MSE 0.1756) and stopped at epoch 13.

## 2.3. Experimental Results

### 2.3.1. Evaluation Metrics

Predictions are inverse-scaled to rentals per hour and clipped at zero before scoring. For an observed vector $y_1,\ldots,y_n$ and predictions $\hat y_1,\ldots,\hat y_n$:

$$\mathrm{MAE}=\frac{1}{n}\sum_i|y_i-\hat y_i|,\qquad
\mathrm{RMSE}=\sqrt{\frac{1}{n}\sum_i(y_i-\hat y_i)^2}.$$

$$R^2=\mathrm{NSE}=1-\frac{\sum_i(y_i-\hat y_i)^2}{\sum_i(y_i-\bar y)^2}.$$

The standard regression $R^2$ and Nash–Sutcliffe efficiency [6] have the same formula on these vectors, so their reported values match. Squared Pearson correlation is a different measure and appears only in the machine-readable results.

### 2.3.2. Multi-horizon Evaluation

Each horizon is scored across 2,469 test forecast origins. The macro result averages the five horizon scores; the pooled result scores all $2,469\times5=12,345$ predicted values together. Because forecast windows overlap, those values are not independent observations for statistical inference.

### 2.3.3. Baseline Methods

Persistence and daily seasonal naive use exactly the same 2,469 complete test windows as the model. **Persistence** repeats the last observed count for all five hours. **Daily seasonal naive** uses the count exactly 24 hours before each forecast hour. **Weekly seasonal naive** uses the count at the same clock hour 168 hours earlier. It is defined for 2,414 of those windows; 55 have at least one missing prior-week hour. None of these baselines uses future information.


### 2.3.4. Forecasting Performance by Horizon

*Table 2.3. Forecast accuracy by horizon.*

| Horizon | R² | NSE | MAE | RMSE |
|---|---:|---:|---:|---:|
| t+1 | 0.9408 | 0.9408 | 34.1007 | 52.6394 |
| t+2 | 0.9152 | 0.9152 | 40.7705 | 62.8955 |
| t+3 | 0.9052 | 0.9052 | 43.3751 | 66.3678 |
| t+4 | 0.8947 | 0.8947 | 45.9726 | 69.9566 |
| t+5 | 0.8781 | 0.8781 | 49.4454 | 75.2998 |
| **Macro average** | **0.9068** | **0.9068** | **42.7329** | **65.4318** |
| **Overall pooled** | **0.9069** | **0.9069** | **42.7329** | **65.8717** |

### 2.3.5. Performance Across Forecast Horizons

Accuracy declines as we predict farther ahead: MAE rises from 34.10 at $t+1$ to 49.45 at $t+5$, while $R^2$ falls from 0.9408 to 0.8781. The decoder uses each preceding prediction as its next input, so errors can propagate across the five steps.

### 2.3.6. Comparison with Baseline Methods

*Table 2.4. Comparison with naive baselines.*

| Method | Overall MAE | Overall RMSE |
|---|---:|---:|
| Persistence | 166.89 | 234.95 |
| Daily seasonal naive | 79.99 | 132.60 |
| Weekly seasonal naive (2,414-window subset) | 64.21 | 108.01 |
| LSTM with attention (same 2,414-window subset) | 43.17 | 66.33 |
| **LSTM encoder–decoder with attention** | **42.73** | **65.87** |

The trained model has lower error than persistence and daily seasonal naive on the common 2,469-window test set. On the 2,414-window subset where a true 168-hour lag exists, the saved checkpoint also beats weekly naive (MAE 43.17 versus 64.21). Weekly naive is stronger than daily naive on its available windows. This comparison evaluates the complete model, not attention by itself.

As a learned but simple control, we fitted a direct five-output Ridge regression to the flattened 24 × 19 historical inputs used by the LSTM. It uses no future inputs or teacher forcing. We fitted on the 10,404 training windows and selected its regularization coefficient from {0.1, 1, 10, 100, 1000} using minimum MSE on the 2,603 validation windows; 0.1 was selected (validation MSE 0.2503 on standardized targets). We then evaluated it once on the same 2,469 test origins as the saved Bahdanau checkpoint. Predictions from both models were inverse-scaled and clipped at zero.

*Table 2.4a. Learned baseline on identical test targets (rentals per hour).*

| Method | Pooled MAE | Pooled RMSE | Pooled R² |
|---|---:|---:|---:|
| Direct multi-output Ridge | 51.23 | 75.13 | 0.8788 |
| Saved LSTM encoder–decoder with Bahdanau attention | **42.73** | **65.87** | **0.9069** |

The LSTM reduces pooled MAE by 8.50 rentals (16.6%) relative to Ridge on this test period. Its advantage is 2.67 at $t+1$ and 8.60 at $t+5$. This supports a benefit from the *complete nonlinear sequence model* over this linear control; it does not isolate the contribution of attention. Ridge and LSTM have different training objectives and tuning budgets, so this is a practical baseline comparison rather than a controlled architecture study. The reproducible script and full-precision scores are in [`scripts/analyze_errors.py`](../scripts/analyze_errors.py) and [`outputs/diagnostics/comparison.json`](../outputs/diagnostics/comparison.json).

### 2.3.7. Attention Ablation (24-Hour Input)

We retrained Bahdanau, the implemented general-score variant, a zero-context decoder, and a fixed mean-context decoder with seeds 42, 43, and 44. Each run used the same chronological split and test windows. Zero context supplies a zero vector in place of context; fixed mean uses the uniform average of encoder states. Both keep the downstream LSTM and readout dimensions and return uniform placeholder weights for the plotting interface. The table reports mean ± sample standard deviation across three independently trained runs; the complete per-run and per-horizon scores are in `outputs/ablation/runs.csv` and `outputs/ablation/summary.csv`.

*Table 2.5. Three-seed context ablation.*

| Decoder context | Pooled MAE | Pooled RMSE | Pooled R² | Best validation MSE |
|---|---:|---:|---:|---:|
| Zero context | 45.52 ± 2.68 | 70.60 ± 2.91 | 0.8929 ± 0.0087 | 0.2165 ± 0.0217 |
| Fixed mean context | 43.48 ± 1.67 | 67.85 ± 2.53 | 0.9011 ± 0.0074 | 0.2100 ± 0.0275 |
| Bahdanau | 43.99 ± 1.53 | 67.56 ± 1.82 | 0.9020 ± 0.0053 | 0.1885 ± 0.0113 |
| General score (`luong`) | **41.74 ± 0.52** | **65.22 ± 0.31** | **0.9087 ± 0.0009** | **0.1841 ± 0.0090** |

The general-score variant has the lowest mean test MAE and mean best-validation MSE (0.1841, compared with 0.1885 for Bahdanau). Across these three seeds, fixed mean context also performs about as well as Bahdanau. We therefore observe a benefit from giving the decoder context, but little measurable benefit from the learned Bahdanau weighting. The general-score difference is exploratory. Its score follows the general multiplicative form in [5], while this implementation queries attention before the decoder step and thus differs from the canonical Luong decoder.

*Table 2.6. Pooled test MAE for each ablation seed.*

| Seed | Zero context test MAE | Fixed mean test MAE | Bahdanau test MAE | General-score test MAE |
|---:|---:|---:|---:|---:|
| 42 | 42.7261 | 42.2705 | 42.7295 | 41.9818 |
| 43 | 48.0595 | 45.3763 | 43.5359 | 42.0932 |
| 44 | 45.7675 | 42.7797 | 45.6896 | 41.1337 |

*Table 2.7. Context ablation at the first and fifth horizons.*

| Decoder context | MAE at t+1 | MAE at t+5 |
|---|---:|---:|
| Zero context | 35.14 ± 3.63 | 52.70 ± 1.67 |
| Fixed mean context | 33.73 ± 0.77 | 50.38 ± 3.18 |
| Bahdanau | 34.38 ± 1.93 | 50.64 ± 1.08 |
| General score (`luong`) | 33.31 ± 1.32 | 47.33 ± 0.36 |

The mean MAE gap between general score and zero context grows from 1.82 at t+1 to 5.38 at t+5, suggesting the context path becomes more useful at later horizons.

The original Bahdanau checkpoint scores 42.7329 MAE, while its seed-42 retraining scores 42.7295. Table 2.6 shows that zero context at seed 42 scores 42.7261. These are distinct saved runs, even though all three round to 42.73.

Validation and test rankings do not always agree: zero context at seed 42 has best-validation MSE 0.2210, worse than Bahdanau at seed 43 (0.1945), yet its test MAE is lower (42.73 versus 43.54). This is consistent with the documented shift between periods. Across all 12 ablation runs, selected checkpoints occur at epochs 4–10; with teacher forcing decaying linearly over 35 epochs, their ratios were still about 0.37–0.46. The planned decay therefore had not reached zero at checkpoint selection.

Re-running the original Bahdanau checkpoint gives average attention weights from 0.04058 to 0.04410 per historical hour, close to uniform weighting ($1/24\approx0.04167$). This shows little concentration in the *average* weights; individual forecasts may differ. For the seed-42 ablation checkpoints, Bahdanau averages range from 0.04058 to 0.04411, while the general-score variant ranges from 0.02572 to 0.07361. The fixed-mean control and these averages do not support a claim that learned nonuniform Bahdanau weights improve accuracy here.

The first forecast horizon assigns slightly more average weight to the oldest observed hours (around $t-23$), near the same time of day on the previous day. The difference is small relative to the mean weight.

![Mean Bahdanau attention weights by forecast horizon](../outputs/figures/attention_heatmap.png)

*Figure 2.3. Mean attention weights across 2,469 test origins. The color scale spans only 0.041–0.044; uniform weight is 0.0417.*


### 2.3.8. Forecast Visualization

The forecast plot shows actual and predicted counts for the first and fifth forecast horizons over the first 168 valid test origins. Its horizontal axis indexes forecast origins, which need not be consecutive clock hours because gap-crossing windows were removed.

![Actual and predicted counts at the first and fifth horizons](../outputs/figures/forecast_comparison.png)

*Figure 2.4. Test forecasts at horizons $t+1$ and $t+5$.*

We also evaluated absolute error by target-hour groups on the same 12,345 test predictions. Group definitions use the *actual target time or value only for analysis*, never as model inputs. Rush hours are 07:00–09:00 and 17:00–19:00. High demand means actual count above 234 rentals, the 75th percentile computed from training rows. Counts below are predictions, not independent samples, because windows overlap.

*Table 2.8. Test MAE by forecast condition (rentals per hour).*

| Target condition | Predictions | Ridge MAE | LSTM MAE | LSTM mean error (prediction − actual) |
|---|---:|---:|---:|---:|
| Rush hours | 3,108 | 82.92 | 75.98 | −0.49 |
| Other hours | 9,237 | 40.57 | 31.54 | +3.14 |
| Weekend | 3,834 | 51.39 | 41.32 | +5.12 |
| Weekday | 8,511 | 51.16 | 43.37 | +0.92 |
| High demand (>234) | 5,227 | 67.47 | 59.49 | −20.10 |
| Other demand (≤234) | 7,118 | 39.31 | 30.43 | +18.62 |

The LSTM has lower MAE in every listed group, but rush-hour MAE is more than twice its other-hour MAE (75.98 versus 31.54). It also underpredicts the high-demand group by 20.10 rentals on average and overpredicts the lower-demand group by 18.62. These conditional biases indicate that the model smooths demand extremes; conditioning on the observed target also contributes to this pattern, so it should not be interpreted as a causal explanation. Adding known future calendar features or adjusting the loss for peaks are reasonable *validation-set* follow-up experiments. Group counts, bias, and per-horizon results are saved in [`outputs/diagnostics/error_groups.csv`](../outputs/diagnostics/error_groups.csv).


### 2.3.9. Limitations and Discussion

This study uses one city, one chronological test period, a 24-hour history and three ablation seeds. Results may shift on another period or input length. Attention weights describe model behavior, not the cause of individual forecasts; the horizon trend also cannot separate decoder error propagation from ordinary uncertainty. Epoch 5 was selected while teacher forcing remained near 0.44; faster schedules or different model sizes would require new training runs. We inspected all variants on the test period, so choosing a new final model requires a fresh holdout. The overlapping forecast windows also limit independence assumptions for confidence intervals.



## References

1. Fanaee-T, H. (2013). *Bike Sharing* [Dataset]. UCI Machine Learning Repository. [Dataset record](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset). [DOI](https://doi.org/10.24432/C5W894).
2. Hochreiter, S., and Schmidhuber, J. (1997). Long short-term memory. *Neural Computation*, 9(8), 1735–1780. [DOI](https://doi.org/10.1162/neco.1997.9.8.1735).
3. Sutskever, I., Vinyals, O., and Le, Q. V. (2014). Sequence to sequence learning with neural networks. *NeurIPS 27*. [Paper](https://proceedings.neurips.cc/paper_files/paper/2014/hash/5a18e133cbf9f257297f410bb7eca942-Abstract.html).
4. Bahdanau, D., Cho, K., and Bengio, Y. (2015). Neural machine translation by jointly learning to align and translate. [arXiv:1409.0473](https://arxiv.org/abs/1409.0473).
5. Luong, M.-T., Pham, H., and Manning, C. D. (2015). Effective approaches to attention-based neural machine translation. *EMNLP 2015*. [Paper](https://aclanthology.org/D15-1166/).
6. Nash, J. E., and Sutcliffe, J. V. (1970). River flow forecasting through conceptual models part I: A discussion of principles. *Journal of Hydrology*, 10(3), 282–290. [DOI](https://doi.org/10.1016/0022-1694(70)90255-6).
