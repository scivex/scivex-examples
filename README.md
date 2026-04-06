# Scivex Examples

Runnable examples demonstrating the [Scivex](https://github.com/scivex/scivex) scientific computing library — **132 Rust examples** and **39 Python (pyscivex) examples** across 15 modules (including GPU).

## Quick Start

```bash
# Rust examples
cargo run --release --bin tensor_basics
cargo run --release --bin ml_linear_models
cargo run --release --bin nn_training

# Python examples (requires: pip install pyscivex)
python3 python/core/tensor_basics.py
python3 python/ml/linear_models.py
python3 python/nn/layers.py
```

## Rust Examples (`src/bin/`)

| Module | Count | Examples |
|--------|-------|---------|
| **Core** | 10 | `tensor_basics`, `tensor_reshape`, `core_indexing`, `linalg_blas`, `linalg_decomp`, `linalg_qr`, `linalg_advanced`, `fft_basics`, `random_basics`, `math_sort_sparse` |
| **Frame** | 4 | `dataframe_basics`, `frame_filter_sort`, `frame_groupby`, `frame_joins` |
| **IO** | 4 | `io_csv`, `io_json`, `io_parquet`, `io_npy` |
| **Stats** | 11 | `stats_descriptive`, `stats_distributions`, `stats_hypothesis`, `stats_correlation`, `stats_regression`, `stats_timeseries`, `stats_bayesian`, `stats_forecasting`, `stats_glm`, `stats_kalman`, `stats_survival` |
| **Optim** | 8 | `optim_root_finding`, `optim_minimize`, `optim_integration`, `optim_interpolation`, `optim_ode`, `optim_pde`, `optim_curve_fit`, `optim_linprog` |
| **ML** | 13 | `ml_linear_models`, `ml_trees`, `ml_ensemble`, `ml_gradient_boosting`, `ml_svm`, `ml_neighbors`, `ml_clustering`, `ml_pca`, `ml_preprocessing`, `ml_pipeline`, `ml_cross_validation`, `ml_metrics`, `ml_train_test` |
| **NN** | 15 | `nn_autograd_basics`, `nn_layers`, `nn_sequential`, `nn_loss_functions`, `nn_optimizers`, `nn_adam_optimizer`, `nn_training`, `nn_conv`, `nn_rnn`, `nn_attention`, `nn_embedding`, `nn_data_loader`, `nn_init`, `nn_schedulers`, `nn_save_load` |
| **Image** | 9 | `image_transforms`, `image_filters`, `image_histogram`, `image_color`, `image_color_morph`, `image_drawing`, `image_draw`, `image_morphology`, `image_segment` |
| **Signal** | 8 | `signal_filtering`, `signal_spectral`, `signal_windows`, `signal_resample`, `signal_wavelet`, `signal_mfcc`, `signal_peaks`, `signal_noise_reduction` |
| **Graph** | 8 | `graph_basics`, `graph_algorithms`, `graph_shortest_path`, `graph_centrality`, `graph_connectivity`, `graph_advanced`, `graph_flow`, `graph_mst` |
| **NLP** | 11 | `nlp_tokenization`, `nlp_tfidf`, `nlp_similarity`, `nlp_vectorize`, `nlp_word2vec`, `nlp_embeddings`, `nlp_stemming`, `nlp_sentiment`, `nlp_pos_tagging`, `nlp_ner`, `nlp_lda` |
| **Sym** | 7 | `sym_expressions`, `sym_calculus`, `sym_equations`, `sym_polynomial`, `sym_solving`, `sym_integration`, `sym_taylor` |
| **RL** | 5 | `rl_cartpole`, `rl_gridworld`, `rl_mountain_car`, `rl_dqn`, `rl_replay_buffer` |
| **Viz** | 10 | `viz_plotting`, `viz_scatter`, `viz_bar_histogram`, `viz_heatmap`, `viz_area_contour`, `viz_pie_box`, `viz_subplots`, `viz_violin`, `viz_joint_plot`, `viz_pair_plot` |
| **GPU** | 4 | `gpu_basics`, `gpu_arithmetic`, `gpu_matmul`, `gpu_neural_net` |
| **Integration** | 5 | `integration_data_analysis`, `integration_eda`, `integration_ml_pipeline`, `integration_nn_classification`, `integration_signal_analysis` |

## Python Examples (`python/`)

| Module | Examples |
|--------|---------|
| **core** | `tensor_basics.py`, `fft.py`, `linalg.py` |
| **frame** | `dataframe_basics.py`, `groupby_join.py` |
| **io** | `csv_json.py` (alias: `parquet.py`) |
| **stats** | `descriptive.py`, `hypothesis.py`, `correlation.py`, `regression.py` |
| **optim** | `root_finding.py`, `minimize.py`, `ode.py` |
| **ml** | `linear_models.py`, `trees.py`, `clustering.py`, `pipeline.py` |
| **nn** | `autograd_basics.py`, `layers.py`, `training.py` |
| **image** | `transforms.py`, `filters.py` |
| **signal** | `filtering.py`, `spectral.py` |
| **graph** | `algorithms.py`, `shortest_path.py` |
| **nlp** | `tokenization.py`, `similarity.py` |
| **sym** | `calculus.py`, `simplification.py` |
| **rl** | `cartpole.py`, `gridworld.py` |
| **viz** | `plotting.py`, `charts.py` |
| **gpu** | `basics.py`, `arithmetic.py`, `matmul.py`, `neural_net.py` |

## License

MIT
