================================================================================
DATA PIPELINE & PREPROCESSING GUIDE
Multi-Scale Filtering Framework — CSV Data Connector
================================================================================

OVERVIEW
========
This package connects raw CSV traffic datasets to the 3-branch filtering
framework. It handles loading, missing value imputation, normalization,
train/val/test splitting, sliding window creation, and TensorFlow dataset
generation.

FILES
=====
  data_pipeline.py        → Core loader and pipeline classes
  quickstart_example.py   → Complete working example
  README_pipeline.txt     → This file

DEPENDENCIES
============
  Python 3.8+
  TensorFlow 2.10+
  NumPy
  Pandas
  (branch1_wavelet.py, branch2_heat.py, branch3_ppr.py, fusion.py)

================================================================================
DATA FORMATS
================================================================================

1. TIME SERIES FILE (data.csv)
──────────────────────────────
Format: CSV with header row = sensor IDs, first column = timestamps

Example (METR-LA):
  timestamp,773869,767541,767542,717447,...
  2012-03-01 00:00:00,64.375,67.625,67.125,61.5,...
  2012-03-01 00:05:00,62.667,68.556,65.444,62.444,...
  ...

Notes:
  • Timestamps in any parseable format (auto-detected)
  • Missing values encoded as 0.0 (common in PEMS/METR-LA)
  • Values are speed (mph) or flow (vehicles/hour)
  • Any number of sensors (N auto-detected from columns)

2. ADJACENCY MATRIX (adj_matrix.csv)
─────────────────────────────────────
Format A — Edge List (sparse, recommended for large N):
  0 0 1.000000
  0 1 0.000000
  0 2 0.000000
  ...
  2 4 0.136553
  2 41 0.626435
  ...

  Columns: source_node  target_node  edge_weight

Format B — Dense Matrix:
  1.0,0.5,0.3,0.0,0.0
  0.5,1.0,0.4,0.0,0.0
  0.3,0.4,1.0,0.0,0.0
  0.0,0.0,0.0,1.0,0.6
  0.0,0.0,0.0,0.6,1.0

Notes:
  • Self-loops should be included (weight=1.0)
  • Weights are typically Gaussian kernel over distance
  • Auto-detection of format (3 cols = edge list, else dense)
  • If file missing, attempts to build from sensor_coords.csv

3. SENSOR COORDINATES (optional: sensor_coords.csv)
───────────────────────────────────────────────────
Format:
  sensor_id,latitude,longitude
  773869,34.0522,-118.2437
  767541,34.0689,-118.2451
  ...

Used to build adjacency if adj_matrix.csv is missing.

================================================================================
QUICK START
================================================================================

MINIMAL EXAMPLE (5 lines):
──────────────────────────
    from data_pipeline import TrafficDataLoader, FilteringPipeline

    # Load
    loader = TrafficDataLoader(data_dir='./data/METR-LA', dataset_name='metr-la')
    data = loader.prepare_all()

    # Connect to filter
    pipeline = FilteringPipeline(data, batch_size=64, use_filter=True)
    train_ds, val_ds, test_ds = pipeline.build_datasets()

    # Use with your GNN
    for x, y in train_ds:
        predictions = gnn_model(x)
        loss = mae(predictions, y)

FULL EXAMPLE:
─────────────
    See: quickstart_example.py

    python quickstart_example.py

================================================================================
CLASS API REFERENCE
================================================================================

TrafficDataLoader
─────────────────
Purpose: Load raw CSV files, preprocess, split, normalize, window.

Constructor:
    TrafficDataLoader(
        data_dir: str,              # folder with CSV files
        dataset_name: str,         # 'metr-la', 'pems-bay', 'pems04', 'pems08'
        num_timesteps: int = 12,  # history window T
        num_predict: int = 12,    # prediction horizon T'
        train_ratio: float = 0.7,
        val_ratio: float = 0.1,
        test_ratio: float = 0.2,
        normalize: bool = True,   # z-normalization
        adj_threshold: float = 0.1 # distance threshold for coord-based adj
    )

Key Methods:
    load_data(data_file='data.csv')          → raw_data (time_steps, N)
    load_adjacency(adj_file='adj_matrix.csv') → adj_matrix (N, N)
    normalize_data()                         → train/val/test normalized
    create_windows(data, T_history, T_predict) → X (samples,N,T), Y (samples,N,T')
    prepare_all()                            → complete pipeline, returns dict
    save_processed(save_dir)                 → pickle for fast reload
    load_processed(filepath)  (classmethod)  → load from pickle

Output Dict (from prepare_all()):
    {
        'X_train': (samples, N, T),
        'Y_train': (samples, N, T_pred),
        'X_val':   (samples, N, T),
        'Y_val':   (samples, N, T_pred),
        'X_test':  (samples, N, T),
        'Y_test':  (samples, N, T_pred),
        'adj':     (N, N),
        'mean':    (1, N) or None,
        'std':     (1, N) or None,
        'num_nodes': N,
        'num_timesteps': T,
        'num_predict': T_pred
    }


FilteringPipeline
─────────────────
Purpose: Connect preprocessed data to filter framework, create TF datasets.

Constructor:
    FilteringPipeline(
        data_dict: dict,          # output from TrafficDataLoader
        batch_size: int = 64,
        use_filter: bool = True,
        filter_params: dict = None  # custom init for filter parameters
    )

Key Methods:
    build_datasets()  → (train_ds, val_ds, test_ds) as tf.data.Dataset
    get_filter_output(X) → apply filter to batch (for inspection)
    get_branch_outputs(X) → dict of individual branch outputs
    get_fusion_weights() → current softmax fusion weights [w_heat, w_ppr, w_wavelet]

================================================================================
WORKFLOW DIAGRAM
================================================================================

Raw CSV Files
    │
    ├── data.csv ──────────┐
    │   (time series)      │
    │                      ▼
    │              TrafficDataLoader
    │              • load CSV
    │              • handle missing (0.0 → forward fill)
    │              • split train/val/test
    │              • z-normalize (μ, σ from train)
    │              • sliding windows
    │                      │
    │                      ▼
    │              data_dict = {
    │                  X_train, Y_train,
    │                  X_val, Y_val,
    │                  X_test, Y_test,
    │                  adj, mean, std
    │              }
    │                      │
    ├── adj_matrix.csv ────┤
    │   (graph edges)      │
    │                      ▼
    │              FilteringPipeline
    │              • create filter framework
    │              • build tf.data.Dataset
    │              • (optional) apply filter in pipeline
    │                      │
    │                      ▼
    │              TensorFlow Datasets
    │              train_ds, val_ds, test_ds
    │              Each batch: (X, Y) where X=(batch,N,T), Y=(batch,N,T_pred)
    │                      │
    │                      ▼
    │              Your GNN Backbone
    │              (DCRNN / GWNet / STGCN / GMAN)
    │                      │
    │                      ▼
    │              Predictions + Loss
    │              Filter params updated jointly via backprop

================================================================================
DATASET CONFIGURATIONS
================================================================================

┌─────────────┬─────────┬────────┬──────────┬────────────────────────────┐
│ Dataset     │ Sensors │ Type   │ Interval │ File Names                 │
├─────────────┼─────────┼────────┼──────────┼────────────────────────────┤
│ METR-LA     │ 207     │ Speed  │ 5 min    │ data.csv, adj_matrix.csv   │
│ PEMS-BAY    │ 325     │ Speed  │ 5 min    │ data.csv, adj_matrix.csv   │
│ PEMS04      │ 307     │ Flow   │ 5 min    │ data.csv, adj_matrix.csv   │
│ PEMS08      │ 170     │ Flow   │ 5 min    │ data.csv, adj_matrix.csv   │
└─────────────┴─────────┴────────┴──────────┴────────────────────────────┘

All datasets follow the same CSV format — just change dataset_name.

================================================================================
HANDLING MISSING DATA
================================================================================

Strategy (implemented in TrafficDataLoader._handle_missing):

1. Detect: Values == 0.0 in SPEED data are treated as missing
   (0 mph is unrealistic for highways; 0 flow may be legitimate)

2. Mark: Replace 0.0 with NaN

3. Impute: Forward-fill per sensor (column-wise)
   • Uses pandas fillna(method='ffill')
   • Backward-fill for any remaining NaN at sequence start

4. Result: Complete time series with no missing values

Note: For FLOW data (PEMS04/08), modify the missing_value threshold or
      disable zero-imputation if 0 flow is meaningful.

================================================================================
NORMALIZATION
================================================================================

Z-normalization: x' = (x - μ) / σ

• μ and σ computed from TRAINING data only
• Applied to all splits (train/val/test) using train stats
• Prevents data leakage from test set
• Denormalize predictions: x = x' × σ + μ

Why normalize?
  • Different sensors have different speed ranges
  • Filter parameters (θ, α) are scale-sensitive
  • Improves training stability

================================================================================
SLIDING WINDOWS
================================================================================

For time series of length L:
  • Number of windows = L - T - T_pred + 1
  • Each window: [t : t+T] → predict [t+T : t+T+T_pred]
  • Stride = 1 (every timestep)

Example: L=1000, T=12, T_pred=12
  Windows = 1000 - 12 - 12 + 1 = 977

Shape transformation:
  Raw:     (time_steps, N)          → (1000, 207)
  Window:  (samples, T, N)          → (977, 12, 207)
  Transpose: (samples, N, T)       → (977, 207, 12)  ← for our framework

================================================================================
FILTER INTEGRATION MODES
================================================================================

Mode 1: Filter in Data Pipeline (RECOMMENDED)
─────────────────────────────────────────────
    pipeline = FilteringPipeline(..., use_filter=True)
    train_ds, val_ds, test_ds = pipeline.build_datasets()

    # Filter applied in tf.data.Dataset.map()
    # Backbone sees only filtered data
    # Filter params updated during training

Mode 2: Filter in Model
───────────────────────
    pipeline = FilteringPipeline(..., use_filter=False)
    train_ds, val_ds, test_ds = pipeline.build_datasets()

    # Wrap filter + backbone
    class FilteredModel(tf.keras.Model):
        def __init__(self):
            self.filter = MultiScaleFilterFramework(...)
            self.backbone = GraphWaveNet(...)
        def call(self, x):
            x_f = self.filter(x)
            return self.backbone(x_f)

Mode 3: No Filter (Baseline)
──────────────────────────
    pipeline = FilteringPipeline(..., use_filter=False)
    # Direct backbone training for comparison

================================================================================
COMMAND LINE USAGE
================================================================================

Basic:
    python data_pipeline.py --dataset metr-la --data-dir ./data/METR-LA

With options:
    python data_pipeline.py \
        --dataset pems-bay \
        --data-dir ./data/PEMS-BAY \
        --T 12 \
        --T-pred 12 \
        --batch-size 64 \
        --save-processed ./processed

Disable filtering (baseline):
    python data_pipeline.py --dataset metr-la --no-filter

================================================================================
TROUBLESHOOTING
================================================================================

Q: "FileNotFoundError: data.csv not found"
A: Check DATA_DIR path. File should be at {DATA_DIR}/data.csv

Q: "Adjacency shape mismatch"
A: The loader auto-adjusts num_nodes to match adjacency. Check that
   adj_matrix.csv covers the same sensors as data.csv columns.

Q: "Out of memory during eigendecomposition"
A: For N > 500, use Chebyshev polynomial approximation instead of
   full eigendecomposition. Modify branch2_heat.py and branch3_ppr.py.

Q: "All predictions are the same"
A: Check if data is constant after normalization. Verify std > 0.

Q: "Fusion weights don't change"
A: Ensure filter parameters are included in optimizer variables:
   optimizer.apply_gradients(zip(grads, model.trainable_variables))

================================================================================
PERFORMANCE TIPS
================================================================================

1. Pre-process once, save pickle:
   loader.prepare_all()
   loader.save_processed('./processed')
   # Later:
   data = TrafficDataLoader.load_processed('./processed/metr-la_processed.pkl')

2. Use tf.data optimizations:
   .cache()     → cache in memory after first epoch
   .prefetch()  → overlap preprocessing and training

3. Batch size tuning:
   • METR-LA (207 nodes): batch_size=64 fits in 8GB VRAM
   • PEMS-BAY (325 nodes): batch_size=32 for 8GB, 64 for 16GB

4. Gradient clipping:
   Always clip to [-5, 5] as per paper for stable filter training.

================================================================================
CITATION
================================================================================

If you use this pipeline, cite the original paper:
    "Plug and Play: Multi-Channel Filtering for Spatio-Temporal Forecasting"

================================================================================
END OF README
================================================================================
