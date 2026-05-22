"""
Quick-Start Example: METR-LA with Multi-Scale Filtering
========================================================
This script demonstrates the complete workflow from raw CSV files
to filtered TensorFlow datasets ready for GNN training.

Prerequisites:
  - branch1_wavelet.py, branch2_heat.py, branch3_ppr.py, fusion.py
  - data_pipeline.py (this file's loader)
  - Raw data in CSV format

Expected directory structure:
  ./data/METR-LA/
  ├── data.csv          (time series: timestamp, sensor0, sensor1, ...)
  └── adj_matrix.csv    (edge list: src dst weight)
"""

import numpy as np
import tensorflow as tf
from data_pipeline import TrafficDataLoader, FilteringPipeline

# =============================================================================
# CONFIGURATION
# =============================================================================

DATASET = 'metr-la'          # or 'pems-bay', 'pems04', 'pems08'
DATA_DIR = './data/METR-LA'  # path to your dataset folder
T_HISTORY = 12               # input timesteps (1 hour at 5-min intervals)
T_PREDICT = 12               # prediction horizon
BATCH_SIZE = 64
USE_FILTER = True

# =============================================================================
# STEP 1: LOAD DATA
# =============================================================================

print("=" * 70)
print("STEP 1: Loading Traffic Data")
print("=" * 70)

loader = TrafficDataLoader(
    data_dir=DATA_DIR,
    dataset_name=DATASET,
    num_timesteps=T_HISTORY,
    num_predict=T_PREDICT,
    normalize=True,           # z-normalization
    train_ratio=0.7,
    val_ratio=0.1,
    test_ratio=0.2
)

# Load everything
data_dict = loader.prepare_all()

# data_dict contains:
#   'X_train', 'Y_train'  → training windows
#   'X_val', 'Y_val'      → validation windows
#   'X_test', 'Y_test'    → test windows
#   'adj'                 → adjacency matrix (N, N)
#   'mean', 'std'         → normalization stats
#   'num_nodes', 'num_timesteps', 'num_predict'

print(f"
Data loaded successfully!")
print(f"  Nodes: {data_dict['num_nodes']}")
print(f"  History: {data_dict['num_timesteps']} steps")
print(f"  Predict: {data_dict['num_predict']} steps")

# =============================================================================
# STEP 2: CREATE FILTERING PIPELINE
# =============================================================================

print("
" + "=" * 70)
print("STEP 2: Creating Multi-Scale Filter Framework")
print("=" * 70)

# Optional: customize filter initialization
filter_init = {
    'beta': 1.0,              # preserve trend
    'alpha': 1.0,             # initial detail scaling
    'theta_tilde': 1.0,       # → θ ≈ 1.31 (diffusion strength)
    'gamma1_tilde': -0.5,     # → γ₁ ≈ 0.38 (fractional order)
    'alpha_tilde': 0.5,       # → α ≈ 0.62 (teleport probability)
    'gamma2_tilde': -1.0,     # → γ₂ ≈ 0.27 (fractional power)
    'fusion_logits': [0.5, -0.3, 1.2]  # wavelet gets highest weight
}

pipeline = FilteringPipeline(
    data_dict=data_dict,
    batch_size=BATCH_SIZE,
    use_filter=USE_FILTER,
    filter_params=filter_init
)

# =============================================================================
# STEP 3: BUILD TENSORFLOW DATASETS
# =============================================================================

print("
" + "=" * 70)
print("STEP 3: Building TensorFlow Datasets")
print("=" * 70)

train_ds, val_ds, test_ds = pipeline.build_datasets()

# Inspect a batch
for x_batch, y_batch in train_ds.take(1):
    print(f"
Sample batch:")
    print(f"  Input shape:  {x_batch.shape}  (batch, N, T)")
    print(f"  Target shape: {y_batch.shape}  (batch, N, T_pred)")

    # Check fusion weights
    weights = pipeline.get_fusion_weights()
    if weights is not None:
        print(f"
  Fusion weights:")
        print(f"    Heat:    {weights[0].numpy():.4f}")
        print(f"    PPR:     {weights[1].numpy():.4f}")
        print(f"    Wavelet: {weights[2].numpy():.4f}")
    break

# =============================================================================
# STEP 4: INTEGRATE WITH BACKBONE (Example)
# =============================================================================

print("
" + "=" * 70)
print("STEP 4: Integration with GNN Backbone")
print("=" * 70)

# Example: Simple integration pattern
# Replace `YourGNNModel` with DCRNN, GWNet, STGCN, GMAN, etc.

class FilteredGNN(tf.keras.Model):
    """
    Wrapper that applies filtering before backbone prediction.

    The filter parameters are jointly trained with the backbone.
    """

    def __init__(self, filter_framework, backbone_model):
        super(FilteredGNN, self).__init__()
        self.filter = filter_framework
        self.backbone = backbone_model

    def call(self, inputs, training=None):
        # inputs: (batch, N, T) — raw or pre-filtered
        # If filter is in data pipeline, this is already filtered
        # If filter is in model, apply here:
        # x_filtered = self.filter(inputs)

        predictions = self.backbone(inputs, training=training)
        return predictions


# =============================================================================
# STEP 5: TRAINING LOOP (Example)
# =============================================================================

print("
" + "=" * 70)
print("STEP 5: Example Training Loop")
print("=" * 70)

def train_example(pipeline, epochs=5):
    """
    Minimal training example.

    In practice, replace with your actual backbone model and training logic.
    """

    # Dummy backbone for demonstration
    # Replace with: from models import GraphWaveNet
    class DummyBackbone(tf.keras.Model):
        def __init__(self, N, T_in, T_out):
            super().__init__()
            self.dense = tf.keras.layers.Dense(T_out)

        def call(self, x):
            # x: (batch, N, T_in)
            # Simple: flatten time, predict per node
            return self.dense(x)  # (batch, N, T_out)

    # Create models
    backbone = DummyBackbone(
        N=data_dict['num_nodes'],
        T_in=T_HISTORY,
        T_out=T_PREDICT
    )

    # If filter is NOT in data pipeline, wrap it with model
    # model = FilteredGNN(pipeline.filter_framework, backbone)
    # Otherwise, backbone operates on already-filtered data
    model = backbone

    # Optimizer
    optimizer = tf.keras.optimizers.Adam(learning_rate=0.001)

    # Loss
    loss_fn = tf.keras.losses.MeanAbsoluteError()

    # Metrics
    train_mae = tf.keras.metrics.MeanAbsoluteError()
    val_mae = tf.keras.metrics.MeanAbsoluteError()

    print(f"
Starting training for {epochs} epochs...
")

    for epoch in range(epochs):
        # Training
        train_mae.reset_states()

        for x_batch, y_batch in pipeline.train_ds:
            with tf.GradientTape() as tape:
                predictions = model(x_batch, training=True)
                loss = loss_fn(y_batch, predictions)

            # Get all trainable variables (includes filter params if wrapped)
            grads = tape.gradient(loss, model.trainable_variables)

            # Gradient clipping (as per paper)
            clipped_grads = [tf.clip_by_value(g, -5.0, 5.0) 
                           for g in grads if g is not None]

            optimizer.apply_gradients(zip(clipped_grads, model.trainable_variables))
            train_mae.update_state(y_batch, predictions)

        # Validation
        val_mae.reset_states()
        for x_batch, y_batch in pipeline.val_ds:
            predictions = model(x_batch, training=False)
            val_mae.update_state(y_batch, predictions)

        print(f"Epoch {epoch+1}/{epochs} — "
              f"Train MAE: {train_mae.result().numpy():.4f}, "
              f"Val MAE: {val_mae.result().numpy():.4f}")

    # Test evaluation
    test_mae = tf.keras.metrics.MeanAbsoluteError()
    for x_batch, y_batch in pipeline.test_ds:
        predictions = model(x_batch, training=False)
        test_mae.update_state(y_batch, predictions)

    print(f"
Test MAE: {test_mae.result().numpy():.4f}")

    return model


# Run training (comment out if you just want to inspect pipeline)
# trained_model = train_example(pipeline, epochs=5)

# =============================================================================
# STEP 6: INSPECT FILTER EFFECTS
# =============================================================================

print("
" + "=" * 70)
print("STEP 6: Inspecting Filter Effects")
print("=" * 70)

# Get a sample and compare before/after filtering
sample_x = data_dict['X_test'][0:1]  # (1, N, T)
sample_x_tf = tf.constant(sample_x, dtype=tf.float32)

if USE_FILTER and pipeline.filter_framework is not None:
    # Get individual branch outputs
    branch_outs = pipeline.get_branch_outputs(sample_x_tf)

    print(f"
Sample shape: {sample_x_tf.shape}")
    print(f"
Branch outputs:")
    for name, tensor in branch_outs.items():
        print(f"  {name:10s}: mean={tf.reduce_mean(tensor).numpy():.3f}, "
              f"std={tf.math.reduce_std(tensor).numpy():.3f}")

    # Compare statistics
    print(f"
Comparison (Node 0, all timesteps):")
    print(f"  Original:  {sample_x[0, 0, :]}")
    if 'fused' in branch_outs:
        fused_np = branch_outs['fused'].numpy()
        print(f"  Filtered:  {fused_np[0, 0, :]}")
else:
    print("Filtering disabled. Enable with USE_FILTER=True")

# =============================================================================
# DONE
# =============================================================================

print("
" + "=" * 70)
print("PIPELINE COMPLETE")
print("=" * 70)
print("
Next steps:")
print("  1. Replace DummyBackbone with your actual GNN (DCRNN/GWNet/STGCN/GMAN)")
print("  2. Tune hyperparameters (learning rate, batch size, filter init)")
print("  3. Run full training with early stopping")
print("  4. Compare Baseline vs +Filter performance")
