================================================================================
MULTI-SCALE SPATIO-TEMPORAL FILTERING FRAMEWORK
TensorFlow Implementation — Code Structure Guide
================================================================================

PAPER REFERENCE:
    "Plug and Play: Multi-Channel Filtering for Traffic Prediction"
    Proposes a universal learnable filter module with three parallel branches:
    (1) Wavelet-based temporal denoising
    (2) Constrained fractional heat kernel spatial smoothing  
    (3) Constrained fractional PPR spatial diffusion
    + Adaptive three-branch fusion

================================================================================
FILE STRUCTURE
================================================================================

📁 /mnt/agents/output/
│
├── 📄 branch1_wavelet.py      →  Branch 1: Wavelet-Based Temporal Filter
├── 📄 branch2_heat.py         →  Branch 2: Constrained Fractional Heat Kernel
├── 📄 branch3_ppr.py          →  Branch 3: Constrained Fractional PPR Filter
├── 📄 fusion.py               →  Fusion Module + Complete Framework
└── 📄 README.txt              →  This file

================================================================================
FILE DESCRIPTIONS
================================================================================

1. branch1_wavelet.py
   ───────────────────
   CLASS: WaveletFilter(tf.keras.layers.Layer)

   PURPOSE: Temporal denoising via multi-resolution wavelet decomposition.

   INPUT:    X ∈ R^(batch × N × T)  where N=nodes, T=timesteps
   OUTPUT:   X̃_wavelet ∈ R^(batch × N × T)  (same shape, denoised)

   KEY OPERATIONS:
     • Pad to dyadic length: T → T' = 2^J where J = ⌈log₂ T⌉
     • Haar wavelet transform: Y = X_padded · W^T
     • Learnable per-node, per-scale scaling: β (trend), α₁…α_J (details)
     • Inverse DWT + crop to original T

   LEARNABLE PARAMETERS (data-invariant count):
     • β:        (N,) scalars  →  N params
     • α₁…α_J:   J × (N,)     →  J·N params
     Total: N·(J+1)  where J = ⌈log₂ T⌉

   CONFIGURABLE:
     • num_nodes     : N (auto-detected if None)
     • num_timesteps : T (default=12)
     • init_beta     : initial trend scaling (default=1.0)
     • init_alpha    : initial detail scaling (default=1.0)


2. branch2_heat.py
   ─────────────────
   CLASS: HeatKernelFilter(tf.keras.layers.Layer)

   PURPOSE: Spatial smoothing via graph spectral heat kernel diffusion.

   INPUT:    (X, adj_matrix) where X∈R^(batch×N×T), adj∈R^(N×N)
   OUTPUT:   X̃_heat ∈ R^(batch × N × T)

   KEY OPERATIONS:
     • Build symmetric normalized Laplacian: L_sym = I - D^{-1/2} A D^{-1/2}
     • Constrain parameters: θ = softplus(θ̃) > 0, γ₁ = σ(γ̃₁) ∈ (0,1)
     • Spectral decomposition: L = UΛU^T
     • Fractional power: Λ^{γ₁} = diag(λ_m^{γ₁})
     • Heat kernel: H = U · exp(-θ·Λ^{γ₁}) · U^T
     • Apply per timestep: X̃_{:,t} = H · X_{:,t}

   LEARNABLE PARAMETERS (fixed, data-invariant):
     • θ̃:  1 scalar (raw, unconstrained)
     • γ̃₁: 1 scalar (raw, unconstrained)
     Total: 2 params (regardless of N!)

   CONSTRAINTS (enforced via transformations):
     • θ > 0  (softplus)
     • γ₁ ∈ (0,1)  (sigmoid)

   CONFIGURABLE:
     • num_nodes      : N (auto-detected if None)
     • num_timesteps  : T (default=12)
     • init_theta_tilde   : raw θ init (default=0.0)
     • init_gamma1_tilde  : raw γ₁ init (default=0.0)
     • gradient_clip      : clip value (default=5.0)


3. branch3_ppr.py
   ─────────────────
   CLASS: PPRFilter(tf.keras.layers.Layer)

   PURPOSE: Adaptive spatial diffusion via fractional personalized PageRank.

   INPUT:    (X, adj_matrix) where X∈R^(batch×N×T), adj∈R^(N×N)
   OUTPUT:   X̃_ppr ∈ R^(batch × N × T)

   KEY OPERATIONS:
     • Build random walk: P = D^{-1} A
     • Symmetrize: P̃ = D^{-1/2} A D^{-1/2}
     • Constrain parameters: α = σ(α̃) ∈ (0,1), γ₂ = σ(γ̃₂) ∈ (0,1)
     • Spectral decomposition: P̃ = UMU^T
     • Fractional power: |M|^{γ₂} = diag(|μ_m|^{γ₂})
     • PPR filter: H_PPR = α·I + (1-α)·P^{(γ₂)}
     • Apply per timestep: X̃_{:,t} = H_PPR · X_{:,t}

   LEARNABLE PARAMETERS (fixed, data-invariant):
     • α̃:  1 scalar (raw)
     • γ̃₂: 1 scalar (raw)
     Total: 2 params (regardless of N!)

   CONSTRAINTS:
     • α ∈ (0,1)  (sigmoid) — teleport probability
     • γ₂ ∈ (0,1) (sigmoid) — fractional diffusion depth

   CONFIGURABLE:
     • num_nodes      : N (auto-detected if None)
     • num_timesteps  : T (default=12)
     • init_alpha_tilde   : raw α init (default=0.0)
     • init_gamma2_tilde  : raw γ₂ init (default=0.0)
     • gradient_clip      : clip value (default=5.0)


4. fusion.py
   ──────────
   CLASSES:
     • ThreeBranchFusion(tf.keras.layers.Layer)  — fusion module
     • MultiScaleFilterFramework(tf.keras.Model) — complete pipeline

   PURPOSE: Adaptive weighted combination of three branch outputs.

   INPUT:    [X_wavelet, X_heat, X_ppr]  (list of 3 tensors, each batch×N×T)
   OUTPUT:   X̃_out ∈ R^(batch × N × T)

   KEY OPERATIONS:
     • Raw logits: z̃ = [z̃_heat, z̃_ppr, z̃_wavelet] ∈ R³
     • Softmax: w = softmax(z̃) → w_m ∈ (0,1), Σw_m = 1
     • Weighted sum: X̃_out = w_heat·X̃_heat + w_ppr·X̃_ppr + w_wavelet·X̃_wavelet

   LEARNABLE PARAMETERS:
     • z̃: 3 scalars (raw logits)
     Total: 3 params (fixed!)

   COMPLETE FRAMEWORK (MultiScaleFilterFramework):
     Combines all 3 branches + fusion into one callable model.

     USAGE:
       framework = MultiScaleFilterFramework(
           num_nodes=207,      # METR-LA
           num_timesteps=12,   # 1 hour history
           adj_matrix=adj      # (N,N) weighted adjacency
       )
       X_filtered = framework(X_raw)  # X_raw: (batch, 207, 12)
       # X_filtered: (batch, 207, 12) → feed into DCRNN/GWNet/STGCN/GMAN

   CONFIGURABLE:
     • num_nodes     : N
     • num_timesteps : T (default=12)
     • init_logits   : [z̃_heat, z̃_ppr, z̃_wavelet] (default=[0,0,0])
     • gradient_clip : clip value (default=5.0)

================================================================================
DATA INVARIANCE
================================================================================

All modules are DATA-INVARIANT:

• NUM_NODES (N): 
  - Auto-detected from input shape if not specified
  - Can be any integer: 5, 207 (METR-LA), 325 (PEMS-BAY), 307 (PEMS04), etc.
  - Only affects parameter shapes, not computation graph

• NUM_TIMESTEPS (T):
  - Configurable at initialization (default=12)
  - Wavelet branch auto-computes dyadic padding: T → T' = 2^⌈log₂ T⌉
  - Heat and PPR branches operate per-timestep, independent of T

• ADJACENCY MATRIX:
  - Provided as input (heat, ppr) or at framework initialization
  - Weighted edges supported (not just binary)
  - Self-loops should be included (weight=1.0)

================================================================================
PARAMETER COUNT SUMMARY
================================================================================

For N nodes and T timesteps (J = ⌈log₂ T⌉):

┌─────────────────────┬─────────────────┬─────────────────────────────┐
│ Component           │ Parameters      │ Scales with                 │
├─────────────────────┼─────────────────┼─────────────────────────────┤
│ Wavelet Branch      │ N × (J + 1)     │ N (per-node adaptivity)     │
│ Heat Kernel Branch  │ 2               │ Fixed (data-invariant)      │
│ PPR Branch          │ 2               │ Fixed (data-invariant)      │
│ Fusion Module       │ 3               │ Fixed (3 branches)          │
├─────────────────────┼─────────────────┼─────────────────────────────┤
│ TOTAL EXTRA         │ N(J+1) + 7      │ Dominated by wavelet branch │
└─────────────────────┴─────────────────┴─────────────────────────────┘

Example: N=207, T=12 (J=4)
  Wavelet:  207 × 5 = 1,035
  Heat:     2
  PPR:      2
  Fusion:   3
  TOTAL:    1,042 parameters

Compare to backbone (DCRNN/GWNet): millions of parameters
→ Filter overhead is ~0.05% of total model size!

================================================================================
USAGE WORKFLOW
================================================================================

STEP 1: Load your data
─────────────────────
    import pandas as pd
    import numpy as np

    # Load time series (METR-LA format)
    df = pd.read_csv('metr-la.csv', index_col=0)
    # df shape: (time_steps, N) where N=207 sensors

    # Load adjacency matrix (sparse edge list format)
    # Format: source target weight
    adj_df = pd.read_csv('adj_matrix.csv', sep=' ', header=None, 
                         names=['src', 'dst', 'weight'])

    # Build dense adjacency matrix
    N = 207  # or auto-detect from df columns
    adj = np.zeros((N, N))
    for _, row in adj_df.iterrows():
        i, j, w = int(row['src']), int(row['dst']), row['weight']
        if i < N and j < N:
            adj[i, j] = w

    # Add self-loops
    np.fill_diagonal(adj, 1.0)

    adj_tensor = tf.constant(adj, dtype=tf.float32)


STEP 2: Prepare sliding windows
──────────────────────────────
    T = 12   # history window (1 hour at 5-min intervals)
    T_pred = 12  # prediction horizon

    def create_windows(data, T_history, T_pred):
        """data: numpy array (time_steps, N)"""
        X, Y = [], []
        for t in range(len(data) - T_history - T_pred + 1):
            X.append(data[t:t+T_history])      # (T, N)
            Y.append(data[t+T_history:t+T_history+T_pred])  # (T_pred, N)
        return np.array(X), np.array(Y)  # X: (samples, T, N), Y: (samples, T_pred, N)

    X_raw, Y_target = create_windows(df.values, T, T_pred)

    # Transpose to (samples, N, T) for our framework
    X_raw = np.transpose(X_raw, (0, 2, 1))  # (samples, N, T)
    Y_target = np.transpose(Y_target, (0, 2, 1))


STEP 3: Create filtering framework
──────────────────────────────────
    from fusion import MultiScaleFilterFramework

    filter_framework = MultiScaleFilterFramework(
        num_nodes=N,
        num_timesteps=T,
        adj_matrix=adj_tensor,
        init_params={
            'beta': 1.0,
            'alpha': 1.0,
            'theta_tilde': 1.0,    # → θ ≈ 1.31
            'gamma1_tilde': -0.5,  # → γ₁ ≈ 0.38
            'alpha_tilde': 0.5,    # → α ≈ 0.62
            'gamma2_tilde': -1.0,  # → γ₂ ≈ 0.27
            'fusion_logits': [0.5, -0.3, 1.2]  # → wavelet dominant
        }
    )


STEP 4: Integrate with backbone (example: GWNet)
────────────────────────────────────────────────
    # Option A: Sequential model
    from tensorflow.keras import Model
    from some_gnn_lib import GraphWaveNet  # your backbone

    class FilteredGWNet(Model):
        def __init__(self, filter_framework, backbone):
            super().__init__()
            self.filter = filter_framework
            self.backbone = backbone

        def call(self, inputs):
            X_raw, adj = inputs
            X_filtered = self.filter((X_raw, adj))  # denoise first
            predictions = self.backbone(X_filtered)    # then predict
            return predictions

    # Option B: Direct usage
    X_filtered = filter_framework(X_raw)  # (batch, N, T)
    predictions = gw_net(X_filtered)        # (batch, N, T_pred)


STEP 5: Train end-to-end
────────────────────────
    # All filter parameters are jointly optimized with backbone
    optimizer = tf.keras.optimizers.Adam(learning_rate=0.001)

    @tf.function
    def train_step(X, Y, adj):
        with tf.GradientTape() as tape:
            X_filtered = filter_framework((X, adj))
            predictions = backbone(X_filtered)
            loss = tf.reduce_mean(tf.abs(predictions - Y))  # MAE

        # Gradients flow through filter → backbone
        grads = tape.gradient(loss, 
                              filter_framework.trainable_variables + 
                              backbone.trainable_variables)

        # Apply gradient clipping (as per paper)
        clipped_grads = [tf.clip_by_value(g, -5.0, 5.0) 
                         for g in grads if g is not None]

        optimizer.apply_gradients(zip(clipped_grads,
                                      filter_framework.trainable_variables + 
                                      backbone.trainable_variables))
        return loss

================================================================================
FILE DEPENDENCIES
================================================================================

branch1_wavelet.py  →  standalone (no dependencies)
branch2_heat.py     →  standalone (no dependencies)
branch3_ppr.py      →  standalone (no dependencies)
fusion.py           →  imports from branch1, branch2, branch3
                      (or includes stubs if run standalone)

To use together:
    from branch1_wavelet import WaveletFilter
    from branch2_heat import HeatKernelFilter
    from branch3_ppr import PPRFilter
    from fusion import ThreeBranchFusion, MultiScaleFilterFramework

================================================================================
KEY DESIGN DECISIONS
================================================================================

1. Matrix-based Haar wavelet (not pywt):
   - Differentiable through TensorFlow ops
   - Works in tf.function / graph mode
   - No external dependencies

2. Eigendecomposition for spectral filtering:
   - tf.linalg.eigh for symmetric matrices
   - Suitable for N < 500 (METR-LA: 207, PEMS-BAY: 325)
   - For larger N, consider Chebyshev polynomial approximation

3. Constrained parameters via transformations:
   - softplus for θ > 0
   - sigmoid for γ₁, α, γ₂ ∈ (0,1)
   - Gradients flow naturally through chain rule

4. Einsum for batched graph filtering:
   - tf.einsum('ij,bjt->bit', H, X) handles batch dimension cleanly
   - More efficient than loop over timesteps

================================================================================
TESTING EACH FILE
================================================================================

Run each file standalone to verify:

    python branch1_wavelet.py
    python branch2_heat.py
    python branch3_ppr.py
    python fusion.py

Each includes a __main__ block with synthetic data test.

================================================================================
CITATION
================================================================================

If you use this code, please cite the original paper:

    "Plug and Play: Multi-Channel Filtering for Spatio-Temporal Forecasting"
    (arXiv preprint / conference paper)

================================================================================
CONTACT / ISSUES
================================================================================

For questions about implementation:
- TensorFlow version: 2.x (tested on TF 2.10+)
- Python version: 3.8+
- GPU recommended for N > 200

Known limitations:
- Eigendecomposition O(N³) — use Chebyshev approx for N > 1000
- Haar wavelet only — Daubechies/other wavelets require different matrices
- Dense adjacency assumed — sparse support via tf.sparse for large N

================================================================================
END OF README
================================================================================
