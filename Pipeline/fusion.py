"""
Adaptive Three-Branch Fusion Module
=====================================
Data-invariant implementation using TensorFlow.
Combines outputs from Wavelet, Heat Kernel, and PPR branches.

Input:  Three filtered outputs, each ∈ R^(N × T)
        X_wavelet, X_heat, X_ppr  (batch, N, T)
Output: X_out ∈ R^(N × T)  (fused, denoised representation)

Key features:
- Learnable fusion weights via softmax over raw logits
- Positive weights summing to 1
- Configurable T (default=12)
- Data-invariant: auto-detects N from input
- Minimal parameters: only 3 scalars for fusion weights
"""

import tensorflow as tf
import numpy as np


class ThreeBranchFusion(tf.keras.layers.Layer):
    """
    Adaptive fusion of three filtered branches.

    Parameters:
    -----------
    num_nodes : int
        Number of sensors/nodes (N). Auto-detected from input if None.
    num_timesteps : int
        Length of time window (T). Default=12.
    init_logits : list of float
        Initial raw logits for [heat, ppr, wavelet]. Default=[0.0, 0.0, 0.0].
    gradient_clip : float
        Gradient clipping threshold. Default=5.0.
    """

    def __init__(self, num_nodes=None, num_timesteps=12,
                 init_logits=[0.0, 0.0, 0.0],
                 gradient_clip=5.0, **kwargs):
        super(ThreeBranchFusion, self).__init__(**kwargs)

        self.num_nodes = num_nodes
        self.T = num_timesteps
        self.init_logits = init_logits
        self.gradient_clip = gradient_clip

    def build(self, input_shape):
        """Create learnable fusion logits."""
        # input_shape is a list of 3 shapes: [(batch, N, T), (batch, N, T), (batch, N, T)]
        if self.num_nodes is None:
            self.num_nodes = int(input_shape[0][1])

        # Raw logits: z̃ = [z̃_heat, z̃_ppr, z̃_wavelet]
        self.z_tilde = self.add_weight(
            name='z_tilde',
            shape=(3,),
            initializer=tf.keras.initializers.Constant(self.init_logits),
            trainable=True
        )

        super(ThreeBranchFusion, self).build(input_shape)

    def _compute_fusion_weights(self):
        """
        Apply softmax to raw logits to get positive weights summing to 1.
        w = softmax(z̃)
        """
        # Softmax over the 3 branches
        w = tf.nn.softmax(self.z_tilde)

        return w  # shape: (3,)

    def call(self, inputs, training=None):
        """
        Forward pass: fuse three branch outputs.

        inputs: list of 3 tensors [X_wavelet, X_heat, X_ppr]
            Each: (batch_size, N, T)

        Output: (batch_size, N, T)
        """
        X_wavelet, X_heat, X_ppr = inputs

        batch_size = tf.shape(X_wavelet)[0]
        N = self.num_nodes
        T = self.T

        # ============================================
        # Step 1: Compute fusion weights
        # ============================================
        w = self._compute_fusion_weights()

        # w[0] = w_heat, w[1] = w_ppr, w[2] = w_wavelet
        w_heat = w[0]
        w_ppr = w[1]
        w_wavelet = w[2]

        # ============================================
        # Step 2: Weighted fusion
        # ============================================
        # X̃_out = w_heat·X̃_heat + w_ppr·X̃_ppr + w_wavelet·X̃_wavelet

        # Expand weights for broadcasting: (3,) → (1, 1, 1, 3) then split
        # Or simpler: multiply each branch by its scalar weight
        X_out = (w_heat * X_heat + 
                 w_ppr * X_ppr + 
                 w_wavelet * X_wavelet)

        return X_out

    def get_fusion_weights(self):
        """Return current fusion weights (for inspection)."""
        return self._compute_fusion_weights()

    def get_config(self):
        config = super(ThreeBranchFusion, self).get_config()
        config.update({
            'num_nodes': self.num_nodes,
            'num_timesteps': self.T,
            'init_logits': self.init_logits,
            'gradient_clip': self.gradient_clip,
        })
        return config


# =============================================================================
# COMPLETE FILTERING FRAMEWORK (All 3 Branches + Fusion)
# =============================================================================

class MultiScaleFilterFramework(tf.keras.Model):
    """
    Complete multi-scale filtering framework combining all 3 branches + fusion.
    Plug-and-play: prepend to any GNN-based forecaster.

    Parameters:
    -----------
    num_nodes : int
        Number of sensors (N).
    num_timesteps : int
        Time window length (T). Default=12.
    adj_matrix : tf.Tensor
        Graph adjacency matrix (N, N).
    init_params : dict
        Initial values for all learnable parameters.
    """

    def __init__(self, num_nodes, num_timesteps=12, adj_matrix=None,
                 init_params=None, **kwargs):
        super(MultiScaleFilterFramework, self).__init__(**kwargs)

        self.num_nodes = num_nodes
        self.T = num_timesteps
        self.adj_matrix = adj_matrix

        # Default init parameters
        if init_params is None:
            init_params = {}

        # Create three branches
        self.wavelet_branch = WaveletFilter(
            num_nodes=num_nodes,
            num_timesteps=num_timesteps,
            init_beta=init_params.get('beta', 1.0),
            init_alpha=init_params.get('alpha', 1.0)
        )

        self.heat_branch = HeatKernelFilter(
            num_nodes=num_nodes,
            num_timesteps=num_timesteps,
            init_theta_tilde=init_params.get('theta_tilde', 0.0),
            init_gamma1_tilde=init_params.get('gamma1_tilde', 0.0)
        )

        self.ppr_branch = PPRFilter(
            num_nodes=num_nodes,
            num_timesteps=num_timesteps,
            init_alpha_tilde=init_params.get('alpha_tilde', 0.0),
            init_gamma2_tilde=init_params.get('gamma2_tilde', 0.0)
        )

        # Fusion module
        self.fusion = ThreeBranchFusion(
            num_nodes=num_nodes,
            num_timesteps=num_timesteps,
            init_logits=init_params.get('fusion_logits', [0.0, 0.0, 0.0])
        )

    def call(self, inputs, training=None):
        """
        Forward pass through all 3 branches + fusion.

        inputs: tuple (X, adj_matrix) or just X if adj_matrix is preset
            X: (batch, N, T)
            adj_matrix: (N, N) — required for heat and ppr branches

        Output: (batch, N, T)
        """
        if isinstance(inputs, tuple):
            X, adj = inputs
        else:
            X = inputs
            adj = self.adj_matrix

            if adj is None:
                raise ValueError("adj_matrix must be provided either in inputs or at initialization")

        # Run all three branches in parallel
        X_wavelet = self.wavelet_branch(X, training=training)
        X_heat = self.heat_branch((X, adj), training=training)
        X_ppr = self.ppr_branch((X, adj), training=training)

        # Fuse outputs
        X_fused = self.fusion([X_wavelet, X_heat, X_ppr], training=training)

        return X_fused

    def get_branch_outputs(self, inputs, training=None):
        """
        Get individual branch outputs (for analysis/ablation).

        Returns: dict with keys 'wavelet', 'heat', 'ppr', 'fused'
        """
        if isinstance(inputs, tuple):
            X, adj = inputs
        else:
            X = inputs
            adj = self.adj_matrix

        X_wavelet = self.wavelet_branch(X, training=training)
        X_heat = self.heat_branch((X, adj), training=training)
        X_ppr = self.ppr_branch((X, adj), training=training)
        X_fused = self.fusion([X_wavelet, X_heat, X_ppr], training=training)

        return {
            'wavelet': X_wavelet,
            'heat': X_heat,
            'ppr': X_ppr,
            'fused': X_fused
        }

    def get_fusion_weights(self):
        """Get current fusion weights."""
        return self.fusion.get_fusion_weights()


# =============================================================================
# IMPORTS FOR THE COMPLETE FRAMEWORK
# =============================================================================
# These imports allow the framework to use the branch classes
# In practice, you would import from the separate files:
#   from branch1_wavelet import WaveletFilter
#   from branch2_heat import HeatKernelFilter
#   from branch3_ppr import PPRFilter

# For standalone use, we include minimal stub definitions here:
# (In actual usage, import from the respective files)

# Stub imports (comment out if using actual imports)
# from branch1_wavelet import WaveletFilter
# from branch2_heat import HeatKernelFilter
# from branch3_ppr import PPRFilter


# =============================================================================
# USAGE EXAMPLE
# =============================================================================
if __name__ == "__main__":
    # Test parameters
    batch_size = 4
    N = 5       # 5 nodes (adjustable)
    T = 12      # 12 timesteps (configurable)

    # Random input
    X_test = tf.random.normal([batch_size, N, T])

    # Random adjacency matrix
    adj_test = tf.constant([
        [1.0, 0.5, 0.3, 0.0, 0.0],
        [0.5, 1.0, 0.4, 0.0, 0.0],
        [0.3, 0.4, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0, 0.6],
        [0.0, 0.0, 0.0, 0.6, 1.0],
    ], dtype=tf.float32)

    print("=" * 70)
    print("COMPLETE MULTI-SCALE FILTERING FRAMEWORK")
    print("=" * 70)

    # --- Test individual fusion module ---
    print("
--- Testing Fusion Module ---")

    # Create dummy branch outputs
    X_w = tf.random.normal([batch_size, N, T])
    X_h = tf.random.normal([batch_size, N, T])
    X_p = tf.random.normal([batch_size, N, T])

    fusion = ThreeBranchFusion(num_nodes=N, num_timesteps=T)
    X_fused = fusion([X_w, X_h, X_p])

    print(f"Fusion input shapes:  wavelet={X_w.shape}, heat={X_h.shape}, ppr={X_p.shape}")
    print(f"Fusion output shape:  {X_fused.shape}")
    print(f"Fusion parameters:    {fusion.count_params()}")

    weights = fusion.get_fusion_weights()
    print(f"
Fusion weights (softmax of logits):")
    print(f"  w_heat    = {weights[0].numpy():.4f}")
    print(f"  w_ppr     = {weights[1].numpy():.4f}")
    print(f"  w_wavelet = {weights[2].numpy():.4f}")
    print(f"  Sum check = {tf.reduce_sum(weights).numpy():.4f} (should be 1.0)")

    # --- Test complete framework ---
    print("
--- Testing Complete Framework ---")

    framework = MultiScaleFilterFramework(
        num_nodes=N,
        num_timesteps=T,
        adj_matrix=adj_test
    )

    X_out = framework(X_test)

    print(f"Framework input shape:  {X_test.shape}")
    print(f"Framework output shape: {X_out.shape}")
    print(f"Total parameters:       {framework.count_params()}")

    # Get branch outputs for inspection
    branch_outputs = framework.get_branch_outputs(X_test)
    print(f"
Branch output shapes:")
    for name, tensor in branch_outputs.items():
        print(f"  {name:8s}: {tensor.shape}")

    # Show fusion weights
    fw = framework.get_fusion_weights()
    print(f"
Learned fusion weights:")
    print(f"  Heat:    {fw[0].numpy():.4f}")
    print(f"  PPR:     {fw[1].numpy():.4f}")
    print(f"  Wavelet: {fw[2].numpy():.4f}")

    print("
" + "=" * 70)
    print("Framework ready for integration with GNN backbones!")
    print("=" * 70)
