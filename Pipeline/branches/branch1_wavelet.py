"""
Branch 1: Wavelet-Based Multi-Scale Temporal Filter
====================================================
Data-invariant implementation using TensorFlow.
Operates on temporal dimension (T) per node independently.

Input:  X ∈ R^(N × T)  where N = num_nodes, T = num_timesteps
Output: X_tilde_wavelet ∈ R^(N × T)  (same dimensions, denoised)

Key features:
- Automatic dyadic padding (zero-pad to 2^J)
- Haar wavelet transform (matrix-based, differentiable)
- Learnable per-node, per-scale scaling factors
- Configurable T (default=12)
"""

import tensorflow as tf
import numpy as np


class WaveletFilter(tf.keras.layers.Layer):
    """
    Learnable wavelet-based temporal denoising filter.

    Parameters:
    -----------
    num_nodes : int
        Number of sensors/nodes (N). Auto-detected from input if None.
    num_timesteps : int
        Length of time window (T). Default=12.
    init_beta : float
        Initial value for trend preservation factor. Default=1.0.
    init_alpha : float
        Initial value for detail suppression factor. Default=1.0.
    """

    def __init__(self, num_nodes=None, num_timesteps=12, 
                 init_beta=1.0, init_alpha=1.0, **kwargs):
        super(WaveletFilter, self).__init__(**kwargs)

        self.num_nodes = num_nodes          # N (auto-detected if None)
        self.T = num_timesteps               # T (configurable, default=12)
        self.init_beta = init_beta
        self.init_alpha = init_alpha

        # Compute dyadic padding parameters
        self.J = int(np.ceil(np.log2(self.T)))   # J = ceil(log2(T))
        self.T_prime = 2 ** self.J                # T' = 2^J
        self.pad_len = self.T_prime - self.T      # padding length

        # Build Haar wavelet matrix W_{T'} (constant, non-trainable)
        self.W = self._build_haar_matrix(self.T_prime)

    def _build_haar_matrix(self, n):
        """Build normalized Haar wavelet matrix of size n×n."""
        if n == 1:
            return tf.constant([[1.0]], dtype=tf.float32)

        # Recursive construction using numpy, then convert to tf.constant
        def build_haar_np(size):
            if size == 1:
                return np.array([[1.0]])
            H_half = build_haar_np(size // 2)
            scaling = np.kron(H_half, np.array([1, 1]) / np.sqrt(2))
            wavelet = np.kron(np.eye(size // 2), np.array([1, -1]) / np.sqrt(2))
            return np.vstack([scaling, wavelet])

        W_np = build_haar_np(n)
        return tf.constant(W_np, dtype=tf.float32)

    def build(self, input_shape):
        """Create learnable parameters based on input shape."""
        # Auto-detect num_nodes if not provided
        if self.num_nodes is None:
            self.num_nodes = int(input_shape[1])  # X shape: (batch, N, T)

        N = self.num_nodes
        J = self.J
        T_prime = self.T_prime

        # β: diagonal matrix for coarse approximation (N × N)
        # One scalar per node
        self.beta = self.add_weight(
            name='beta',
            shape=(N,),
            initializer=tf.keras.initializers.Constant(self.init_beta),
            trainable=True
        )

        # α_k: one diagonal matrix per scale k=1..J
        # Each has N scalars (one per node, per scale)
        self.alphas = []
        for k in range(1, J + 1):
            alpha_k = self.add_weight(
                name=f'alpha_{k}',
                shape=(N,),
                initializer=tf.keras.initializers.Constant(self.init_alpha),
                trainable=True
            )
            self.alphas.append(alpha_k)

        super(WaveletFilter, self).build(input_shape)

    def call(self, X, training=None):
        """
        Forward pass: apply wavelet-based filtering.

        Input X shape: (batch_size, N, T)
        Output shape: (batch_size, N, T)
        """
        batch_size = tf.shape(X)[0]
        N = self.num_nodes
        T = self.T
        T_prime = self.T_prime
        J = self.J

        # ============================================
        # Step 1: Pad to dyadic length T'
        # ============================================
        # Zero-pad at the tail: X_padded = [X | 0_{N×pad_len}]
        if self.pad_len > 0:
            paddings = [[0, 0], [0, 0], [0, self.pad_len]]  # (batch, N, T+pad)
            X_padded = tf.pad(X, paddings, mode='CONSTANT', constant_values=0.0)
        else:
            X_padded = X

        # ============================================
        # Step 2: DWT per node (batch-wise)
        # ============================================
        # Y = X_padded @ W^T  → shape: (batch, N, T')
        # For each node i: W_{T'} @ X_padded[i,:]^T (but we do matrix mult)
        Y = tf.matmul(X_padded, self.W, transpose_b=True)

        # ============================================
        # Step 3: Group by scale and apply learnable filters
        # ============================================
        # Y = [C_J | D_J | D_{J-1} | ... | D_1]
        # 
        # Scale sizes:
        #   C_J: 1 coefficient
        #   D_J: 1 coefficient  
        #   D_{J-1}: 2 coefficients
        #   ...
        #   D_1: T'/2 coefficients

        # Build scale index mapping
        scale_sizes = [1]  # C_J
        for k in range(J, 0, -1):
            scale_sizes.append(2 ** (k - 1))  # D_k has 2^{k-1} coeffs

        # Cumulative indices for slicing
        cumsum = tf.cumsum([0] + scale_sizes)

        # Extract and filter each scale
        filtered_scales = []

        # --- C_J (coarse approximation): scale index 0 ---
        c_start = cumsum[0]
        c_end = cumsum[1]
        C_J = Y[:, :, c_start:c_end]  # (batch, N, 1)

        # Apply β: β is shape (N,), expand to (1, N, 1) for broadcasting
        beta_expanded = tf.reshape(self.beta, [1, N, 1])
        C_J_filtered = C_J * beta_expanded  # element-wise per node
        filtered_scales.append(C_J_filtered)

        # --- D_k for k=J, J-1, ..., 1 ---
        # scale_sizes[1] = D_J, scale_sizes[2] = D_{J-1}, etc.
        for idx, k in enumerate(range(J, 0, -1)):
            scale_idx = idx + 1  # skip C_J at index 0
            d_start = cumsum[scale_idx]
            d_end = cumsum[scale_idx + 1]
            D_k = Y[:, :, d_start:d_end]  # (batch, N, 2^{k-1})

            # Apply α_k: shape (N,), expand to (1, N, 1)
            alpha_k_expanded = tf.reshape(self.alphas[idx], [1, N, 1])
            D_k_filtered = D_k * alpha_k_expanded
            filtered_scales.append(D_k_filtered)

        # ============================================
        # Step 4: Reassemble filtered coefficients
        # ============================================
        Y_tilde = tf.concat(filtered_scales, axis=2)  # (batch, N, T')

        # ============================================
        # Step 5: Inverse DWT
        # ============================================
        # X_tilde_padded = Y_tilde @ W  → shape: (batch, N, T')
        X_tilde_padded = tf.matmul(Y_tilde, self.W)

        # ============================================
        # Step 6: Crop to original length T
        # ============================================
        # Keep only first T columns
        X_tilde = X_tilde_padded[:, :, :T]

        return X_tilde

    def get_config(self):
        config = super(WaveletFilter, self).get_config()
        config.update({
            'num_nodes': self.num_nodes,
            'num_timesteps': self.T,
            'init_beta': self.init_beta,
            'init_alpha': self.init_alpha,
        })
        return config


# =============================================================================
# USAGE EXAMPLE (standalone test)
# =============================================================================
if __name__ == "__main__":
    # Test with random data
    batch_size = 4
    N = 5   # 5 nodes (adjustable)
    T = 12  # 12 timesteps (configurable)

    # Random input: (batch, N, T)
    X_test = tf.random.normal([batch_size, N, T])

    # Create filter layer
    wavelet_filter = WaveletFilter(num_nodes=N, num_timesteps=T)

    # Forward pass
    X_filtered = wavelet_filter(X_test)

    print("=" * 60)
    print("Branch 1: Wavelet-Based Temporal Filter")
    print("=" * 60)
    print(f"Input shape:  {X_test.shape}")
    print(f"Output shape: {X_filtered.shape}")
    print(f"Parameters:   {wavelet_filter.count_params()}")
    print(f"
Learnable parameters:")
    print(f"  β (trend scaling):      shape {wavelet_filter.beta.shape}")
    for i, alpha in enumerate(wavelet_filter.alphas):
        print(f"  α_{i+1} (detail scale {i+1}): shape {alpha.shape}")
    print(f"
Dyadic padding: T={T} → T'={wavelet_filter.T_prime} (pad={wavelet_filter.pad_len})")
    print("=" * 60)
