import numpy as np
import torch
from sklearn.mixture import GaussianMixture
from hmmlearn import hmm
import matplotlib.pyplot as plt
from tqdm import tqdm
import os
from sklearn.preprocessing import StandardScaler

class MMReactionHMMClustering:
    """
    HMM-based clustering for Michaelis-Menten reaction data
    to identify different temporal phases (fast/slow)
    Uses conservation laws to reduce feature dimensionality
    """

    def __init__(self, n_components=2, random_state=42):
        """
        Initialize HMM clustering

        Parameters:
        ----------
        n_components : int
            Number of hidden states (e.g., 2 for fast/slow)
        """
        self.n_components = n_components
        self.random_state = random_state
        self.model = None
        self.phase_labels = None
        self.scaler = StandardScaler()
        self.teacher_X_scaler = None
        self.teacher_y_scaler = None

    def load_teacher_normalizers(self, teacher_model_path):
        """Load X_scaler and y_scaler from teacher model for consistency"""
        print(f"Loading teacher normalizers from: {teacher_model_path}")
        checkpoint = torch.load(teacher_model_path, map_location='cpu', weights_only=False)
        self.teacher_X_scaler = checkpoint.get('X_scaler', None)
        self.teacher_y_scaler = checkpoint.get('y_scaler', None)

        if self.teacher_y_scaler is None:
            print("⚠️  Warning: Teacher model has no y_scaler - data may be unnormalized")
            return False
        else:
            print(f"✓ Loaded teacher normalizers:")
            print(f"  y_scaler mean: {self.teacher_y_scaler.mean_}")
            print(f"  y_scaler std: {self.teacher_y_scaler.scale_}")
            return True

    def verify_data_consistency(self, kd_data):
        """Verify KD data is consistent with teacher normalization"""
        if self.teacher_y_scaler is None:
            return

        # Extract concentrations
        E, S, ES, P = kd_data[:, 5], kd_data[:, 6], kd_data[:, 7], kd_data[:, 8]
        concentrations = np.column_stack([E, S, ES, P])

        # Calculate statistics
        data_mean = np.mean(concentrations, axis=0)
        data_std = np.std(concentrations, axis=0)

        print(f"\nData consistency check:")
        print(f"  KD data - Mean: {data_mean}")
        print(f"  KD data - Std:  {data_std}")
        print(f"  Teacher - Mean: {self.teacher_y_scaler.mean_}")
        print(f"  Teacher - Std:  {self.teacher_y_scaler.scale_}")

        # Warn if scales are very different
        scale_ratio = np.abs(data_std / (self.teacher_y_scaler.scale_ + 1e-12))
        if np.any(scale_ratio > 10) or np.any(scale_ratio < 0.1):
            print(f"  ⚠️  Warning: Data scale significantly different from teacher training!")
            print(f"  Scale ratios: {scale_ratio}")
        else:
            print(f"  ✓ Data scale is consistent with teacher training")

    def compute_conservation_quantities(self, kd_data):
        """
        Compute conserved quantities from the reaction data

        Parameters:
        ----------
        kd_data : np.ndarray
            KD dataset with columns [time, E0, S0, ES0, P0, E, S, ES, P]

        Returns:
        -------
        tuple
            (E_total, S_total) - conserved quantities
        """
        E, S, ES, P = kd_data[:, 5], kd_data[:, 6], kd_data[:, 7], kd_data[:, 8]

        # Conservation laws
        E_total = E + ES  # Total enzyme
        S_total = S + ES + P  # Total substrate

        return E_total, S_total

    def prepare_features(self, kd_data):
        """
        Prepare dimensionless normalized features for HMM clustering
        Enhanced to better discriminate fast vs slow phases
        """
        # Extract time and concentrations
        time = kd_data[:, 0]
        E, S, ES, P = kd_data[:, 5], kd_data[:, 6], kd_data[:, 7], kd_data[:, 8]

        # Compute conserved quantities
        E_total = E + ES
        S_total = S + ES + P

        # Normalize concentrations to dimensionless ratios
        ES_ratio = ES / (E_total + 1e-12)
        P_ratio = P / (S_total + 1e-12)
        independent_vars = np.column_stack([ES_ratio, P_ratio])

        # Compute normalized rates of change
        dt = np.diff(time)
        dt = np.where(dt == 0, 1e-12, dt)

        dES_ratio_dt = np.diff(ES_ratio) / dt
        dP_ratio_dt = np.diff(P_ratio) / dt

        # Normalize rates by characteristic time scale
        initial_rate_scale = max(
            np.abs(dES_ratio_dt[:100]).mean() if len(dES_ratio_dt) > 100 else np.abs(dES_ratio_dt).mean(),
            1e-12
        )

        dES_ratio_dt_norm = dES_ratio_dt / initial_rate_scale
        dP_ratio_dt_norm = dP_ratio_dt / initial_rate_scale
        independent_rates = np.column_stack([dES_ratio_dt_norm, dP_ratio_dt_norm])

        # Enhanced time features - MORE WEIGHT ON TIME
        log_time = np.log10(time[1:] + 1e-12)
        log_time_norm = (log_time - np.min(log_time)) / (np.max(log_time) - np.min(log_time) + 1e-12)

        # Add absolute time feature (helps separate early vs late)
        time_absolute_norm = (time[1:] - np.min(time[1:])) / (np.max(time[1:]) - np.min(time[1:]) + 1e-12)

        # Reaction progress and rate magnitude
        reaction_progress = P_ratio[1:]
        rate_magnitude = np.sqrt(dES_ratio_dt_norm**2 + dP_ratio_dt_norm**2)

        # Add acceleration (second derivative) - high in fast phase, low in slow
        d_rate_magnitude = np.diff(rate_magnitude, prepend=rate_magnitude[0])
        acceleration_norm = d_rate_magnitude / (np.std(d_rate_magnitude) + 1e-12)

        # Combine features with MORE emphasis on time-based features
        features = np.column_stack([
            log_time_norm,           # Normalized log time [0,1]
            time_absolute_norm,      # Normalized absolute time [0,1] - NEW
            independent_vars[1:],    # ES/E_total and P/S_total ratios
            independent_rates,       # Normalized rate changes
            reaction_progress,       # Overall reaction progress
            rate_magnitude,          # Speed of dynamics
            acceleration_norm        # Rate of change of speed - NEW
        ])

        # Store conservation data for reconstruction
        conservation_data = {
            'E_total': E_total[1:],
            'S_total': S_total[1:],
            'time': time[1:],
            'original_indices': np.arange(1, len(kd_data)),
            'normalization_factors': {
                'initial_rate_scale': initial_rate_scale,
                'log_time_min': np.min(log_time),
                'log_time_range': np.max(log_time) - np.min(log_time)
            }
        }

        print(f"Features prepared (enhanced dimensionless form):")
        print(f"  Shape: {features.shape}")
        print(f"  ES ratio range: [{np.min(ES_ratio):.3f}, {np.max(ES_ratio):.3f}]")
        print(f"  P ratio range: [{np.min(P_ratio):.3f}, {np.max(P_ratio):.3f}]")

        return features, conservation_data

    def detect_sequence_boundaries(self, kd_data):
        """Detect boundaries between different initial conditions"""
        time = kd_data[:, 0]
        initial_conditions = kd_data[:, 1:5]

        sequence_lengths = []
        current_length = 1

        for i in range(1, len(kd_data)):
            time_rollback = time[i] < time[i-1]
            ic_change = np.any(np.abs(initial_conditions[i] - initial_conditions[i-1]) > 1e-10)

            if time_rollback or ic_change:
                sequence_lengths.append(current_length)
                current_length = 1
            else:
                current_length += 1

        sequence_lengths.append(current_length)

        print(f"Detected {len(sequence_lengths)} sequences (total: {sum(sequence_lengths)} points)")

        if sum(sequence_lengths) != len(kd_data):
            raise ValueError(f"Sequence length mismatch: {sum(sequence_lengths)} != {len(kd_data)}")

        return sequence_lengths

    def set_sticky_transitions(self, self_loop_prob=0.99):
        """Set sticky transition matrix to encourage longer dwell times"""
        transition_matrix = np.full((self.n_components, self.n_components),
                                   (1 - self_loop_prob) / (self.n_components - 1))
        np.fill_diagonal(transition_matrix, self_loop_prob)
        self.model.transmat_ = transition_matrix

        print(f"Set sticky transitions (self-loop prob = {self_loop_prob})")

    def calculate_dwell_times(self, phase_labels, phase_id):
        """Calculate dwell times for a specific phase"""
        dwell_times = []
        current_dwell = 0

        for label in phase_labels:
            if label == phase_id:
                current_dwell += 1
            else:
                if current_dwell > 0:
                    dwell_times.append(current_dwell)
                    current_dwell = 0

        if current_dwell > 0:
            dwell_times.append(current_dwell)

        return dwell_times

    def calculate_phase_characteristics(self, features_scaled, phase_labels_clean,
                                       conservation_data, final_sequence_lengths):
        """Calculate comprehensive characteristics for robust phase labeling"""
        print("Calculating phase characteristics...")

        phase_characteristics = {}

        for phase in range(self.n_components):
            mask = phase_labels_clean == phase
            if not np.any(mask):
                phase_characteristics[phase] = {
                    'avg_time': np.inf,
                    'avg_velocity_norm': 0.0,
                    'avg_dwell_time': 0.0,
                    'phase_fraction': 0.0,
                    'count': 0
                }
                continue

            phase_data = features_scaled[mask]
            phase_times = conservation_data['time'][mask]

            # Average time
            avg_time = np.mean(phase_times)

            # Average velocity norm (rate magnitude is last feature)
            avg_velocity_norm = np.mean(phase_data[:, -1])

            # Average dwell time
            dwell_times = self.calculate_dwell_times_with_sequences(
                phase_labels_clean, phase, final_sequence_lengths
            )
            avg_dwell_time = np.mean(dwell_times) if len(dwell_times) > 0 else 0.0

            # Phase fraction
            phase_fraction = np.sum(mask) / len(phase_labels_clean)

            phase_characteristics[phase] = {
                'avg_time': avg_time,
                'avg_velocity_norm': avg_velocity_norm,
                'avg_dwell_time': avg_dwell_time,
                'phase_fraction': phase_fraction,
                'count': np.sum(mask)
            }

            print(f"  Phase {phase}: time={avg_time:.3e}, velocity={avg_velocity_norm:.3f}, "
                  f"dwell={avg_dwell_time:.1f}, fraction={phase_fraction:.3f}")

        return phase_characteristics

    def calculate_dwell_times_with_sequences(self, phase_labels, phase_id, sequence_lengths):
        """Calculate dwell times respecting sequence boundaries"""
        all_dwell_times = []
        start_idx = 0

        for seq_len in sequence_lengths:
            end_idx = start_idx + seq_len
            if end_idx <= len(phase_labels):
                seq_labels = phase_labels[start_idx:end_idx]
                seq_dwell_times = self.calculate_dwell_times(seq_labels, phase_id)
                all_dwell_times.extend(seq_dwell_times)
            start_idx = end_idx

        return all_dwell_times

    def robust_phase_labeling(self, phase_characteristics):
        """Robust phase labeling using multiple criteria (velocity, dwell time, time)"""
        print("Performing robust phase labeling...")

        if len(phase_characteristics) != 2:
            sorted_phases = sorted(phase_characteristics.keys(),
                                 key=lambda p: phase_characteristics[p]['avg_time'])
            return {old: new for new, old in enumerate(sorted_phases)}

        p0, p1 = list(phase_characteristics.keys())
        char0, char1 = phase_characteristics[p0], phase_characteristics[p1]

        # Three criteria
        velocity_criterion = char0['avg_velocity_norm'] < char1['avg_velocity_norm']
        dwell_criterion = char0['avg_dwell_time'] > char1['avg_dwell_time']
        time_criterion = char0['avg_time'] > char1['avg_time']

        print(f"  Phase {p0} vs {p1}:")
        print(f"    Velocity: {char0['avg_velocity_norm']:.3f} vs {char1['avg_velocity_norm']:.3f} → {p0} slower: {velocity_criterion}")
        print(f"    Dwell: {char0['avg_dwell_time']:.1f} vs {char1['avg_dwell_time']:.1f} → {p0} slower: {dwell_criterion}")
        print(f"    Time: {char0['avg_time']:.3e} vs {char1['avg_time']:.3e} → {p0} slower: {time_criterion}")

        # Majority vote
        votes_p0_slow = sum([velocity_criterion, dwell_criterion, time_criterion])

        if votes_p0_slow >= 2:
            phase_mapping = {p0: 1, p1: 0}  # p0 is slow
            print(f"  Decision: Phase {p0} → SLOW (1), Phase {p1} → FAST (0)")
        else:
            phase_mapping = {p1: 1, p0: 0}  # p1 is slow
            print(f"  Decision: Phase {p1} → SLOW (1), Phase {p0} → FAST (0)")

        return phase_mapping

    def fit_hmm(self, kd_data, use_gmm_init=True):
        """Fit HMM model with robust phase identification and time-based corrections"""
        print("Fitting HMM for phase identification...")

        # Detect sequence boundaries
        original_sequence_lengths = self.detect_sequence_boundaries(kd_data)

        # Prepare features
        features, conservation_data = self.prepare_features(kd_data)

        # Remove NaN/inf values
        valid_mask = np.all(np.isfinite(features), axis=1)
        features_clean = features[valid_mask]

        print(f"Using {len(features_clean)} valid points out of {len(features)}")

        # Adjust sequence lengths
        adjusted_lengths = [max(1, l - 1) for l in original_sequence_lengths]
        final_sequence_lengths = []
        start_idx = 0

        for adj_length in adjusted_lengths:
            end_idx = start_idx + adj_length
            if end_idx <= len(valid_mask):
                valid_count = np.sum(valid_mask[start_idx:end_idx])
                if valid_count > 0:
                    final_sequence_lengths.append(valid_count)
            start_idx = end_idx

        if sum(final_sequence_lengths) != len(features_clean):
            print(f"Warning: Length mismatch, using single sequence")
            final_sequence_lengths = [len(features_clean)]

        # Standardize features
        features_scaled = self.scaler.fit_transform(features_clean)

        try:
            # Initialize model
            if use_gmm_init:
                print("Initializing with GMM...")
                gmm = GaussianMixture(n_components=self.n_components,
                                     random_state=self.random_state,
                                     covariance_type='full')
                gmm.fit(features_scaled)

                self.model = hmm.GaussianHMM(n_components=self.n_components,
                                            covariance_type="diag",
                                            random_state=self.random_state,
                                            n_iter=100, tol=1e-4)

                self.model.means_ = gmm.means_
                self.model.covars_ = np.array([np.diag(cov) for cov in gmm.covariances_])
            else:
                self.model = hmm.GaussianHMM(n_components=self.n_components,
                                            covariance_type="spherical",
                                            random_state=self.random_state,
                                            n_iter=100)

            # Set sticky transitions
            self.set_sticky_transitions()

            # Fit model
            print("Fitting HMM with sequence boundaries...")
            self.model.fit(features_scaled, lengths=final_sequence_lengths)

            # Predict phases
            phase_labels_clean = self.model.predict(features_scaled, lengths=final_sequence_lengths)

            # Calculate phase characteristics
            phase_characteristics = self.calculate_phase_characteristics(
                features_scaled, phase_labels_clean, conservation_data, final_sequence_lengths
            )

            # Robust phase labeling
            phase_mapping = self.robust_phase_labeling(phase_characteristics)

            # Apply initial phase mapping
            phase_labels_mapped = np.array([phase_mapping[p] for p in phase_labels_clean])

            # ============ STORE ORIGINAL LABELS FOR GAMMA CORRECTION ============
            phase_labels_original = phase_labels_mapped.copy()
            # ====================================================================

            # ============ POST-PROCESS TO CORRECT EARLY-TIME MISLABELING ============
            print("\nApplying time-based corrections to phase labels...")
            phase_labels_corrected = self.correct_early_time_mislabeling(
                phase_labels_mapped, conservation_data, final_sequence_lengths
            )

            # Print correction statistics
            n_corrected = np.sum(phase_labels_original != phase_labels_corrected)
            print(f"  Corrected {n_corrected} mislabeled points ({100*n_corrected/len(phase_labels_mapped):.2f}%)")
            # =========================================================================

            # Map back to full array
            full_phase_labels = np.full(len(features), -1)
            full_phase_labels[valid_mask] = phase_labels_corrected

            self.phase_labels = full_phase_labels

            # Print statistics
            for label in [0, 1]:
                mask = self.phase_labels == label
                if np.any(mask):
                    count = np.sum(mask)
                    phase_name = "FAST" if label == 0 else "SLOW"
                    print(f"  {phase_name} phase: {count} points ({100*count/len(self.phase_labels):.1f}%)")

            # Reconstruct full data
            full_reconstructed = self.reconstruct_full_data(kd_data, self.phase_labels, conservation_data)

            # ============ STORE LABELS FOR GAMMA CORRECTION ============
            # Store original and corrected labels as instance variables for later use
            self.phase_labels_original = phase_labels_original
            self.phase_labels_corrected = phase_labels_corrected
            # ===========================================================

            return self.phase_labels, full_reconstructed

        except Exception as e:
            print(f"HMM fitting failed: {str(e)}")
            print("Using fallback time-based clustering...")

            median_time = np.median(conservation_data['time'])
            self.phase_labels = np.where(conservation_data['time'] <= median_time, 0, 1)

            # For fallback, original = corrected
            self.phase_labels_original = self.phase_labels.copy()
            self.phase_labels_corrected = self.phase_labels.copy()

            full_reconstructed = self.reconstruct_full_data(kd_data, self.phase_labels, conservation_data)
            return self.phase_labels, full_reconstructed

    def correct_early_time_mislabeling(self, phase_labels, conservation_data, sequence_lengths):
        """
        Correct mislabeling of early-time points as slow phase

        Strategy:
        1. Identify transition time from fast to slow for each sequence
        2. Force all points before first sustained slow phase to be fast
        3. Use rate magnitude and time thresholds
        """
        times = conservation_data['time']
        corrected_labels = phase_labels.copy()

        # Calculate transition time threshold for each sequence
        start_idx = 0
        for seq_idx, seq_len in enumerate(sequence_lengths):
            end_idx = start_idx + seq_len

            seq_labels = phase_labels[start_idx:end_idx]
            seq_times = times[start_idx:end_idx]

            if len(seq_labels) == 0:
                start_idx = end_idx
                continue

            # Find first sustained slow phase (at least 5 consecutive slow points)
            min_slow_duration = 5
            first_slow_idx = None

            consecutive_slow = 0
            for i, label in enumerate(seq_labels):
                if label == 1:  # Slow phase
                    consecutive_slow += 1
                    if consecutive_slow >= min_slow_duration:
                        first_slow_idx = i - min_slow_duration + 1
                        break
                else:
                    consecutive_slow = 0

            if first_slow_idx is not None:
                # Identify transition time
                transition_time = seq_times[first_slow_idx]

                # Find early-time threshold (use 10% of transition time)
                early_time_threshold = transition_time * 0.1

                # Correct any slow labels before early_time_threshold
                for i in range(seq_len):
                    if seq_times[i] < early_time_threshold and seq_labels[i] == 1:
                        corrected_labels[start_idx + i] = 0  # Force to fast

                # Also enforce monotonicity: no slow->fast->slow transitions before transition
                for i in range(first_slow_idx):
                    if seq_labels[i] == 1:  # Isolated slow in early fast phase
                        corrected_labels[start_idx + i] = 0
            else:
                # No sustained slow phase found - check if entire sequence is mislabeled as slow
                if np.mean(seq_labels == 1) > 0.9:  # >90% labeled as slow
                    # Use time threshold: first 10% of time should be fast
                    time_threshold = np.percentile(seq_times, 10)
                    for i in range(seq_len):
                        if seq_times[i] < time_threshold:
                            corrected_labels[start_idx + i] = 0

            start_idx = end_idx

        return corrected_labels

    def adjust_gammas_from_corrected_labels(self, posteriors, phase_labels_original, phase_labels_corrected):
        """
        Adjust posterior probabilities based on corrected phase labels

        Strategy: For corrected points, set strong confidence (95/5) in corrected phase
        This ensures PAKD uses correct phase weights for early-time points
        """
        adjusted_posteriors = posteriors.copy()

        corrections_mask = (phase_labels_original != phase_labels_corrected)
        n_corrected = np.sum(corrections_mask)

        if n_corrected > 0:
            print(f"    Adjusting gammas for {n_corrected} corrected points...")

            # For corrected points, set strong probability for corrected phase
            for i in np.where(corrections_mask)[0]:
                corrected_phase = phase_labels_corrected[i]
                # Strong confidence: 99% for corrected phase, 1% for other
                adjusted_posteriors[i, :] = 0.01
                adjusted_posteriors[i, corrected_phase] = 0.99

            # Show impact of correction
            corrected_to_fast = corrections_mask & (phase_labels_corrected == 0)
            corrected_to_slow = corrections_mask & (phase_labels_corrected == 1)

            if np.any(corrected_to_fast):
                print(f"      Corrected to FAST: {np.sum(corrected_to_fast)} points")
                print(f"        Before: gamma[slow] = {posteriors[corrected_to_fast, 1].mean():.3f}")
                print(f"        After:  gamma[slow] = {adjusted_posteriors[corrected_to_fast, 1].mean():.3f}")

            if np.any(corrected_to_slow):
                print(f"      Corrected to SLOW: {np.sum(corrected_to_slow)} points")
                print(f"        Before: gamma[slow] = {posteriors[corrected_to_slow, 1].mean():.3f}")
                print(f"        After:  gamma[slow] = {adjusted_posteriors[corrected_to_slow, 1].mean():.3f}")

        return adjusted_posteriors

    def reconstruct_full_data(self, kd_data, phase_labels, conservation_data):
        """Reconstruct full data with phase labels"""
        original_indices = conservation_data['original_indices']
        subset_data = kd_data[original_indices]
        full_reconstructed = np.column_stack([subset_data, phase_labels])

        # Verify conservation laws
        E, S, ES, P = subset_data[:, 5], subset_data[:, 6], subset_data[:, 7], subset_data[:, 8]
        E_conservation_error = np.max(np.abs((E + ES) - conservation_data['E_total']))
        S_conservation_error = np.max(np.abs((S + ES + P) - conservation_data['S_total']))

        print(f"Conservation errors: E={E_conservation_error:.2e}, S={S_conservation_error:.2e}")

        return full_reconstructed

    def extract_slow_phase(self, full_reconstructed_data):
        """Extract slow-phase data (phase ID = 1)"""
        slow_mask = full_reconstructed_data[:, -1] == 1
        slow_data = full_reconstructed_data[slow_mask, :-1]

        print(f"\nSlow phase extraction:")
        print(f"  Original: {len(full_reconstructed_data)} points")
        print(f"  Slow phase: {len(slow_data)} points")
        print(f"  Reduction: {len(full_reconstructed_data) / len(slow_data):.2f}x")

        return slow_data

    def save_data_with_gammas(self, full_reconstructed_data, features_scaled,
                              final_sequence_lengths, save_path):
        """
        Save data with CORRECTED posterior probabilities (gammas) for PAKD

        This method now adjusts gammas based on corrected phase labels to ensure
        PAKD gets correct soft weights for early-time points
        """
        print("\nComputing posterior probabilities for PAKD...")

        # Compute posteriors using forward-backward algorithm
        posteriors_list = []
        start_idx = 0

        for seq_len in final_sequence_lengths:
            end_idx = start_idx + seq_len
            seq_features = features_scaled[start_idx:end_idx]
            _, posteriors = self.model.score_samples(seq_features, lengths=[seq_len])
            posteriors_list.append(posteriors)
            start_idx = end_idx

        all_posteriors = np.vstack(posteriors_list)

        print(f"  Original posteriors shape: {all_posteriors.shape}")
        print(f"  Original row sums: min={all_posteriors.sum(axis=1).min():.6f}, max={all_posteriors.sum(axis=1).max():.6f}")

        # ============ ADJUST GAMMAS BASED ON CORRECTED LABELS ============
        print("\n  Adjusting gammas based on corrected phase labels...")

        # Check if we have stored correction info
        if hasattr(self, 'phase_labels_original') and hasattr(self, 'phase_labels_corrected'):
            adjusted_posteriors = self.adjust_gammas_from_corrected_labels(
                all_posteriors,
                self.phase_labels_original,
                self.phase_labels_corrected
            )

            print(f"  ✓ Gammas adjusted to reflect corrected phase labels")
        else:
            adjusted_posteriors = all_posteriors
            print(f"  ⚠️  No correction info available, using original posteriors")
        # ==================================================================

        print(f"  Final row sums: min={adjusted_posteriors.sum(axis=1).min():.6f}, max={adjusted_posteriors.sum(axis=1).max():.6f}")

        # Combine with data
        data_no_labels = full_reconstructed_data[:, :-1]
        data_with_gammas = np.column_stack([data_no_labels, adjusted_posteriors])

        # Save
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        np.save(save_path, data_with_gammas)

        # Save transition matrix
        trans_path = save_path.replace('.npy', '_transition_matrix.npy')
        np.save(trans_path, self.model.transmat_)

        print(f"\n✓ Saved: {save_path}")
        print(f"✓ Saved: {trans_path}")

        return data_with_gammas

    def visualize_clustering(self, full_reconstructed_data, save_path='plots/hmm'):
        """Create publication-quality visualization plots"""
        from matplotlib import rcParams

        # Publication style
        rcParams['font.family'] = 'sans-serif'
        rcParams['font.size'] = 11
        rcParams['axes.linewidth'] = 1.2

        os.makedirs(save_path, exist_ok=True)

        data_no_phases = full_reconstructed_data[:, :-1]
        phase_labels = full_reconstructed_data[:, -1].astype(int)

        time = data_no_phases[:, 0]
        concentrations = data_no_phases[:, 5:9]

        phase_colors = {0: '#E74C3C', 1: '#3498DB', -1: '#95A5A6'}
        phase_names = {0: 'Fast', 1: 'Slow', -1: 'Invalid'}

        # Figure 1: Concentration profiles by phase
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('Phase-Aware MM Reaction Dynamics', fontsize=16, fontweight='bold')

        species = ['E', 'S', 'ES', 'P']

        for i, (ax, sp) in enumerate(zip(axes.flat, species)):
            for phase in [0, 1]:
                mask = phase_labels == phase
                if np.any(mask):
                    # Subsample for plotting
                    if np.sum(mask) > 10000:
                        indices = np.where(mask)[0]
                        plot_idx = np.random.choice(indices, 10000, replace=False)
                        mask_plot = np.zeros_like(mask, dtype=bool)
                        mask_plot[plot_idx] = True
                    else:
                        mask_plot = mask

                    ax.scatter(time[mask_plot], concentrations[mask_plot, i],
                              c=phase_colors[phase], alpha=0.5, s=10,
                              label=f'{phase_names[phase]} (n={np.sum(mask):,})',
                              edgecolors='none', rasterized=True)

            ax.set_xlabel('Time (s)', fontweight='bold')
            ax.set_ylabel('Concentration (M)', fontweight='bold')
            ax.set_title(f'[{sp}]', fontweight='bold')
            ax.set_xscale('log')
            ax.grid(True, alpha=0.3)
            if i == 0:
                ax.legend()

        plt.tight_layout()
        plt.savefig(f'{save_path}/hmm_phases.pdf', dpi=300, bbox_inches='tight')
        plt.close()

        print(f"\n✓ Plots saved to: {save_path}/")

def main():
    """Main function with teacher consistency and gamma correction"""
    import argparse

    parser = argparse.ArgumentParser(description='HMM clustering for KD dataset with gamma correction')
    parser.add_argument('--kd_file', type=str, required=True, help='KD dataset path')
    parser.add_argument('--teacher_model', type=str, required=True, help='Teacher model path')
    parser.add_argument('--output', type=str, default='data/kd', help='Output directory')
    args = parser.parse_args()

    # Load data
    kd_data = np.load(args.kd_file)
    print(f"Loaded KD dataset: {kd_data.shape}")

    # Initialize HMM
    hmm_clusterer = MMReactionHMMClustering(n_components=2)

    # Load teacher normalizers for consistency check
    has_norm = hmm_clusterer.load_teacher_normalizers(args.teacher_model)

    if has_norm:
        hmm_clusterer.verify_data_consistency(kd_data)

    # Fit HMM (stores original and corrected labels internally)
    phase_labels, full_reconstructed = hmm_clusterer.fit_hmm(kd_data, use_gmm_init=True)

    # Get features for gamma computation
    features, conservation_data = hmm_clusterer.prepare_features(kd_data)
    valid_mask = np.all(np.isfinite(features), axis=1)
    features_clean = features[valid_mask]
    features_scaled = hmm_clusterer.scaler.transform(features_clean)

    # Get sequence lengths
    original_lengths = hmm_clusterer.detect_sequence_boundaries(kd_data)
    adjusted_lengths = [max(1, l - 1) for l in original_lengths]

    final_lengths = []
    start_idx = 0
    for adj_len in adjusted_lengths:
        end_idx = start_idx + adj_len
        if end_idx <= len(valid_mask):
            valid_count = np.sum(valid_mask[start_idx:end_idx])
            if valid_count > 0:
                final_lengths.append(valid_count)
        start_idx = end_idx

    if sum(final_lengths) != len(features_clean):
        final_lengths = [len(features_clean)]

    # Save data with CORRECTED gammas (now includes gamma adjustment)
    os.makedirs(args.output, exist_ok=True)
    base_name = os.path.splitext(os.path.basename(args.kd_file))[0]
    output_path = os.path.join(args.output, f'{base_name}_with_gammas.npy')

    hmm_clusterer.save_data_with_gammas(
        full_reconstructed, features_scaled, final_lengths, output_path
    )

    # Visualize
    hmm_clusterer.visualize_clustering(full_reconstructed)

    # Extract slow phase
    slow_data = hmm_clusterer.extract_slow_phase(full_reconstructed)
    slow_output_dir = args.output.replace('/kd', '/kd_slow')
    os.makedirs(slow_output_dir, exist_ok=True)
    np.save(os.path.join(slow_output_dir, f'{base_name}_slow.npy'), slow_data)

    print("\n" + "="*60)
    print("HMM clustering complete with gamma correction!")
    print(f"✓ Data with corrected gammas: {output_path}")
    print(f"✓ Slow phase data: {slow_output_dir}/{base_name}_slow.npy")
    print("="*60)

if __name__ == "__main__":
    main()
