#!/usr/bin/env python3
"""
Convert EEG CSV data to FOOOF-compatible .npy format

This script converts raw EEG time series data to linear power spectral density
format suitable for FOOOF analysis. The output power spectra are in linear scale
(not logarithmic/dB), as required by the FOOOF algorithm.

Author: Assistant
Date: 2024
"""

import numpy as np
import pandas as pd
from scipy import signal
import matplotlib.pyplot as plt

def load_eeg_csv(csv_file, original_sampling_rate=1000, target_sampling_rate=120):
    """
    Load EEG data from CSV file and downsample to target sampling rate
    
    Parameters:
    -----------
    csv_file : str
        Path to CSV file containing EEG data
    original_sampling_rate : float
        Original sampling rate in Hz (default: 1000 Hz)
    target_sampling_rate : float
        Target sampling rate after downsampling (default: 120 Hz)
        
    Returns:
    --------
    data : numpy.ndarray
        Downsampled EEG data with shape (n_channels, n_timepoints)
    """
    print(f"Loading EEG data from: {csv_file}")
    data = pd.read_csv(csv_file, header=None).values
    print(f"Original data shape: {data.shape}")
    print(f"Original sampling rate: {original_sampling_rate} Hz")
    print(f"Original duration: {data.shape[1] / original_sampling_rate:.2f} seconds")
    
    # Calculate downsampling factor
    downsample_factor = int(original_sampling_rate / target_sampling_rate)
    print(f"Downsampling factor: {downsample_factor}")
    
    # Downsample data by taking every nth sample
    downsampled_data = data[:, ::downsample_factor]
    
    print(f"Downsampled data shape: {downsampled_data.shape}")
    print(f"Target sampling rate: {target_sampling_rate} Hz")
    print(f"Final duration: {downsampled_data.shape[1] / target_sampling_rate:.2f} seconds")
    
    return downsampled_data

def compute_power_spectra(eeg_data, sampling_rate=120, freq_range=(0, 48), 
                         window_length_sec=2.0, overlap_ratio=0.5):
    """
    Compute power spectral density for multiple EEG channels
    
    Parameters:
    -----------
    eeg_data : numpy.ndarray
        EEG data with shape (n_channels, n_timepoints)
    sampling_rate : float
        Sampling rate in Hz (default: 120 Hz)
    freq_range : tuple
        Frequency range to keep (min_freq, max_freq) in Hz (default: 0-48 Hz)
    window_length_sec : float
        Window length in seconds (default: 2.0 seconds)
    overlap_ratio : float
        Overlap ratio between segments (default: 0.5 for 50% overlap)
        
    Returns:
    --------
    freqs : numpy.ndarray
        Frequency values
    powers : numpy.ndarray
        Linear power spectral density with shape (n_channels, n_freqs)
        Note: Values are in linear scale, not logarithmic (dB)
    """
    # Calculate nperseg and noverlap based on window length and overlap ratio
    nperseg = int(window_length_sec * sampling_rate)
    noverlap = int(nperseg * overlap_ratio)
    
    n_channels = eeg_data.shape[0]
    
    # Compute PSD for the first channel to get frequency array
    freqs, _ = signal.welch(eeg_data[0, :], fs=sampling_rate, 
                           nperseg=nperseg, noverlap=noverlap)
    
    # Filter frequencies to desired range
    freq_mask = (freqs >= freq_range[0]) & (freqs <= freq_range[1])
    freqs_filtered = freqs[freq_mask]
    n_freqs = len(freqs_filtered)
    
    # Initialize power array
    powers = np.zeros((n_channels, n_freqs))
    
    print(f"Computing power spectra for {n_channels} channels...")
    print(f"Frequency range: {freq_range[0]} - {freq_range[1]} Hz")
    print(f"Window length: {window_length_sec} seconds ({nperseg} samples)")
    print(f"Overlap: {overlap_ratio*100}% ({noverlap} samples)")
    print(f"Number of frequency points: {n_freqs}")
    print(f"Frequency resolution: {freqs_filtered[1] - freqs_filtered[0]:.3f} Hz")
    
    # Compute PSD for each channel
    for ch in range(n_channels):
        if ch % 20 == 0:
            print(f"Processing channel {ch+1}/{n_channels}")
            
        freqs_ch, psd_ch = signal.welch(eeg_data[ch, :], fs=sampling_rate,
                                       nperseg=nperseg, noverlap=noverlap)
        
        # Filter to desired frequency range
        psd_filtered = psd_ch[freq_mask]
        
        # Keep power in linear scale - FOOOF requires linear power spectra
        # FOOOF will handle the log transformation internally
        powers[ch, :] = psd_filtered
    
    print("Power spectra computation completed!")
    return freqs_filtered, powers

def save_fooof_data(freqs, powers, output_dir="./"):
    """
    Save frequency and power data in FOOOF-compatible format
    
    Parameters:
    -----------
    freqs : numpy.ndarray
        Frequency values
    powers : numpy.ndarray
        Power spectral density values
    output_dir : str
        Output directory path
    """
    import os
    
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Save files
    freqs_file = os.path.join(output_dir, "eeg_freqs.npy")
    powers_file = os.path.join(output_dir, "eeg_powers.npy")
    
    np.save(freqs_file, freqs)
    np.save(powers_file, powers)
    
    print(f"Saved frequency data to: {freqs_file}")
    print(f"Saved power data to: {powers_file}")
    print(f"Frequency array shape: {freqs.shape}")
    print(f"Power array shape: {powers.shape}")

def save_fooof_data_with_suffix(freqs, powers, output_dir="./", video_suffix=""):
    """
    Save frequency and power data in FOOOF-compatible format with video suffix
    
    Parameters:
    -----------
    freqs : numpy.ndarray
        Frequency values
    powers : numpy.ndarray
        Power spectral density values
    output_dir : str
        Output directory path
    video_suffix : str
        Video suffix (e.g., 'video1', 'video2', 'video3')
    """
    import os
    
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Save files with video suffix
    freqs_file = os.path.join(output_dir, f"eeg_freqs_{video_suffix}.npy")
    powers_file = os.path.join(output_dir, f"eeg_powers_{video_suffix}.npy")
    
    np.save(freqs_file, freqs)
    np.save(powers_file, powers)
    
    print(f"Saved frequency data to: {freqs_file}")
    print(f"Saved power data to: {powers_file}")
    print(f"Frequency array shape: {freqs.shape}")
    print(f"Power array shape: {powers.shape}")

def plot_sample_spectra(freqs, powers, n_samples=5, output_dir="./"):
    """
    Plot sample power spectra for visualization
    
    Parameters:
    -----------
    freqs : numpy.ndarray
        Frequency values
    powers : numpy.ndarray
        Power spectral density values
    n_samples : int
        Number of sample channels to plot
    output_dir : str
        Output directory for saving plots
    """
    import os
    
    plt.figure(figsize=(12, 8))
    
    # Select random channels to plot
    n_channels = powers.shape[0]
    sample_channels = np.random.choice(n_channels, min(n_samples, n_channels), 
                                     replace=False)
    
    for i, ch in enumerate(sample_channels):
        plt.subplot(2, 3, i+1)
        plt.plot(freqs, powers[ch, :])
        plt.xlabel('Frequency (Hz)')
        plt.ylabel('Power (Linear)')
        plt.title(f'Channel {ch+1}')
        plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plot_file = os.path.join(output_dir, "sample_power_spectra.png")
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    plt.show()
    print(f"Sample spectra plot saved to: {plot_file}")

def plot_sample_spectra_with_suffix(freqs, powers, n_samples=5, output_dir="./", video_suffix=""):
    """
    Plot sample power spectra for visualization with video suffix
    
    Parameters:
    -----------
    freqs : numpy.ndarray
        Frequency values
    powers : numpy.ndarray
        Power spectral density values
    n_samples : int
        Number of sample channels to plot
    output_dir : str
        Output directory for saving plots
    video_suffix : str
        Video suffix (e.g., 'video1', 'video2', 'video3')
    """
    import os
    
    plt.figure(figsize=(12, 8))
    
    # Select random channels to plot
    n_channels = powers.shape[0]
    sample_channels = np.random.choice(n_channels, min(n_samples, n_channels), 
                                     replace=False)
    
    for i, ch in enumerate(sample_channels):
        plt.subplot(2, 3, i+1)
        plt.plot(freqs, powers[ch, :])
        plt.xlabel('Frequency (Hz)')
        plt.ylabel('Power (Linear)')
        plt.title(f'{video_suffix.upper()} - Channel {ch+1}')
        plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plot_file = os.path.join(output_dir, f"sample_power_spectra_{video_suffix}.png")
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    plt.close()  # Close the figure to free memory
    print(f"Sample spectra plot saved to: {plot_file}")

def main():
    """
    Main function to convert EEG CSV to FOOOF format for multiple videos
    """
    import os
    
    # Configuration
    base_dir = "f:/eye_eeg"
    output_dir = "f:/eye_eeg/fooof"
    
    # Define the three video files to process
    video_files = [
        ("A00053375_Video1_EEG_AvgRef.csv", "video1"),
        ("A00053375_Video2_EEG_AvgRef.csv", "video2"), 
        ("A00053375_Video3_EEG_AvgRef.csv", "video3")
    ]
    
    original_sampling_rate = 500  # Hz - original sampling rate
    target_sampling_rate = 120     # Hz - target sampling rate after downsampling
    freq_range = (0, 48)          # Hz - frequency range for analysis (0-48 Hz)
    window_length_sec = 2.0       # seconds - window length
    overlap_ratio = 0.5           # 50% overlap
    
    print("=== EEG to FOOOF Conversion for Multiple Videos ===")
    print(f"Output directory: {output_dir}")
    print(f"Original sampling rate: {original_sampling_rate} Hz")
    print(f"Target sampling rate: {target_sampling_rate} Hz")
    print(f"Frequency range: {freq_range[0]}-{freq_range[1]} Hz")
    print(f"Window length: {window_length_sec} seconds")
    print(f"Overlap ratio: {overlap_ratio*100}%")
    print(f"Processing {len(video_files)} video files...")
    print()
    
    # Process each video file
    for csv_filename, video_suffix in video_files:
        csv_file = os.path.join(base_dir, csv_filename)
        
        print(f"\n=== Processing {video_suffix.upper()} ===")
        print(f"Input file: {csv_file}")
        
        # Check if file exists
        if not os.path.exists(csv_file):
            print(f"Warning: File not found - {csv_file}")
            continue
            
        # Step 1: Load and downsample EEG data
        eeg_data = load_eeg_csv(csv_file, original_sampling_rate, target_sampling_rate)
        
        # Step 2: Compute power spectra
        freqs, powers = compute_power_spectra(eeg_data, target_sampling_rate, 
                                            freq_range, window_length_sec, overlap_ratio)
        
        # Step 3: Save in FOOOF format with video suffix
        save_fooof_data_with_suffix(freqs, powers, output_dir, video_suffix)
        
        # Step 4: Plot sample spectra for this video
        plot_sample_spectra_with_suffix(freqs, powers, n_samples=6, 
                                      output_dir=output_dir, video_suffix=video_suffix)
        
        print(f"\n=== {video_suffix.upper()} Conversion Summary ===")
        print(f"Original EEG data: {eeg_data.shape[0]} channels × {eeg_data.shape[1]} timepoints")
        print(f"Converted to: {powers.shape[0]} spectra × {powers.shape[1]} frequency points")
        print(f"Frequency range: {freqs[0]:.2f} - {freqs[-1]:.2f} Hz")
        print(f"{video_suffix.upper()} ready for FOOOF analysis!")
    
    print(f"\n=== All Videos Processing Complete ===")
    print(f"All video files have been processed and saved to: {output_dir}")
    print("Files generated:")
    for _, video_suffix in video_files:
        print(f"  - eeg_freqs_{video_suffix}.npy")
        print(f"  - eeg_powers_{video_suffix}.npy")
        print(f"  - sample_power_spectra_{video_suffix}.png")

if __name__ == "__main__":
    main()