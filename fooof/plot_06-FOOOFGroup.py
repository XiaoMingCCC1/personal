"""
Multi-Video EEG FOOOF Analysis and Excel Export
===============================================

Modified script to analyze EEG power spectra from three videos using FOOOFGroup
and export results to Excel format with channel-wise parameters.

Processing:
- Video1: A00053375_Video1_EEG_AvgRef.csv
- Video2: A00053375_Video2_EEG_AvgRef.csv  
- Video3: A00053375_Video3_EEG_AvgRef.csv

Output: Excel file with columns:
- Channel
- video1_offset, video1_exponent
- video2_offset, video2_exponent
- video3_offset, video3_exponent
"""

###################################################################################################

# Import required libraries
from fooof import FOOOFGroup
import numpy as np
import pandas as pd
import os
from datetime import datetime
import matplotlib.pyplot as plt

###################################################################################################

def load_video_data(data_dir, video_suffix):
    """
    Load EEG data for a specific video
    
    Parameters:
    -----------
    data_dir : str
        Directory containing the .npy files
    video_suffix : str
        Video suffix (e.g., 'video1', 'video2', 'video3')
        
    Returns:
    --------
    freqs : numpy.ndarray
        Frequency values
    spectra : numpy.ndarray
        Power spectra data
    """
    freqs_file = os.path.join(data_dir, f"eeg_freqs_{video_suffix}.npy")
    powers_file = os.path.join(data_dir, f"eeg_powers_{video_suffix}.npy")
    
    # Check if files exist
    if not os.path.exists(freqs_file):
        raise FileNotFoundError(f"Frequency file not found: {freqs_file}")
    if not os.path.exists(powers_file):
        raise FileNotFoundError(f"Power spectra file not found: {powers_file}")
    
    # Load the data
    freqs = np.load(freqs_file)
    spectra = np.load(powers_file)
    
    print(f"Loaded {video_suffix.upper()} data:")
    print(f"  - Frequency range: {freqs[0]:.2f} - {freqs[-1]:.2f} Hz")
    print(f"  - Spectra shape: {spectra.shape}")
    print(f"  - Number of channels: {spectra.shape[0]}")
    print(f"  - Number of frequency points: {spectra.shape[1]}")
    
    return freqs, spectra

def fit_fooof_group(freqs, spectra, video_name, freq_range=[3, 48]):
    """
    Fit FOOOF models to power spectra
    
    Parameters:
    -----------
    freqs : numpy.ndarray
        Frequency values
    spectra : numpy.ndarray
        Power spectra data
    video_name : str
        Name of the video for logging
    freq_range : list
        Frequency range for fitting [min_freq, max_freq]
        
    Returns:
    --------
    fg : FOOOFGroup
        Fitted FOOOFGroup object
    """
    print(f"\n=== Fitting FOOOF Models for {video_name.upper()} ===")
    
    # Initialize FOOOFGroup with parameters optimized for EEG data
    fg = FOOOFGroup(peak_width_limits=[1, 8], 
                    min_peak_height=0.05, 
                    max_n_peaks=6,
                    peak_threshold=2.0,
                    aperiodic_mode='fixed')
    
    print(f"FOOOF Parameters:")
    print(f"  - Peak width limits: {fg.peak_width_limits} Hz")
    print(f"  - Minimum peak height: {fg.min_peak_height}")
    print(f"  - Maximum number of peaks: {fg.max_n_peaks}")
    print(f"  - Peak threshold: {fg.peak_threshold}")
    print(f"  - Aperiodic mode: {fg.aperiodic_mode}")
    print(f"  - Fitting frequency range: {freq_range[0]}-{freq_range[1]} Hz")
    print(f"  - Number of spectra to fit: {spectra.shape[0]}")
    
    # Fit the models
    fg.fit(freqs, spectra, freq_range)
    
    # Print fitting results
    print(f"\n=== {video_name.upper()} Fitting Results ===")
    fg.print_results()
    
    # Get some basic statistics
    r2_values = fg.get_params('r_squared')
    error_values = fg.get_params('error')
    print(f"\nModel fit quality:")
    print(f"  - Mean R²: {np.mean(r2_values):.3f} ± {np.std(r2_values):.3f}")
    print(f"  - Mean error: {np.mean(error_values):.3f} ± {np.std(error_values):.3f}")
    
    return fg

def extract_aperiodic_parameters(fg):
    """
    Extract aperiodic parameters (offset and exponent) from FOOOFGroup
    
    Parameters:
    -----------
    fg : FOOOFGroup
        Fitted FOOOFGroup object
        
    Returns:
    --------
    offsets : numpy.ndarray
        Offset values for each channel
    exponents : numpy.ndarray
        Exponent values for each channel
    """
    # Extract aperiodic parameters
    aperiodic_params = fg.get_params('aperiodic_params')
    
    # For 'fixed' mode, aperiodic_params has shape (n_channels, 2)
    # Column 0: offset, Column 1: exponent
    offsets = aperiodic_params[:, 0]
    exponents = aperiodic_params[:, 1]
    
    print(f"Extracted aperiodic parameters:")
    print(f"  - Offset range: {np.min(offsets):.3f} to {np.max(offsets):.3f}")
    print(f"  - Exponent range: {np.min(exponents):.3f} to {np.max(exponents):.3f}")
    print(f"  - Mean offset: {np.mean(offsets):.3f} ± {np.std(offsets):.3f}")
    print(f"  - Mean exponent: {np.mean(exponents):.3f} ± {np.std(exponents):.3f}")
    
    return offsets, exponents

def create_results_dataframe(video_results):
    """
    Create a pandas DataFrame with results from all videos
    
    Parameters:
    -----------
    video_results : dict
        Dictionary with video names as keys and (offsets, exponents) tuples as values
        
    Returns:
    --------
    df : pandas.DataFrame
        DataFrame with channel-wise results
    """
    # Get the number of channels from the first video
    first_video = list(video_results.keys())[0]
    n_channels = len(video_results[first_video][0])
    
    # Create the base DataFrame with channel numbers
    df = pd.DataFrame({
        'Channel': [f'Ch{i+1:03d}' for i in range(n_channels)]
    })
    
    # Add columns for each video
    for video_name, (offsets, exponents) in video_results.items():
        df[f'{video_name}_offset'] = offsets
        df[f'{video_name}_exponent'] = exponents
    
    print(f"\nCreated results DataFrame:")
    print(f"  - Shape: {df.shape}")
    print(f"  - Columns: {list(df.columns)}")
    print(f"  - Number of channels: {n_channels}")
    
    return df

def save_results_to_excel(df, output_dir="./"):
    """
    Save results DataFrame to Excel file
    
    Parameters:
    -----------
    df : pandas.DataFrame
        Results DataFrame
    output_dir : str
        Output directory
        
    Returns:
    --------
    excel_file : str
        Path to saved Excel file
    """
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Generate filename with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    excel_file = os.path.join(output_dir, f"channel_parameters_means_{timestamp}.xlsx")
    
    # Save to Excel
    df.to_excel(excel_file, index=False, sheet_name='Channel_Parameters')
    
    print(f"\nResults saved to Excel:")
    print(f"  - File: {excel_file}")
    print(f"  - Sheet: Channel_Parameters")
    print(f"  - Rows: {len(df)}")
    print(f"  - Columns: {len(df.columns)}")
    
    return excel_file

def plot_summary_results(video_results, output_dir="./"):
    """
    Create summary plots of the results
    
    Parameters:
    -----------
    video_results : dict
        Dictionary with video names as keys and (offsets, exponents) tuples as values
    output_dir : str
        Output directory for plots
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Plot 1: Offset comparison across videos
    ax1 = axes[0, 0]
    for video_name, (offsets, exponents) in video_results.items():
        ax1.plot(offsets, label=f'{video_name.upper()} Offset', alpha=0.7)
    ax1.set_xlabel('Channel')
    ax1.set_ylabel('Offset')
    ax1.set_title('Aperiodic Offset Across Channels and Videos')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Exponent comparison across videos
    ax2 = axes[0, 1]
    for video_name, (offsets, exponents) in video_results.items():
        ax2.plot(exponents, label=f'{video_name.upper()} Exponent', alpha=0.7)
    ax2.set_xlabel('Channel')
    ax2.set_ylabel('Exponent')
    ax2.set_title('Aperiodic Exponent Across Channels and Videos')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Offset distribution
    ax3 = axes[1, 0]
    for video_name, (offsets, exponents) in video_results.items():
        ax3.hist(offsets, alpha=0.6, bins=20, label=f'{video_name.upper()}')
    ax3.set_xlabel('Offset')
    ax3.set_ylabel('Frequency')
    ax3.set_title('Distribution of Aperiodic Offsets')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Exponent distribution
    ax4 = axes[1, 1]
    for video_name, (offsets, exponents) in video_results.items():
        ax4.hist(exponents, alpha=0.6, bins=20, label=f'{video_name.upper()}')
    ax4.set_xlabel('Exponent')
    ax4.set_ylabel('Frequency')
    ax4.set_title('Distribution of Aperiodic Exponents')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save the plot
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    plot_file = os.path.join(output_dir, f"fooof_summary_results_{timestamp}.png")
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"Summary plot saved to: {plot_file}")

def main():
    """
    Main function to analyze multiple videos and export to Excel
    """
    print("=== Multi-Video EEG FOOOF Analysis ===")
    
    # Configuration
    data_dir = "f:/eye_eeg/fooof"
    output_dir = "f:/eye_eeg/naodian_junzhi"
    
    # Define videos to process
    videos = ['video1', 'video2', 'video3']
    freq_range = [3, 48]  # Hz - frequency range for FOOOF fitting
    
    print(f"Data directory: {data_dir}")
    print(f"Output directory: {output_dir}")
    print(f"Videos to process: {videos}")
    print(f"Frequency range: {freq_range[0]}-{freq_range[1]} Hz")
    print()
    
    # Dictionary to store results
    video_results = {}
    
    # Process each video
    for video_name in videos:
        try:
            print(f"\n{'='*60}")
            print(f"Processing {video_name.upper()}")
            print(f"{'='*60}")
            
            # Load data
            freqs, spectra = load_video_data(data_dir, video_name)
            
            # Fit FOOOF models
            fg = fit_fooof_group(freqs, spectra, video_name, freq_range)
            
            # Extract aperiodic parameters
            offsets, exponents = extract_aperiodic_parameters(fg)
            
            # Store results
            video_results[video_name] = (offsets, exponents)
            
            # Save individual video report
            report_filename = f'EEG_FOOOFGroup_report_{video_name}_120Hz'
            fg.save_report(report_filename)
            print(f"Individual report saved: {report_filename}.pdf")
            
        except Exception as e:
            print(f"Error processing {video_name}: {str(e)}")
            continue
    
    # Check if we have results
    if not video_results:
        print("No videos were successfully processed!")
        return
    
    print(f"\n{'='*60}")
    print("Creating Combined Results")
    print(f"{'='*60}")
    
    # Create combined results DataFrame
    df = create_results_dataframe(video_results)
    
    # Display sample of results
    print(f"\nSample of results (first 10 channels):")
    print(df.head(10).to_string(index=False))
    
    # Save to Excel
    excel_file = save_results_to_excel(df, output_dir)
    
    # Create summary plots
    plot_summary_results(video_results, output_dir)
    
    # Print final summary
    print(f"\n{'='*60}")
    print("Analysis Complete!")
    print(f"{'='*60}")
    print(f"Processed videos: {list(video_results.keys())}")
    print(f"Total channels: {len(df)}")
    print(f"Excel file: {excel_file}")
    print(f"Summary plots saved to: {output_dir}")
    
    # Display basic statistics
    print(f"\nBasic Statistics:")
    for video_name, (offsets, exponents) in video_results.items():
        print(f"{video_name.upper()}:")
        print(f"  - Mean offset: {np.mean(offsets):.3f} ± {np.std(offsets):.3f}")
        print(f"  - Mean exponent: {np.mean(exponents):.3f} ± {np.std(exponents):.3f}")

if __name__ == "__main__":
    main()
