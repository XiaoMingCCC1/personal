import logging
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

logger = logging.getLogger(__name__)
if not logger.handlers:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

def create_boxplots(df, output_dir):
    plt.rcParams.update({
        "axes.titlesize": 18,
        "axes.labelsize": 16,
        "xtick.labelsize": 15,
        "ytick.labelsize": 15
    })
    colors = ['#BAD3E4', '#F5DFA7', '#F1E4E6']
    features = ['saccade_duration', 'blink_rate', 'average_pupil_size', 'gaze_range']
    feature_names = ['Average Fixation Duration (ms)', 'Blink Rate (per minute)', 'Average Pupil Diameter (px)', 'Gaze Range (px)']
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    videos = ['video1', 'video2', 'video3']
    for i, (feature, name) in enumerate(zip(features, feature_names)):
        if feature in df.columns:
            data_for_plot = []
            labels = []
            for video in videos:
                video_data = df[df['video_id'] == video][feature].dropna()
                if len(video_data) > 0:
                    data_for_plot.append(video_data)
                    labels.append(f'Video {video[-1]}')
            if data_for_plot:
                positions = (np.arange(len(data_for_plot)) * 0.65) + 1
                box_plot = axes[i].boxplot(
                    data_for_plot,
                    labels=labels,
                    patch_artist=True,
                    showfliers=False,
                    positions=positions,
                    widths=0.5
                )
                for j, (patch, color) in enumerate(zip(box_plot['boxes'], colors[:len(data_for_plot)])):
                    patch.set_facecolor(color)
                    patch.set_alpha(0.7)
                axes[i].set_title(name, fontweight='bold')
                axes[i].set_xlabel('Video')
                axes[i].set_ylabel('Value')
                axes[i].grid(True, alpha=0.3)
                axes[i].set_xticks(positions)
                axes[i].set_xticklabels(labels)
                axes[i].tick_params(axis='both', labelsize=14)
            else:
                axes[i].text(0.5, 0.5, 'No Valid Data', ha='center', va='center', transform=axes[i].transAxes, fontsize=14)
                axes[i].set_title(name, fontweight='bold')
                axes[i].set_xlabel('Video')
                axes[i].set_ylabel('Value')
    plt.tight_layout()
    output_path = Path(output_dir) / "eyetracking_boxplots_2.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    logger.info(f"Boxplots saved to: {output_path}")

if __name__ == "__main__":
    csv_path = Path("f:/eye_eeg/eye_results/yandong/1/eyetracking_features_clean.csv")
    output_dir = Path("f:/eye_eeg/eye_results/yandong/1")
    df = pd.read_csv(csv_path)
    create_boxplots(df, output_dir)