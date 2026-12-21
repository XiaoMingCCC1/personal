%% EEG Topography Plotting Script
% Plot whole-brain coupling values based on PAC coupling data
% Data source: pac_coupling_detailed_20251030_153128.csv
% Electrode position file: GSN_HydroCel_129.sfp

clear; clc; close all;

%% 1. Load PAC Coupling Data File
data_file = 'F:\eye_eeg\ouhe\results_old\pac_coupling_detailed_20251030_153128.csv';
fprintf('Loading PAC coupling data file: %s\n', data_file);

% Read CSV data
data_table = readtable(data_file);

% Filter data for subject A00053375
subject_data = data_table(strcmp(data_table.subject_id, 'A00053375'), :);
fprintf('Successfully loaded data for subject A00053375, total %d rows\n', height(subject_data));

% Extract coupling indicator data for each video
video1_data = subject_data(subject_data.video_id == 1, :);
video2_data = subject_data(subject_data.video_id == 2, :);
video3_data = subject_data(subject_data.video_id == 3, :);

% Ensure data is sorted by channel
video1_data = sortrows(video1_data, 'channel');
video2_data = sortrows(video2_data, 'channel');
video3_data = sortrows(video3_data, 'channel');

% Extract 8 coupling indicators (121 channels per video)
% Offset-related indicators
video1_offset_pearson = video1_data.offset_pearson_r;
video1_offset_spearman = video1_data.offset_spearman_r;
video1_offset_cross_corr = video1_data.offset_cross_corr;
video1_offset_mutual_info = video1_data.offset_mutual_info;

video2_offset_pearson = video2_data.offset_pearson_r;
video2_offset_spearman = video2_data.offset_spearman_r;
video2_offset_cross_corr = video2_data.offset_cross_corr;
video2_offset_mutual_info = video2_data.offset_mutual_info;

video3_offset_pearson = video3_data.offset_pearson_r;
video3_offset_spearman = video3_data.offset_spearman_r;
video3_offset_cross_corr = video3_data.offset_cross_corr;
video3_offset_mutual_info = video3_data.offset_mutual_info;

% Exponent-related indicators
video1_exponent_pearson = video1_data.exponent_pearson_r;
video1_exponent_spearman = video1_data.exponent_spearman_r;
video1_exponent_cross_corr = video1_data.exponent_cross_corr;
video1_exponent_mutual_info = video1_data.exponent_mutual_info;

video2_exponent_pearson = video2_data.exponent_pearson_r;
video2_exponent_spearman = video2_data.exponent_spearman_r;
video2_exponent_cross_corr = video2_data.exponent_cross_corr;
video2_exponent_mutual_info = video2_data.exponent_mutual_info;

video3_exponent_pearson = video3_data.exponent_pearson_r;
video3_exponent_spearman = video3_data.exponent_spearman_r;
video3_exponent_cross_corr = video3_data.exponent_cross_corr;
video3_exponent_mutual_info = video3_data.exponent_mutual_info;

fprintf('Successfully extracted PAC coupling indicator data for %d channels\n', length(video1_offset_pearson));

%% 2. Load Electrode Position File and Create chanlocs Structure
sfp_file = 'F:\eye_eeg\GSN_HydroCel_129.sfp';
fprintf('Loading electrode position file: %s\n', sfp_file);

% Read SFP file
fid = fopen(sfp_file, 'r');
if fid == -1
    error('Cannot open electrode position file: %s', sfp_file);
end

% Parse SFP file
electrode_data = {};
line_count = 0;
while ~feof(fid)
    line = fgetl(fid);
    if ischar(line) && ~isempty(line)
        parts = strsplit(line, '\t');
        if length(parts) >= 4
            line_count = line_count + 1;
            electrode_data{line_count, 1} = parts{1}; % Electrode name
            electrode_data{line_count, 2} = str2double(parts{2}); % X coordinate
            electrode_data{line_count, 3} = str2double(parts{3}); % Y coordinate
            electrode_data{line_count, 4} = str2double(parts{4}); % Z coordinate
        end
    end
end
fclose(fid);

fprintf('Successfully loaded %d electrode positions\n', line_count);

%% 3. Filter 121 Electrodes Corresponding to Data
% Exclude first 3 fiducial electrodes (FidNz, FidT9, FidT10) and last Cz electrode
% Keep only first 121 electrodes from E1-E128
valid_electrodes = {};
valid_coords = [];
valid_count = 0;

for i = 1:line_count
    electrode_name = electrode_data{i, 1};
    % Select only electrodes starting with 'E' and numbered 1-121
    if length(electrode_name) > 1 && electrode_name(1) == 'E'
        electrode_num_str = electrode_name(2:end);
        electrode_num = str2double(electrode_num_str);
        if ~isnan(electrode_num) && electrode_num >= 1 && electrode_num <= 121
            valid_count = valid_count + 1;
            valid_electrodes{valid_count} = electrode_name;
            valid_coords(valid_count, :) = [electrode_data{i, 2}, electrode_data{i, 3}, electrode_data{i, 4}];
        end
    end
end

fprintf('Filtered %d valid electrodes for plotting\n', valid_count);

%% 4. Create EEGLAB-Compatible chanlocs Structure
chanlocs = struct();
for i = 1:valid_count
    chanlocs(i).labels = valid_electrodes{i};
    
    % Convert 3D coordinates to spherical coordinates
    x = valid_coords(i, 1);
    y = valid_coords(i, 2);
    z = valid_coords(i, 3);
    
    % Calculate spherical coordinates
    radius = sqrt(x^2 + y^2 + z^2);
    theta = atan2(y, x) * 180 / pi;  % Azimuth angle (degrees)
    phi = acos(z / radius) * 180 / pi;  % Polar angle (degrees)
    
    chanlocs(i).theta = theta;
    chanlocs(i).radius = (phi / 180) * 0.5;  % Normalized radius
    chanlocs(i).X = x;
    chanlocs(i).Y = y;
    chanlocs(i).Z = z;
    chanlocs(i).sph_theta = theta;
    chanlocs(i).sph_phi = phi;
    chanlocs(i).sph_radius = radius;
end

%% 5. Calculate global data range for PAC coupling indicators
fprintf('\n=== Calculate Global Data Range for PAC Coupling Indicators ===\n');

% Calculate global range for each coupling indicator
% Offset Pearson
all_offset_pearson = [video1_offset_pearson; video2_offset_pearson; video3_offset_pearson];
global_offset_pearson_range = [min(all_offset_pearson), max(all_offset_pearson)];

% Offset Spearman
all_offset_spearman = [video1_offset_spearman; video2_offset_spearman; video3_offset_spearman];
global_offset_spearman_range = [min(all_offset_spearman), max(all_offset_spearman)];

% Offset Cross-Correlation
all_offset_cross_corr = [video1_offset_cross_corr; video2_offset_cross_corr; video3_offset_cross_corr];
global_offset_cross_corr_range = [min(all_offset_cross_corr), max(all_offset_cross_corr)];

% Offset Mutual Information
all_offset_mutual_info = [video1_offset_mutual_info; video2_offset_mutual_info; video3_offset_mutual_info];
global_offset_mutual_info_range = [min(all_offset_mutual_info), max(all_offset_mutual_info)];

% Exponent Pearson
all_exponent_pearson = [video1_exponent_pearson; video2_exponent_pearson; video3_exponent_pearson];
global_exponent_pearson_range = [min(all_exponent_pearson), max(all_exponent_pearson)];

% Exponent Spearman
all_exponent_spearman = [video1_exponent_spearman; video2_exponent_spearman; video3_exponent_spearman];
global_exponent_spearman_range = [min(all_exponent_spearman), max(all_exponent_spearman)];

% Exponent Cross-Correlation
all_exponent_cross_corr = [video1_exponent_cross_corr; video2_exponent_cross_corr; video3_exponent_cross_corr];
global_exponent_cross_corr_range = [min(all_exponent_cross_corr), max(all_exponent_cross_corr)];

% Exponent Mutual Information
all_exponent_mutual_info = [video1_exponent_mutual_info; video2_exponent_mutual_info; video3_exponent_mutual_info];
global_exponent_mutual_info_range = [min(all_exponent_mutual_info), max(all_exponent_mutual_info)];

fprintf('PAC coupling indicator global statistics:\n');
fprintf('  Offset Pearson range: [%.4f, %.4f]\n', global_offset_pearson_range(1), global_offset_pearson_range(2));
fprintf('  Offset Spearman range: [%.4f, %.4f]\n', global_offset_spearman_range(1), global_offset_spearman_range(2));
fprintf('  Offset Cross-Corr range: [%.4f, %.4f]\n', global_offset_cross_corr_range(1), global_offset_cross_corr_range(2));
fprintf('  Offset Mutual Info range: [%.4f, %.4f]\n', global_offset_mutual_info_range(1), global_offset_mutual_info_range(2));
fprintf('  Exponent Pearson range: [%.4f, %.4f]\n', global_exponent_pearson_range(1), global_exponent_pearson_range(2));
fprintf('  Exponent Spearman range: [%.4f, %.4f]\n', global_exponent_spearman_range(1), global_exponent_spearman_range(2));
fprintf('  Exponent Cross-Corr range: [%.4f, %.4f]\n', global_exponent_cross_corr_range(1), global_exponent_cross_corr_range(2));
fprintf('  Exponent Mutual Info range: [%.4f, %.4f]\n', global_exponent_mutual_info_range(1), global_exponent_mutual_info_range(2));

fprintf('\n=== Start Drawing PAC Coupling Topography ===\n');

%% 6. Define data, titles and global ranges for 24 subplots
all_subplot_data = {
    % Offset indicators (12 subplots)
    {video1_offset_pearson, 'Video1 Offset Pearson', global_offset_pearson_range};
    {video2_offset_pearson, 'Video2 Offset Pearson', global_offset_pearson_range};
    {video3_offset_pearson, 'Video3 Offset Pearson', global_offset_pearson_range};
    {video1_offset_spearman, 'Video1 Offset Spearman', global_offset_spearman_range};
    {video2_offset_spearman, 'Video2 Offset Spearman', global_offset_spearman_range};
    {video3_offset_spearman, 'Video3 Offset Spearman', global_offset_spearman_range};
    {video1_offset_cross_corr, 'Video1 Offset Cross-Corr', global_offset_cross_corr_range};
    {video2_offset_cross_corr, 'Video2 Offset Cross-Corr', global_offset_cross_corr_range};
    {video3_offset_cross_corr, 'Video3 Offset Cross-Corr', global_offset_cross_corr_range};
    {video1_offset_mutual_info, 'Video1 Offset Mutual Info', global_offset_mutual_info_range};
    {video2_offset_mutual_info, 'Video2 Offset Mutual Info', global_offset_mutual_info_range};
    {video3_offset_mutual_info, 'Video3 Offset Mutual Info', global_offset_mutual_info_range};
    % Exponent indicators (12 subplots)
    {video1_exponent_pearson, 'Video1 Exponent Pearson', global_exponent_pearson_range};
    {video2_exponent_pearson, 'Video2 Exponent Pearson', global_exponent_pearson_range};
    {video3_exponent_pearson, 'Video3 Exponent Pearson', global_exponent_pearson_range};
    {video1_exponent_spearman, 'Video1 Exponent Spearman', global_exponent_spearman_range};
    {video2_exponent_spearman, 'Video2 Exponent Spearman', global_exponent_spearman_range};
    {video3_exponent_spearman, 'Video3 Exponent Spearman', global_exponent_spearman_range};
    {video1_exponent_cross_corr, 'Video1 Exponent Cross-Corr', global_exponent_cross_corr_range};
    {video2_exponent_cross_corr, 'Video2 Exponent Cross-Corr', global_exponent_cross_corr_range};
    {video3_exponent_cross_corr, 'Video3 Exponent Cross-Corr', global_exponent_cross_corr_range};
    {video1_exponent_mutual_info, 'Video1 Exponent Mutual Info', global_exponent_mutual_info_range};
    {video2_exponent_mutual_info, 'Video2 Exponent Mutual Info', global_exponent_mutual_info_range};
    {video3_exponent_mutual_info, 'Video3 Exponent Mutual Info', global_exponent_mutual_info_range}
};

% Define titles for 4 large figures
figure_titles = {
    'Whole-Brain Coupling Values: Offset Pearson & Spearman Correlation';
    'Whole-Brain Coupling Values: Offset Cross-Correlation & Mutual Information';
    'Whole-Brain Coupling Values: Exponent Pearson & Spearman Correlation';
    'Whole-Brain Coupling Values: Exponent Cross-Correlation & Mutual Information'
};

%% 7. Draw 4 large figures with improved layout
for fig_idx = 1:4
    % Create new figure
    figure('Position', [50 + (fig_idx-1)*50, 50 + (fig_idx-1)*50, 1600, 900], 'Color', 'white');
    
    % Calculate subplot index range for current figure
    start_idx = (fig_idx - 1) * 6 + 1;
    end_idx = fig_idx * 6;
    
    fprintf('\n=== Drawing Figure %d: %s ===\n', fig_idx, figure_titles{fig_idx});

    % 布局参数 - 优化间距以容纳colorbar
    nrows = 2;
    ncols = 3;
    left_margin = 0.05;      % 左边距
    right_margin = 0.02;     % 右边距
    top_margin = 0.08;       % 上边距
    bottom_margin = 0.08;    % 下边距
    hgap = 0.12;             % 水平间距（增加以容纳colorbar）
    vgap = 0.12;             % 垂直间距
    
    % 计算每个subplot的宽度和高度
    total_width = 1 - left_margin - right_margin;
    total_height = 1 - top_margin - bottom_margin;
    subplot_width = (total_width - (ncols-1)*hgap) / ncols;
    subplot_height = (total_height - (nrows-1)*vgap) / nrows;
    
    % Draw 6 subplots (2 rows × 3 columns layout)
    for sub_idx = 1:6
        global_idx = start_idx + sub_idx - 1;
        data = all_subplot_data{global_idx}{1};
        title_str = all_subplot_data{global_idx}{2};
        global_range = all_subplot_data{global_idx}{3};
        
        % Calculate subplot position (2 rows × 3 columns)
        row = ceil(sub_idx/3);  % Row number (1-2)
        col = mod(sub_idx-1, 3) + 1;  % Column number (1-3)
        
        % 计算subplot的精确位置
        x_pos = left_margin + (col-1)*(subplot_width + hgap);
        y_pos = 1 - top_margin - row*subplot_height - (row-1)*vgap;
        
        % Create subplot at calculated position
        ax = subplot('Position', [x_pos, y_pos, subplot_width, subplot_height]);
        
        % 处理可能的无效数据范围
        if global_range(1) == global_range(2)
            eps_val = max(1e-6, max(abs(global_range(2)), 1) * 1e-3);
            plot_range = [global_range(1) - eps_val, global_range(2) + eps_val];
        else
            plot_range = global_range;
        end
        
        % Draw topography
        topoplot(data, chanlocs, ...
            'electrodes', 'on', ...
            'style', 'both', ...
            'numcontour', 6, ...
            'maplimits', plot_range, ...
            'shading', 'interp', ...
            'conv', 'off', ...
            'headrad', 0.6, ...
            'plotrad', 0.6, ...
            'intrad', 0.6, ...
            'noplot', 'off', ...
            'verbose', 'off');
        
        % 设置color axis
        caxis(ax, plot_range);
        
        % 添加标题
        title(title_str, 'FontSize', 12, 'FontWeight', 'bold', 'Interpreter', 'none');
        
        % 添加colorbar并调整位置
        cb = colorbar('Location', 'eastoutside');
        set(cb, 'FontSize', 10, 'FontWeight', 'bold');
        
        % 微调colorbar位置以确保不重叠
        cb_pos = get(cb, 'Position');
        ax_pos = get(ax, 'Position');
        
        % 设置colorbar宽度和位置
        cb_width = 0.015;
        cb_gap = 0.01;  % colorbar与subplot之间的间距
        
        set(cb, 'Position', [ax_pos(1) + ax_pos(3) + cb_gap, ax_pos(2), cb_width, ax_pos(4)]);
        
        % 恢复subplot位置（防止被colorbar改变）
        set(ax, 'Position', [x_pos, y_pos, subplot_width, subplot_height]);
        
        % Output debug information
        data_min = min(data);
        data_max = max(data);
        fprintf('  Subplot %d (row %d col %d): %s, data range: [%.4f, %.4f]\n', ...
            sub_idx, row, col, title_str, data_min, data_max);
    end
    
    % 添加总标题
    sgtitle(figure_titles{fig_idx}, 'FontSize', 14, 'FontWeight', 'bold');
end

%% 8. Save 4 large figures
fprintf('\n=== Saving 4 Large Figures ===\n');

% Generate timestamp
timestamp = datestr(now, 'yyyymmdd_HHMMSS');

% Define filename prefixes
file_prefixes = {
    'whole_brain_coupling_offset_correlation';
    'whole_brain_coupling_offset_crosscorr_mutualinfo';
    'whole_brain_coupling_exponent_correlation';
    'whole_brain_coupling_exponent_crosscorr_mutualinfo'
};

% Save each figure
saved_files = {};
for fig_idx = 1:4
    % Select corresponding figure window and get handle
    fig_handle = figure(fig_idx);
    
    % Generate filename
    output_file = sprintf('F:\\eye_eeg\\%s_A00053375_%s.png', file_prefixes{fig_idx}, timestamp);
    output_file_hires = sprintf('F:\\eye_eeg\\%s_A00053375_hires_%s.png', file_prefixes{fig_idx}, timestamp);
    
    % Save standard resolution version
    saveas(fig_handle, output_file, 'png');
    fprintf('Figure %d saved: %s\n', fig_idx, output_file);
    
    % Save high resolution version
    try
        print(fig_handle, output_file_hires, '-dpng', '-r300');
        fprintf('High-res Figure %d saved: %s\n', fig_idx, output_file_hires);
    catch ME
        fprintf('Warning: Failed to save high-res Figure %d: %s\n', fig_idx, ME.message);
        try
            exportgraphics(fig_handle, output_file_hires, 'Resolution', 300);
            fprintf('High-res Figure %d saved using exportgraphics: %s\n', fig_idx, output_file_hires);
        catch ME2
            fprintf('Error: Could not save high-res Figure %d: %s\n', fig_idx, ME2.message);
        end
    end
    
    % Record saved files
    saved_files{end+1} = output_file;
    saved_files{end+1} = output_file_hires;
end

%% 9. Display completion information
fprintf('\n=== Whole-Brain Coupling EEG Topography Completed ===\n');
fprintf('Subject: A00053375\n');
fprintf('Total: 4 large figures with 6 subplots each (24 coupling indicators)\n');
fprintf('Coupling Indicators:\n');
fprintf('  Offset: Pearson correlation, Spearman correlation, Cross-correlation, Mutual information\n');
fprintf('  Exponent: Pearson correlation, Spearman correlation, Cross-correlation, Mutual information\n');
fprintf('Videos: Video1, Video2, Video3\n');
fprintf('Saved files:\n');
for i = 1:length(saved_files)
    fprintf('  %s\n', saved_files{i});
end

fprintf('\nWhole-Brain Coupling EEG Topography Analysis Completed!\n');
