load('F:\eye_eeg\matlab\headmodel_surf_openmeeg.mat');
cortex=load ('F:\eye_eeg\matlab\tess_cortex_pial_high_4000V.mat','Vertices','Faces');
% cortex=load ('X:\brainstorm\brainstorm_db\Protocol01\anat\Subject04\tess_cortex_pial_low_4000V.mat','Vertices','Faces');
Lvj = bst_gain_orient(Gain, GridOrient);
[Tjv,~]= mkfilt_eloreta(Lvj,0.05);
source_data=pagemtimes(Tjv',loadings);