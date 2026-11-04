import pandas as pd
import numpy as np
import os
import glob

def merge_feature_files(root_dir, output_dir=None):
    if output_dir is None:
        output_dir = root_dir

    cell_feature_files = glob.glob(os.path.join(root_dir, "*merge.csv"))
    ld_feature_files = glob.glob(os.path.join(root_dir, "*yolo_LD_feature.csv"))
    celL_case_name = [os.path.basename(f).replace(" merge.csv", "") for f in cell_feature_files]
    ld_case_name = [os.path.basename(f).replace(" yolo_LD_feature.csv", "") for f in ld_feature_files]

    case_names = set(celL_case_name).intersection(ld_case_name)
    
    for name in case_names:
        print(f"Processing....{name}")
        cell_file = pd.read_csv(os.path.join(root_dir, name + ' merge.csv'))
        ld_file = pd.read_csv(os.path.join(root_dir, name + ' yolo_LD_feature.csv'))

        filename = ld_file['image_name'].values.reshape(-1, 1)
        ld_feature = ld_file.values[:, 9:14]
        morph_feature = cell_file.values[:, [1, 4, 5, 6, 7, 9, 11, 13, 14, 15]]
        comp_feature = cell_file.values[:, [25, 31, 32, 33, 34, 35]]
        label = ld_file['cell'].values.reshape(-1, 1)

        morph_name = list(cell_file.columns[[1, 4, 5, 6,  7, 9, 11, 13, 14, 15]])
        comp_name = list(cell_file.columns[[25, 31, 32, 33, 34, 35]])
        ld_name = list(ld_file.columns[9:14])
        print(morph_name)
        print(comp_name)
        print(ld_name)

        merge_df = pd.DataFrame(np.concatenate([filename, label, morph_feature, ld_feature, comp_feature], axis=1), columns=['fig_name', 'cell_number']+morph_name+ld_name+comp_name)
        merge_df.to_excel(os.path.join(output_dir, name + 'all feature merge.xlsx'), index=False)





merge_feature_files("./data/negative")
merge_feature_files("./data/positive")