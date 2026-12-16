"""
Converting text files from data folder into hdf5 files to maintain code integrity across both systems, 
Pass in a number or a collection of numbers i.e. "1", "12", "1234" into command line call, creates a subdirectory in current dir called "datasets" and writes hdf5 file of selected datasets into said subdir
"""
import h5py
import sys
from pathlib import Path
import numpy as np



if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("To write datasets: python3 write_to_hdf5.py <dataset_numbers> (e.g., 1, 12, 1234)")
    arg = sys.argv[1]

    mult = False

    dirnames = ["data", "CMAPSSdata"]

    data_dir = next((Path(d) for d in dirnames if Path(d).is_dir()), None) # searches for first instance of d in dirnames in current wd, if not found, sets equal to None
    if data_dir is None: 
        sys.exit("Data directory not found. Check named 'data' or 'CMAPSSData'")

    if len(arg) > 1:
        mult = True
    nums = list(arg)


    train_data = {idx : np.loadtxt(data_dir / f"train_FD00{idx}.txt") for idx in nums}
    test_data = {idx : np.loadtxt(data_dir / f"test_FD00{idx}.txt") for idx in nums}
    test_targets = {idx : np.loadtxt(data_dir / f"RUL_FD00{idx}.txt") for idx in nums}

    out_dir = Path("./datasets/")
    out_dir.mkdir(parents = True, exist_ok= True)
    

    """
    hdf5 file structure:
    Subgroups for each dataset type (train, test, test_labels).
    Uses traditional directory and subdirectory navigation structure
    Subdirs called training_set, testing_set, and testing_targets, 
    with filenames train_{idx}, test_{idx}, target_{idx} as seen in code below
    """


    with h5py.File(out_dir / "cmapss_data.hdf5", "a") as hf:
        train = hf.require_group("training_set")
        test = hf.require_group("testing_set")
        targets = hf.require_group("testing_targets")
        


        for idx in nums:
            if f"train_{idx}" in train:
                print(f"Dataset {idx} already in hdf5 file, skipping.")
                continue
            train.create_dataset(f"train_{idx}", data = train_data[idx])
            test.create_dataset(f"test_{idx}", data = test_data[idx])
            targets.create_dataset(f"target_{idx}", data = test_targets[idx])
    
        


        




        
