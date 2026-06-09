# -*- coding: utf-8 -*-
"""
Unified UniProt Data Processor for Homo_Sapiens / Mouse / rat

Purpose
-------
This script processes three folders inside:

    D:\Homo\datah

Expected folders:
    1. Homo_Sapiens
    2. Mouse
    3. rat

Each folder should contain:
    - one HDF5 embedding file
    - one UniProt TSV annotation file

Label rule:
    EC number present  -> Enzyme      -> Label = 1
    EC number missing  -> Non-enzyme  -> Label = 0

Unmatched rule:
    If a protein exists in HDF5 but its UniProt ID is not found in TSV,
    it is marked as Unknown and excluded from final ML datasets.

Final split:
    Training/CV data:
        Homo_Sapiens + Mouse

    External independent test data:
        rat

Outputs
-------
D:\Homo\processed_results_species_split
    processed_embeddings/
        Homo_Sapiens/
        Mouse/
        rat/
    combined_data/
        all_homo_mouse_rat_labeled_combined.csv
        homo_mouse_train_full.csv
        rat_external_test_full.csv
        homo_mouse_train_binary.csv
        rat_external_test_binary.csv
        homo_mouse_rat_binary_combined_with_split.csv
    statistics/
        processing_statistics.csv
        species_split_summary.csv
"""

import os
import json
import h5py
import numpy as np
import pandas as pd


# =============================================================================
# 1. Configuration
# =============================================================================

base_data_dir = r"D:\Homo\datah"
output_base_dir = r"D:\Homo\processed_results_species_split"

TRAIN_FOLDERS = ["Homo_Sapiens", "Mouse"]
TEST_FOLDERS = ["rat"]

EXPECTED_FOLDERS = TRAIN_FOLDERS + TEST_FOLDERS

os.makedirs(output_base_dir, exist_ok=True)

processed_dir = os.path.join(output_base_dir, "processed_embeddings")
combined_dir = os.path.join(output_base_dir, "combined_data")
stats_dir = os.path.join(output_base_dir, "statistics")

os.makedirs(processed_dir, exist_ok=True)
os.makedirs(combined_dir, exist_ok=True)
os.makedirs(stats_dir, exist_ok=True)


# =============================================================================
# 2. Helper Functions
# =============================================================================

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path


def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=4)


def is_hdf5_file(file_path):
    """Return True if file_path is a readable HDF5 file containing at least one key."""
    try:
        with h5py.File(file_path, "r") as f:
            keys = list(f.keys())
            if len(keys) > 0:
                print(f"    ✓ Valid HDF5: {os.path.basename(file_path)} with {len(keys)} keys")
                return True
        return False
    except Exception:
        return False


def find_files(folder_path, folder_name):
    """
    Find HDF5 and TSV files in a folder.
    This is flexible: HDF5 file can have .h5/.hdf5 extension or no extension.
    """
    print(f"  Searching files in {folder_name}...")
    all_files = os.listdir(folder_path)
    print(f"  All files: {all_files}")

    hdf5_files = []
    tsv_files = []

    for file in all_files:
        file_path = os.path.join(folder_path, file)

        if not os.path.isfile(file_path):
            continue

        low = file.lower()

        if low.endswith(".tsv"):
            tsv_files.append(file_path)
            print(f"    Found TSV file: {file}")

        elif low.endswith(".gz"):
            print(f"    Skipping gz file: {file}")
            continue

        else:
            if is_hdf5_file(file_path):
                hdf5_files.append(file_path)
                print(f"    Found HDF5 file: {file}")
            else:
                print(f"    Skipping non-HDF5 file: {file}")

    print(f"  Final HDF5 files: {[os.path.basename(f) for f in hdf5_files]}")
    print(f"  Final TSV files: {[os.path.basename(f) for f in tsv_files]}")

    return hdf5_files, tsv_files


def process_hdf5_embeddings(hdf5_path, folder_name):
    """Read HDF5 embeddings and return UniProt IDs and embedding matrix."""
    print(f"  Processing HDF5 embeddings for {folder_name}...")

    uniprot_ids = []
    embeddings = []

    try:
        with h5py.File(hdf5_path, "r") as f:
            protein_ids = list(f.keys())
            print(f"    Found {len(protein_ids)} protein entries")

            for i, pid in enumerate(protein_ids[:5]):
                print(f"      Sample {i + 1}: {pid} -> shape {f[pid][:].shape}")

            for pid in protein_ids:
                emb = np.asarray(f[pid][:], dtype=np.float32).reshape(-1)
                uniprot_ids.append(str(pid))
                embeddings.append(emb)

        if not embeddings:
            print(f"    ERROR: No embeddings found in {hdf5_path}")
            return None, None, 0

        # Check embedding dimensions
        dims = [e.shape[0] for e in embeddings]
        unique_dims = sorted(set(dims))
        if len(unique_dims) != 1:
            raise ValueError(f"Inconsistent embedding dimensions found in {folder_name}: {unique_dims}")

        uniprot_ids = np.array(uniprot_ids)
        embeddings = np.vstack(embeddings).astype(np.float32)

        print(f"    Successfully processed {len(uniprot_ids)} embeddings")
        print(f"    Final embedding matrix shape: {embeddings.shape}")

        return uniprot_ids, embeddings, len(uniprot_ids)

    except Exception as e:
        print(f"  ERROR processing HDF5 for {folder_name}: {str(e)}")
        import traceback
        traceback.print_exc()
        return None, None, 0


def detect_ec_column(df):
    """Find the EC number column in UniProt TSV."""
    # Prefer exact common names first
    preferred = ["EC number", "EC Number", "EC_number", "EC"]
    for col in preferred:
        if col in df.columns:
            return col

    # Flexible fallback
    for col in df.columns:
        col_low = col.lower()
        if "ec number" in col_low or col_low == "ec" or "enzyme commission" in col_low:
            return col

    return None


def classify_enzymes_from_tsv(tsv_path, folder_name):
    """
    Classify proteins based on EC number.

    Rule:
        EC number present and non-empty -> Enzyme
        EC number missing/empty/'nan'   -> Non-enzyme
    """
    print(f"  Classifying enzymes for {folder_name}...")

    try:
        df = pd.read_csv(tsv_path, sep="\t")
        print(f"    TSV shape: {df.shape}")
        print(f"    Available columns: {df.columns.tolist()}")

        if "Entry" not in df.columns:
            print("    ERROR: Required 'Entry' column not found in TSV")
            return None, 0, 0

        df["Entry"] = df["Entry"].astype(str).str.strip()

        ec_column = detect_ec_column(df)
        if ec_column is None:
            print("    ERROR: No EC number column found in TSV")
            return None, 0, 0

        print(f"    Using EC column: {ec_column}")
        print(f"    Sample Entry IDs: {df['Entry'].head(3).tolist()}")

        def has_ec_number(ec_text):
            if pd.isna(ec_text):
                return False
            ec_str = str(ec_text).strip()
            if ec_str == "" or ec_str.lower() in ["nan", "none", "null", "-"]:
                return False
            return True

        def is_enzyme(ec_text):
            return "Enzyme" if has_ec_number(ec_text) else "Non-enzyme"

        def get_ec_class(ec_text):
            if not has_ec_number(ec_text):
                return 0

            # UniProt may have multiple EC numbers like "1.1.1.1; 2.7.7.7"
            ec_str = str(ec_text).strip()
            first_ec = ec_str.split(";")[0].strip()

            if first_ec and first_ec[0].isdigit():
                try:
                    ec_class = int(first_ec[0])
                    if 1 <= ec_class <= 7:
                        return ec_class
                except Exception:
                    pass
            return 0

        df["Enzyme_Classification"] = df[ec_column].apply(is_enzyme)
        df["EC_Class"] = df[ec_column].apply(get_ec_class)

        enzyme_count = int((df["Enzyme_Classification"] == "Enzyme").sum())
        non_enzyme_count = int((df["Enzyme_Classification"] == "Non-enzyme").sum())

        print(f"    Classification results: {enzyme_count} enzymes, {non_enzyme_count} non-enzymes")

        if enzyme_count > 0:
            print("    EC class distribution:")
            class_names = {
                1: "Oxidoreductases",
                2: "Transferases",
                3: "Hydrolases",
                4: "Lyases",
                5: "Isomerases",
                6: "Ligases",
                7: "Translocases",
            }
            for ec_class in range(1, 8):
                class_count = int((df["EC_Class"] == ec_class).sum())
                if class_count > 0:
                    print(f"      Class {ec_class} ({class_names[ec_class]}): {class_count}")

        return df, enzyme_count, non_enzyme_count

    except Exception as e:
        print(f"  ERROR classifying enzymes for {folder_name}: {str(e)}")
        import traceback
        traceback.print_exc()
        return None, 0, 0


def merge_embeddings_with_labels(embeddings_df, enzyme_df, folder_name):
    """Merge embedding rows with labels using UniProt_ID == Entry."""
    print(f"  Merging embeddings with labels for {folder_name}...")

    try:
        embeddings_df["UniProt_ID"] = embeddings_df["UniProt_ID"].astype(str).str.strip()
        enzyme_df["Entry"] = enzyme_df["Entry"].astype(str).str.strip()

        id_to_label = dict(zip(enzyme_df["Entry"], enzyme_df["Enzyme_Classification"]))
        id_to_ec_class = dict(zip(enzyme_df["Entry"], enzyme_df["EC_Class"]))

        embeddings_df["Enzyme_Classification"] = embeddings_df["UniProt_ID"].map(id_to_label)
        embeddings_df["EC_Class"] = embeddings_df["UniProt_ID"].map(id_to_ec_class)

        total_genes = int(len(embeddings_df))
        matched_genes = int(embeddings_df["Enzyme_Classification"].notna().sum())
        missing_genes = total_genes - matched_genes

        print(f"    Matching results: {matched_genes}/{total_genes} proteins matched with TSV labels")

        if missing_genes > 0:
            unmatched = embeddings_df.loc[
                embeddings_df["Enzyme_Classification"].isna(), "UniProt_ID"
            ].head(10).tolist()
            print(f"    WARNING: {missing_genes} proteins without TSV labels")
            print(f"    Sample unmatched proteins: {unmatched}")

        embeddings_df["Enzyme_Classification"] = embeddings_df["Enzyme_Classification"].fillna("Unknown")
        embeddings_df["EC_Class"] = embeddings_df["EC_Class"].fillna(0).astype(int)
        embeddings_df["Data_Source"] = folder_name

        return embeddings_df, total_genes, matched_genes, missing_genes

    except Exception as e:
        print(f"  ERROR merging data for {folder_name}: {str(e)}")
        import traceback
        traceback.print_exc()
        return None, 0, 0, 0


def make_binary_dataset(df, output_path, keep_metadata=False):
    """
    Convert Enzyme_Classification text labels into binary Label.

    Non-enzyme -> 0
    Enzyme     -> 1

    If keep_metadata=False:
        save only Embedding_* columns + Label.

    If keep_metadata=True:
        also keep UniProt_ID, EC_Class, Data_Source, Split.
    """
    df = df[df["Enzyme_Classification"].isin(["Enzyme", "Non-enzyme"])].copy()

    df["Label"] = df["Enzyme_Classification"].map({
        "Non-enzyme": 0,
        "Enzyme": 1,
    }).astype(int)

    embedding_cols = [c for c in df.columns if c.startswith("Embedding_")]

    if keep_metadata:
        metadata_cols = [c for c in ["UniProt_ID", "EC_Class", "Data_Source", "Split"] if c in df.columns]
        out_df = df[metadata_cols + embedding_cols + ["Label"]].copy()
    else:
        out_df = df[embedding_cols + ["Label"]].copy()

    out_df.to_csv(output_path, index=False)
    return out_df


# =============================================================================
# 3. Main Pipeline
# =============================================================================

def main():
    print("=" * 80)
    print("HOMO / MOUSE / RAT UNIPROT DATA PROCESSOR")
    print("=" * 80)
    print(f"Input directory:  {base_data_dir}")
    print(f"Output directory: {output_base_dir}")
    print(f"Training folders: {TRAIN_FOLDERS}")
    print(f"External test:    {TEST_FOLDERS}")
    print("=" * 80)

    if not os.path.exists(base_data_dir):
        raise FileNotFoundError(f"Input directory not found: {base_data_dir}")

    available_folders = [
        f for f in os.listdir(base_data_dir)
        if os.path.isdir(os.path.join(base_data_dir, f))
    ]

    missing_expected = [f for f in EXPECTED_FOLDERS if f not in available_folders]
    if missing_expected:
        print(f"WARNING: Expected folders not found: {missing_expected}")
        print(f"Available folders: {available_folders}")

    # Only process expected folders that exist
    folders_to_process = [f for f in EXPECTED_FOLDERS if f in available_folders]

    if not folders_to_process:
        raise RuntimeError("No expected folders found to process.")

    statistics = {
        "Folder": [],
        "Split": [],
        "HDF5_Proteins": [],
        "TSV_Entries": [],
        "Enzymes_in_TSV": [],
        "Non_Enzymes_in_TSV": [],
        "Matched_Proteins": [],
        "Missing_Labels": [],
        "Final_Labeled_Proteins": [],
        "Final_Enzymes": [],
        "Final_Non_Enzymes": [],
        "Embedding_Dim": [],
    }

    all_labeled_data = []

    for folder_name in folders_to_process:
        print("\n" + "=" * 80)
        print(f"Processing folder: {folder_name}")
        print("=" * 80)

        folder_path = os.path.join(base_data_dir, folder_name)

        split_name = "train" if folder_name in TRAIN_FOLDERS else "external_test"

        hdf5_files, tsv_files = find_files(folder_path, folder_name)

        if not hdf5_files:
            print(f"  ❌ No HDF5 file found in {folder_name}. Skipping.")
            continue

        if not tsv_files:
            print(f"  ❌ No TSV file found in {folder_name}. Skipping.")
            continue

        hdf5_path = hdf5_files[0]
        tsv_path = tsv_files[0]

        print(f"  Using HDF5: {os.path.basename(hdf5_path)}")
        print(f"  Using TSV:  {os.path.basename(tsv_path)}")

        uniprot_ids, embeddings, hdf5_count = process_hdf5_embeddings(hdf5_path, folder_name)
        if uniprot_ids is None:
            continue

        embedding_dim = int(embeddings.shape[1])

        folder_output_dir = ensure_dir(os.path.join(processed_dir, folder_name))

        np.save(os.path.join(folder_output_dir, "uniprot_ids.npy"), uniprot_ids)
        np.save(os.path.join(folder_output_dir, "embeddings.npy"), embeddings)

        embeddings_df = pd.DataFrame(
            embeddings,
            columns=[f"Embedding_{i}" for i in range(embedding_dim)]
        )
        embeddings_df.insert(0, "UniProt_ID", uniprot_ids)

        embeddings_csv_path = os.path.join(folder_output_dir, "embeddings.csv")
        embeddings_df.to_csv(embeddings_csv_path, index=False)
        print(f"  Saved embeddings CSV: {embeddings_csv_path}")

        enzyme_df, enzyme_count, non_enzyme_count = classify_enzymes_from_tsv(tsv_path, folder_name)
        if enzyme_df is None:
            continue

        merged_df, total_genes, matched_genes, missing_genes = merge_embeddings_with_labels(
            embeddings_df, enzyme_df, folder_name
        )
        if merged_df is None:
            continue

        merged_df["Split"] = split_name

        # Save full per-folder labeled embeddings, including Unknown rows for audit
        full_labeled_path = os.path.join(folder_output_dir, "labeled_embeddings_with_unknown.csv")
        merged_df.to_csv(full_labeled_path, index=False)

        # Save clean per-folder labeled embeddings, excluding Unknown rows
        clean_labeled_df = merged_df[merged_df["Enzyme_Classification"] != "Unknown"].copy()
        clean_labeled_path = os.path.join(folder_output_dir, "labeled_embeddings_clean.csv")
        clean_labeled_df.to_csv(clean_labeled_path, index=False)

        final_enzymes = int((clean_labeled_df["Enzyme_Classification"] == "Enzyme").sum())
        final_non_enzymes = int((clean_labeled_df["Enzyme_Classification"] == "Non-enzyme").sum())

        print(f"  Saved full labeled file:  {full_labeled_path}")
        print(f"  Saved clean labeled file: {clean_labeled_path}")
        print(f"  Final clean labeled proteins: {len(clean_labeled_df)}")
        print(f"    Enzymes:     {final_enzymes}")
        print(f"    Non-enzymes: {final_non_enzymes}")

        all_labeled_data.append(clean_labeled_df)

        statistics["Folder"].append(folder_name)
        statistics["Split"].append(split_name)
        statistics["HDF5_Proteins"].append(hdf5_count)
        statistics["TSV_Entries"].append(len(enzyme_df))
        statistics["Enzymes_in_TSV"].append(enzyme_count)
        statistics["Non_Enzymes_in_TSV"].append(non_enzyme_count)
        statistics["Matched_Proteins"].append(matched_genes)
        statistics["Missing_Labels"].append(missing_genes)
        statistics["Final_Labeled_Proteins"].append(len(clean_labeled_df))
        statistics["Final_Enzymes"].append(final_enzymes)
        statistics["Final_Non_Enzymes"].append(final_non_enzymes)
        statistics["Embedding_Dim"].append(embedding_dim)

    if not all_labeled_data:
        print("\n❌ No data was successfully processed.")
        return

    print("\n" + "=" * 80)
    print("COMBINING CLEAN LABELED DATA")
    print("=" * 80)

    combined_df = pd.concat(all_labeled_data, ignore_index=True)

    # Verify all embedding dimensions are the same
    embedding_cols = [c for c in combined_df.columns if c.startswith("Embedding_")]
    print(f"Detected embedding columns: {len(embedding_cols)}")

    # Combined full clean dataset with metadata
    combined_full_path = os.path.join(combined_dir, "all_homo_mouse_rat_labeled_combined.csv")
    combined_df.to_csv(combined_full_path, index=False)

    # Species-level train/test split
    train_full_df = combined_df[combined_df["Data_Source"].isin(TRAIN_FOLDERS)].copy()
    test_full_df = combined_df[combined_df["Data_Source"].isin(TEST_FOLDERS)].copy()

    train_full_path = os.path.join(combined_dir, "homo_mouse_train_full.csv")
    test_full_path = os.path.join(combined_dir, "rat_external_test_full.csv")

    train_full_df.to_csv(train_full_path, index=False)
    test_full_df.to_csv(test_full_path, index=False)

    # Binary ML files: only Embedding_* + Label
    train_binary_path = os.path.join(combined_dir, "homo_mouse_train_binary.csv")
    test_binary_path = os.path.join(combined_dir, "rat_external_test_binary.csv")

    train_binary_df = make_binary_dataset(train_full_df, train_binary_path, keep_metadata=False)
    test_binary_df = make_binary_dataset(test_full_df, test_binary_path, keep_metadata=False)

    # Optional combined binary file with metadata and Split column
    combined_binary_with_split_path = os.path.join(combined_dir, "homo_mouse_rat_binary_combined_with_split.csv")
    combined_binary_with_split_df = make_binary_dataset(
        combined_df,
        combined_binary_with_split_path,
        keep_metadata=True
    )

    # Save statistics
    stats_df = pd.DataFrame(statistics)
    stats_path = os.path.join(stats_dir, "processing_statistics.csv")
    stats_df.to_csv(stats_path, index=False)

    # Split summary
    def class_summary(df, name):
        label_counts = df["Enzyme_Classification"].value_counts().to_dict()
        return {
            "Split_Name": name,
            "Rows": int(len(df)),
            "Enzymes": int(label_counts.get("Enzyme", 0)),
            "Non_Enzymes": int(label_counts.get("Non-enzyme", 0)),
            "Species": ", ".join(sorted(df["Data_Source"].unique().tolist())) if len(df) else "",
        }

    split_summary_df = pd.DataFrame([
        class_summary(train_full_df, "Train_CV_Homo_Sapiens_Mouse"),
        class_summary(test_full_df, "External_Test_rat"),
    ])
    split_summary_path = os.path.join(stats_dir, "species_split_summary.csv")
    split_summary_df.to_csv(split_summary_path, index=False)

    # Save config for reproducibility
    config_path = os.path.join(output_base_dir, "processing_config.json")
    save_json({
        "base_data_dir": base_data_dir,
        "output_base_dir": output_base_dir,
        "train_folders": TRAIN_FOLDERS,
        "test_folders": TEST_FOLDERS,
        "label_rule": "EC number present -> Enzyme (1); EC number missing -> Non-enzyme (0)",
        "unknown_rule": "HDF5 proteins not found in TSV are marked Unknown and excluded from final ML datasets",
        "outputs": {
            "combined_clean_labeled": combined_full_path,
            "train_full": train_full_path,
            "test_full": test_full_path,
            "train_binary": train_binary_path,
            "test_binary": test_binary_path,
            "combined_binary_with_split": combined_binary_with_split_path,
            "statistics": stats_path,
            "split_summary": split_summary_path,
        },
    }, config_path)

    print("\n" + "=" * 80)
    print("FINAL OUTPUTS")
    print("=" * 80)
    print(f"Combined clean labeled dataset: {combined_full_path}")
    print(f"Train full dataset:            {train_full_path}")
    print(f"Rat external test full:        {test_full_path}")
    print(f"Train binary dataset:          {train_binary_path}")
    print(f"Rat external test binary:      {test_binary_path}")
    print(f"Combined binary with split:    {combined_binary_with_split_path}")
    print(f"Processing statistics:         {stats_path}")
    print(f"Species split summary:         {split_summary_path}")
    print(f"Config file:                   {config_path}")

    print("\n" + "=" * 80)
    print("SPLIT SUMMARY")
    print("=" * 80)
    print(split_summary_df.to_string(index=False))

    print("\n" + "=" * 80)
    print("IMPORTANT FOR PAPER 4 MODEL CODE")
    print("=" * 80)
    print("Use these paths in your external-species Paper 4 training script:")
    print(f'DATA_PATH_TRAIN = r"{train_binary_path}"')
    print(f'DATA_PATH_TEST  = r"{test_binary_path}"')
    print("=" * 80)
    print("Processing complete.")


if __name__ == "__main__":
    main()
