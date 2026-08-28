import os
import sys
import subprocess
import argparse
from glob import glob

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def get_tfrecord_dirs(base_dir):
    """Find all dataset directories containing tfrecord files."""
    tfrecord_dirs = []
    
    # Iterate through all datasets in the base directory
    for dataset_name in os.listdir(base_dir):
        dataset_path = os.path.join(base_dir, dataset_name)
        if not os.path.isdir(dataset_path):
            continue
            
        # Typically the structure is datasetOEX/<dataset_name>/<version>/...
        # Look for version directories (like 0.1.0)
        for version_dir in os.listdir(dataset_path):
            version_path = os.path.join(dataset_path, version_dir)
            if not os.path.isdir(version_path):
                continue
                
            # Check if this directory has tfrecord files
            tfrecords = glob(os.path.join(version_path, "*.tfrecord*"))
            if len(tfrecords) > 0:
                tfrecord_dirs.append({
                    'name': dataset_name,
                    'path': version_path
                })
                
    return tfrecord_dirs

def main():
    parser = argparse.ArgumentParser(description="Batch process OXE datasets")
    parser.add_argument("--base_dir", type=str, required=True, help="Base directory of OXE TFDS/RLDS datasets")
    parser.add_argument("--out_base_dir", type=str, default=os.path.join(REPO_ROOT, "assets", "h5_data"), help="Base output directory")
    parser.add_argument("--max_episodes_per_dataset", type=int, default=10, help="Max episodes to process per dataset")
    parser.add_argument("--max_frames", type=int, default=None, help="Maximum frames per episode after TFRecord decoding")
    parser.add_argument("--specific_datasets", type=str, nargs='+', help="Process only specific datasets (space separated)")
    parser.add_argument("--python_exec", type=str, default=sys.executable, help="Python executable used to run process_oxe.py")
    parser.add_argument("--split", type=str, default="train", choices=["train", "test", "val", "validation", "all"], help="TFRecord split to process")
    parser.add_argument("--max_tfrecord_files", type=int, default=None, help="Limit shards per dataset")
    parser.add_argument("--target_size", type=int, default=224, help="Square image size forwarded to process_oxe.py")
    parser.add_argument("--skip_existing", action="store_true", help="Skip episode files that already exist")
    parser.add_argument("--dry_run_schema", action="store_true", help="Print first-episode schema per dataset without Pi3/SigLIP extraction")
    args = parser.parse_args()
    
    datasets = get_tfrecord_dirs(args.base_dir)
    
    if args.specific_datasets:
        datasets = [d for d in datasets if d['name'] in args.specific_datasets]
    if not datasets:
        raise RuntimeError(
            f"No TFRecord datasets found under {args.base_dir!r}. "
            "Check the OXE/OEX directory layout, split, and dataset filter."
        )
        
    print(f"Found {len(datasets)} datasets to process.")
    
    process_script = os.path.join(REPO_ROOT, "data_pipeline", "process_oxe.py")
    
    failures = []
    for i, dataset in enumerate(datasets):
        print(f"\n[{i+1}/{len(datasets)}] Processing dataset: {dataset['name']}")
        print(f"Path: {dataset['path']}")
        
        # Create dataset-specific output directory
        out_dir = os.path.join(args.out_base_dir, dataset['name'])
        os.makedirs(out_dir, exist_ok=True)
        
        # Build command
        cmd = [
            args.python_exec,
            process_script,
            "--raw_dir", dataset['path'],
            "--out_dir", out_dir,
            "--max_episodes", str(args.max_episodes_per_dataset),
            "--split", args.split,
        ]
        if args.max_tfrecord_files is not None:
            cmd.extend(["--max_tfrecord_files", str(args.max_tfrecord_files)])
        if args.max_frames is not None:
            cmd.extend(["--max_frames", str(args.max_frames)])
        cmd.extend(["--target_size", str(args.target_size)])
        if args.skip_existing:
            cmd.append("--skip_existing")
        if args.dry_run_schema:
            cmd.append("--dry_run_schema")
        
        print(f"Running command: {' '.join(cmd)}")
        
        # Run process_oxe.py for this dataset
        try:
            # We use subprocess.run to execute the script
            result = subprocess.run(cmd, check=True)
            print(f"Successfully processed {dataset['name']}")
        except subprocess.CalledProcessError as e:
            print(f"Error processing {dataset['name']}: {e}")
            print("Continuing to next dataset...")
            failures.append(dataset['name'])

    if failures:
        print("\nFailed datasets:")
        for name in failures:
            print(f"  - {name}")
        raise SystemExit(1)

if __name__ == "__main__":
    main()
