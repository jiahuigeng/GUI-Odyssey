
import os
import json
import shutil
from tqdm import tqdm

# Define dataset collections
ds_collections = {
    'high_app_split': {'test': '../data/test_anno/high_app_split.json'},
    'high_device_split': {'test': '../data/test_anno/high_device_split.json'},
    'high_random_split': {'test': '../data/test_anno/high_random_split.json'},
    'high_task_split': {'test': '../data/test_anno/high_task_split.json'},
    'low_app_split': {'test': '../data/test_anno/low_app_split.json'},
    'low_device_split': {'test': '../data/test_anno/low_device_split.json'},
    'low_random_split': {'test': '../data/test_anno/low_random_split.json'},
    'low_task_split': {'test': '../data/test_anno/low_task_split.json'},
}

DATA_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SUBSET_DIR = os.path.join(DATA_DIR, 'data', 'screenshots_subset')
os.makedirs(SUBSET_DIR, exist_ok=True)

def resolve_path(path):
    # Logic from evaluate_GUIOdyssey_api.py
    if os.path.exists(path):
        return path
        
    if 'GUI-Odyssey' in path:
        relative_part = path.split('GUI-Odyssey/')[-1]
        new_path = os.path.join(DATA_DIR, relative_part)
        if os.path.exists(new_path):
            return new_path
        
        # Try finding in data/screenshots/screenshots/filename
        filename = os.path.basename(path)
        nested_path = os.path.join(DATA_DIR, 'data', 'screenshots', 'screenshots', filename)
        if os.path.exists(nested_path):
            return nested_path
            
        # Try finding in data/screenshots/filename
        simple_path = os.path.join(DATA_DIR, 'data', 'screenshots', filename)
        if os.path.exists(simple_path):
            return simple_path
            
    return None

def copy_image(img_path):
    if not img_path:
        return
        
    resolved_path = resolve_path(img_path)
    if resolved_path:
        filename = os.path.basename(resolved_path)
        dest_path = os.path.join(SUBSET_DIR, filename)
        if not os.path.exists(dest_path):
            try:
                shutil.copy2(resolved_path, dest_path)
            except Exception as e:
                print(f"Error copying {resolved_path}: {e}")
    else:
        # print(f"Could not resolve path: {img_path}")
        pass

def main():
    print(f"Creating subset in {SUBSET_DIR}")
    
    for dataset_name, info in ds_collections.items():
        print(f"Processing {dataset_name}...")
        
        # Resolve dataset path
        datapath = info['test']
        clean_path = datapath.replace('../', '')
        abs_datapath = os.path.join(DATA_DIR, clean_path)
        
        if not os.path.exists(abs_datapath):
            print(f"Dataset file not found: {abs_datapath}")
            continue
            
        with open(abs_datapath, 'r') as f:
            data = json.load(f)
            
        # Limit to 200
        subset = data[:200]
        
        for item in tqdm(subset):
            # Copy main image
            copy_image(item.get('img_path'))
            
            # Copy history images
            history = item.get('history', [])
            for hist_item in history:
                if isinstance(hist_item, str):
                    copy_image(hist_item)
                elif isinstance(hist_item, list) and len(hist_item) > 0:
                     # Some formats might be [path, action]
                     copy_image(hist_item[0])

if __name__ == '__main__':
    main()
