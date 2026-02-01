import json
import os

def check_paths():
    # Define dataset path
    dataset_path = '/home/x_jiage/jiage/GUI-Odyssey/data/test_anno/high_random_split.json'
    data_root = '/home/x_jiage/jiage/GUI-Odyssey'
    
    print(f"Checking dataset: {dataset_path}")
    
    if not os.path.exists(dataset_path):
        print(f"Error: Dataset file not found at {dataset_path}")
        return

    with open(dataset_path, 'r') as f:
        data = json.load(f)
        
    print(f"Total samples: {len(data)}")
    
    # Check first 5 samples
    for i, item in enumerate(data[:5]):
        print(f"\nSample {i}:")
        original_path = item['image']
        print(f"  Original path: {original_path}")
        
        # Test original path
        if os.path.exists(original_path):
            print("  [OK] Original path exists")
        else:
            print("  [FAIL] Original path does not exist")
            
            # Test fix logic
            if 'GUI-Odyssey' in original_path:
                relative_part = original_path.split('GUI-Odyssey/')[-1]
                new_path = os.path.join(data_root, relative_part)
                print(f"  Trying fix path: {new_path}")
                
                if os.path.exists(new_path):
                    print("  [SUCCESS] Fixed path exists")
                else:
                    print("  [FAIL] Fixed path does not exist")
                    
                    # Try simple filename match
                    filename = os.path.basename(original_path)
                    simple_path = os.path.join(data_root, 'data', 'screenshots', filename)
                    print(f"  Trying simple path: {simple_path}")
                    if os.path.exists(simple_path):
                        print("  [SUCCESS] Simple path exists")
                    else:
                        print("  [FAIL] Simple path does not exist")

if __name__ == "__main__":
    check_paths()
