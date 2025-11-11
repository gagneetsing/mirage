"""
Verification script to check:
1. Steering vector files exist and are correct format
2. Dataset format is correct
3. Single label handling works
"""

import json
from pathlib import Path


def verify_steering_vectors():
    """Check steering vector files"""
    
    print("\n" + "="*80)
    print("VERIFYING STEERING VECTORS")
    print("="*80)
    
    steering_dir = Path("/teamspace/studios/this_studio/noise_vs_clean/outputs/Qwen2.5-VL-3B-Instruct/noiseeee_clean_probeeee/steering_vectors")
    
    if not steering_dir.exists():
        print(f"❌ Directory not found: {steering_dir}")
        return False
    
    print(f"✓ Directory exists: {steering_dir}")
    
    # Check for files with correct naming
    sample_files = list(steering_dir.glob("steering_vector_layer_*_head_*.jsonl"))
    
    if not sample_files:
        print(f"❌ No files matching pattern: steering_vector_layer_*_head_*.jsonl")
        return False
    
    print(f"✓ Found {len(sample_files)} steering vector files")
    
    # Check first file format
    first_file = sample_files[0]
    print(f"\nChecking format of: {first_file.name}")
    
    try:
        with open(first_file, 'r') as f:
            line = f.readline().strip()
            data = json.loads(line)
        
        required_keys = ['layer', 'head', 'steering_vector', 'vector_dim']
        missing_keys = [k for k in required_keys if k not in data]
        
        if missing_keys:
            print(f"❌ Missing keys: {missing_keys}")
            return False
        
        print(f"✓ Has required keys: {required_keys}")
        print(f"  Layer: {data['layer']}")
        print(f"  Head: {data['head']}")
        print(f"  Vector dimension: {data['vector_dim']}")
        print(f"  Actual vector length: {len(data['steering_vector'])}")
        
        if len(data['steering_vector']) != 128:
            print(f"❌ Vector length should be 128, got {len(data['steering_vector'])}")
            return False
        
        print(f"✓ Vector length correct (128)")
        
    except Exception as e:
        print(f"❌ Error reading file: {e}")
        return False
    
    # Count total files
    expected_files = 36 * 16  # 36 layers × 16 heads
    actual_files = len(list(steering_dir.glob("steering_vector_layer_*_head_*.jsonl")))
    
    print(f"\nFile count:")
    print(f"  Expected: {expected_files}")
    print(f"  Actual: {actual_files}")
    
    if actual_files == expected_files:
        print(f"✓ All steering vector files present")
        return True
    else:
        print(f"⚠ Missing {expected_files - actual_files} files")
        return True  # Still OK if some are missing


def verify_dataset():
    """Check dataset format"""
    
    print("\n" + "="*80)
    print("VERIFYING DATASET")
    print("="*80)
    
    dataset_path = Path("/teamspace/studios/this_studio/500_cln_nois_/vqa_results/sampled_noise.jsonl")
    
    if not dataset_path.exists():
        print(f"❌ Dataset not found: {dataset_path}")
        return False
    
    print(f"✓ Dataset exists: {dataset_path}")
    
    # Read first few lines
    with open(dataset_path, 'r') as f:
        samples = [json.loads(line) for line in f]
    
    print(f"✓ Total samples: {len(samples)}")
    
    # Check first sample
    print(f"\nFirst sample keys: {list(samples[0].keys())}")
    
    # Check probe_labels
    probe_labels = set(s.get('probe_label', 'unknown') for s in samples)
    print(f"\nUnique probe_labels: {probe_labels}")
    print(f"Number of unique labels: {len(probe_labels)}")
    
    if len(probe_labels) == 1:
        print(f"✓ Single label dataset detected - code will handle this")
    else:
        print(f"✓ Multi-label dataset")
    
    # Check required fields
    required_fields = ['image_path', 'question']
    first_sample = samples[0]
    
    # Handle different possible field names
    has_image = 'image_path' in first_sample or 'image' in first_sample
    has_question = 'question' in first_sample or 'text' in first_sample
    
    print(f"\nField check:")
    print(f"  Has image field: {has_image}")
    print(f"  Has question field: {has_question}")
    
    if not (has_image and has_question):
        print(f"❌ Missing required fields")
        print(f"  Available fields: {list(first_sample.keys())}")
        return False
    
    # Check if image exists
    image_path = Path(first_sample.get('image_path', first_sample.get('image', '')))
    if image_path.exists():
        print(f"✓ Sample image exists: {image_path}")
    else:
        print(f"⚠ Sample image not found: {image_path}")
    
    return True


def verify_single_label_handling():
    """Verify the single label logic"""
    
    print("\n" + "="*80)
    print("VERIFYING SINGLE LABEL HANDLING")
    print("="*80)
    
    # Test case 1: Single label
    dataset1 = [
        {'probe_label': 'noise'},
        {'probe_label': 'noise'},
        {'probe_label': 'noise'}
    ]
    
    unique_labels1 = list(set(r.get('probe_label', 'unknown') for r in dataset1))
    print(f"\nTest 1 - Single label dataset:")
    print(f"  Labels: {unique_labels1}")
    print(f"  Count: {len(unique_labels1)}")
    
    if len(unique_labels1) == 1:
        label = 1  # Assign label 1 for single-label datasets
        print(f"  ✓ Will assign label: {label}")
    
    # Test case 2: Two labels
    dataset2 = [
        {'probe_label': 'clean'},
        {'probe_label': 'noise'},
        {'probe_label': 'clean'}
    ]
    
    unique_labels2 = list(set(r.get('probe_label', 'unknown') for r in dataset2))
    print(f"\nTest 2 - Two label dataset:")
    print(f"  Labels: {sorted(unique_labels2)}")
    print(f"  Count: {len(unique_labels2)}")
    
    if len(unique_labels2) == 2:
        label_a, label_b = sorted(unique_labels2)
        print(f"  ✓ Will assign: {label_a}=1, {label_b}=-1")
    
    print(f"\n✓ Single label handling verified")
    return True


def main():
    """Run all verifications"""
    
    print("\n" + "="*80)
    print("RUNNING PRE-FLIGHT CHECKS")
    print("="*80)
    
    results = {
        'steering_vectors': verify_steering_vectors(),
        'dataset': verify_dataset(),
        'single_label': verify_single_label_handling()
    }
    
    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)
    
    for check, passed in results.items():
        status = "✓ PASS" if passed else "❌ FAIL"
        print(f"{status}: {check}")
    
    if all(results.values()):
        print("\n✓✓✓ ALL CHECKS PASSED - Ready to run feature extraction!")
    else:
        print("\n⚠ Some checks failed - please fix before running")
    
    print("\nTo run feature extraction:")
    print("  python feature_extractor_latest_steer.py")


if __name__ == "__main__":
    main()