import json
from pathlib import Path
from collections import defaultdict, Counter

def verify_dataset(dataset_path):
    """Verify dataset structure and image paths"""
    print("="*80)
    print("DATASET VERIFICATION")
    print("="*80)
    
    # Load data
    print(f"\nLoading dataset from: {dataset_path}")
    data = []
    with open(dataset_path, 'r') as f:
        for line_num, line in enumerate(f, 1):
            if line.strip():
                try:
                    data.append(json.loads(line))
                except json.JSONDecodeError as e:
                    print(f"ERROR on line {line_num}: {e}")
    
    print(f"✓ Loaded {len(data)} records")
    
    # Basic statistics
    print("\n" + "-"*80)
    print("BASIC STATISTICS")
    print("-"*80)
    
    probe_labels = Counter([d['probe_label'] for d in data])
    print(f"Probe labels: {dict(probe_labels)}")
    
    table_ids = set([d['table_id'] for d in data])
    print(f"Unique tables: {len(table_ids)}")
    
    # Check pairing
    print("\n" + "-"*80)
    print("PAIRING ANALYSIS")
    print("-"*80)
    
    pairs = defaultdict(lambda: {'clean': 0, 'noise': 0})
    
    for item in data:
        question_id = item['question_id']
        
        # Extract base ID
        if question_id.endswith('_clean'):
            base_id = question_id[:-6]
        elif question_id.endswith('_noise'):
            base_id = question_id[:-6]
        else:
            print(f"WARNING: Unknown format: {question_id}")
            continue
        
        pairs[base_id][item['probe_label']] += 1
    
    # Count complete pairs
    complete_pairs = [k for k, v in pairs.items() if v['clean'] == 1 and v['noise'] == 1]
    incomplete_pairs = [k for k, v in pairs.items() if v['clean'] != 1 or v['noise'] != 1]
    
    print(f"Total base questions: {len(pairs)}")
    print(f"Complete pairs (1 clean + 1 noise): {len(complete_pairs)}")
    print(f"Incomplete pairs: {len(incomplete_pairs)}")
    
    if incomplete_pairs:
        print(f"\nFirst 5 incomplete pairs:")
        for base_id in incomplete_pairs[:5]:
            print(f"  {base_id}: {dict(pairs[base_id])}")
    
    # Check image paths
    print("\n" + "-"*80)
    print("IMAGE PATH VERIFICATION")
    print("-"*80)
    
    missing_images = []
    existing_images = 0
    
    print("Checking first 100 image paths...")
    for item in data[:100]:
        image_path = Path(item['image_path'])
        if image_path.exists():
            existing_images += 1
        else:
            missing_images.append(str(image_path))
    
    print(f"Existing images (from first 100): {existing_images}/100")
    print(f"Missing images (from first 100): {len(missing_images)}/100")
    
    if missing_images:
        print(f"\nFirst 3 missing image paths:")
        for path in missing_images[:3]:
            print(f"  {path}")
    
    # Sample records
    print("\n" + "-"*80)
    print("SAMPLE RECORDS")
    print("-"*80)
    
    print("\nClean sample:")
    clean_sample = next((d for d in data if d['probe_label'] == 'clean'), None)
    if clean_sample:
        print(json.dumps(clean_sample, indent=2))
    
    print("\nNoise sample:")
    noise_sample = next((d for d in data if d['probe_label'] == 'noise'), None)
    if noise_sample:
        print(json.dumps(noise_sample, indent=2))
    
    # Dataset breakdown
    print("\n" + "-"*80)
    print("DATASET BREAKDOWN")
    print("-"*80)
    
    datasets = Counter([d['table_id'].split('_')[0] for d in data])
    print("Questions by dataset type:")
    for dataset, count in datasets.most_common():
        print(f"  {dataset}: {count} questions")
    
    # Recommendations
    print("\n" + "="*80)
    print("RECOMMENDATIONS")
    print("="*80)
    
    if len(complete_pairs) >= 500:
        print(f"✓ You have {len(complete_pairs)} complete pairs - sufficient for 500 samples!")
    else:
        print(f"⚠ WARNING: Only {len(complete_pairs)} complete pairs - cannot sample 500")
        print(f"  Adjust N_SAMPLES to {len(complete_pairs)} or less")
    
    if len(missing_images) > 0:
        print(f"⚠ WARNING: Some images are missing")
        print(f"  Check image paths in your dataset")
        print(f"  Current base path seems to be: /teamspace/studios/this_studio/noise_vs_clean/images/")
    else:
        print(f"✓ Image paths look good!")
    
    print("\n" + "="*80)
    print("VERIFICATION COMPLETE")
    print("="*80)
    
    return {
        'total_records': len(data),
        'complete_pairs': len(complete_pairs),
        'incomplete_pairs': len(incomplete_pairs),
        'missing_images': len(missing_images),
        'can_sample_500': len(complete_pairs) >= 500,
    }


if __name__ == "__main__":
    # UPDATE THIS PATH
    DATASET_PATH = "/teamspace/studios/this_studio/noise_vs_clean/noise_clean_pairing_probe.jsonl"
    
    print("\n")
    print("*" * 80)
    print("VQA DATA VERIFICATION TOOL")
    print("*" * 80)
    print()
    
    if not Path(DATASET_PATH).exists():
        print(f"ERROR: Dataset file not found at: {DATASET_PATH}")
        print("\nPlease update DATASET_PATH in the script to point to your JSONL file")
        print("Example: DATASET_PATH = '/path/to/your/dataset.jsonl'")
    else:
        stats = verify_dataset(DATASET_PATH)
        
        # Save stats
        with open('dataset_verification.json', 'w') as f:
            json.dump(stats, f, indent=2)
        print("\n✓ Verification stats saved to: dataset_verification.json")