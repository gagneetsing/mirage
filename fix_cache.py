#!/usr/bin/env python3
"""
Script to clear corrupted model cache and re-download
"""
import os
import shutil
from pathlib import Path

def clear_model_cache(model_name="Qwen/Qwen2.5-VL-3B-Instruct"):
    """Clear the Hugging Face cache for a specific model"""
    
    # Find Hugging Face cache directory
    cache_dir = Path.home() / ".cache" / "huggingface" / "hub"
    
    # Convert model name to cache format
    # Qwen/Qwen2.5-VL-3B-Instruct -> models--Qwen--Qwen2.5-VL-3B-Instruct
    cache_model_name = "models--" + model_name.replace("/", "--")
    
    model_cache_path = cache_dir / cache_model_name
    
    print(f"Looking for cached model at: {model_cache_path}")
    
    if model_cache_path.exists():
        print(f"Found cached model. Size: {get_dir_size(model_cache_path) / (1024**3):.2f} GB")
        response = input("Delete cached model? (y/n): ")
        
        if response.lower() == 'y':
            print("Deleting cached model...")
            try:
                shutil.rmtree(model_cache_path)
                print("✓ Cache cleared successfully!")
                return True
            except Exception as e:
                print(f"✗ Error deleting cache: {e}")
                return False
        else:
            print("Cache not deleted.")
            return False
    else:
        print("No cached model found.")
        return False


def get_dir_size(path):
    """Calculate total size of directory"""
    total = 0
    for entry in Path(path).rglob('*'):
        if entry.is_file():
            total += entry.stat().st_size
    return total


def check_disk_space():
    """Check available disk space"""
    import shutil
    total, used, free = shutil.disk_usage("/")
    
    print(f"\nDisk Space:")
    print(f"  Total: {total / (1024**3):.2f} GB")
    print(f"  Used:  {used / (1024**3):.2f} GB")
    print(f"  Free:  {free / (1024**3):.2f} GB")
    
    # Model is ~6-7 GB, recommend at least 15 GB free
    if free / (1024**3) < 15:
        print(f"⚠️  WARNING: Low disk space! Recommend at least 15 GB free.")
        return False
    else:
        print("✓ Sufficient disk space available")
        return True


def main():
    print("="*60)
    print("MODEL CACHE CLEANUP UTILITY")
    print("="*60)
    
    # Check disk space first
    check_disk_space()
    
    print("\n" + "="*60)
    
    # Clear cache
    cleared = clear_model_cache()
    
    if cleared:
        print("\n" + "="*60)
        print("Next steps:")
        print("1. Run your script again: python vqa_clean_noise.py")
        print("2. The model will be re-downloaded (this may take a few minutes)")
        print("="*60)


if __name__ == "__main__":
    main()