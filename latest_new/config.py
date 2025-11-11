"""
Configuration file for feature extraction
Save this as: config.py
"""

from pathlib import Path

# ============================================================================
# MODEL CONFIGURATION
# ============================================================================

# Choose your model (uncomment the one you want to use)

# Option 1: LLaVA Model
# MODEL_ID = "llava-hf/llava-1.5-7b-hf"
# NUM_LAYERS = 32
# NUM_HEADS = 32
# HEAD_DIM = 128  # 4096 / 32

# Option 2: Qwen2.5-VL-7B Model (CURRENTLY ACTIVE)
MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
NUM_LAYERS = 36
NUM_HEADS = 16
HEAD_DIM = 128

# Device and precision
DEVICE = "cuda" 
TORCH_DTYPE = "float16"

# ============================================================================
# DATASET CONFIGURATION
# ============================================================================

# Path to your newly generated JSONL file (with clean/noise pairs)
# This file should have: table_id, question_id, question, answer, probe_label, image_path
DATASET_JSON_PATH = "/teamspace/studios/this_studio/500_cln_nois_/vqa_results/sampled_noise.jsonl"

# This is kept for compatibility but NOT USED anymore
# (because image_path is now in each JSON entry)
IMAGES_BASE_PATH = "/teamspace/studios/this_studio/noise_vs_clean/images"

# Number of samples to process (None = process all samples)
NUM_SAMPLES = None

# ============================================================================
# PROMPT CONFIGURATION
# ============================================================================

# For LLaVA models (if using LLaVA)
PROMPT_TEMPLATE = "<image>\nUSER: {question}\nASSISTANT:"

# For Qwen models, questions are used directly in message format (no template)

# ============================================================================
# TRAINING CONFIGURATION
# ============================================================================

TRAIN_TEST_SPLIT = 0.8  
RANDOM_SEED = 42

# ============================================================================
# PROBE CONFIGURATION
# ============================================================================

TOP_K = 100  

# ============================================================================
# OUTPUT DIRECTORIES
# ============================================================================

# Main output directory
OUTPUT_DIR = Path(f"steering_outputs/{MODEL_ID.split('/')[-1]}/steering_inference/")

# Subdirectories
FEATURES_DIR = OUTPUT_DIR / "attention_outputs"  
PROBE_DIR = OUTPUT_DIR / "probes"
RESULTS_DIR = OUTPUT_DIR / "results"
VISUALIZATION_DIR = OUTPUT_DIR / "visualizations"

# Create all required directories
for directory in [FEATURES_DIR, PROBE_DIR, RESULTS_DIR, VISUALIZATION_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# ============================================================================
# ATTENTION CONFIGURATION
# ============================================================================

# Use masked attention for probe training (only attend to vision tokens)
USE_MASKED_ATTENTION_FOR_PROBES = True

# Use standard attention for shift analysis
USE_STANDARD_ATTENTION_FOR_SHIFTS = True

# ============================================================================
# LOGGING CONFIGURATION
# ============================================================================

VERBOSE = True
LOG_FILE = OUTPUT_DIR / "experiment.log"

print(f"Configuration loaded!")
print(f"Model: {MODEL_ID}")
print(f"Dataset: {DATASET_JSON_PATH}")
print(f"Output: {OUTPUT_DIR}")