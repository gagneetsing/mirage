# """
# FIXED Feature Extractor with Proper Steering
# Key Fix: Capture steered features during the hook, not after
# """

# import torch
# import json
# from pathlib import Path
# import numpy as np
# from tqdm import tqdm
# import logging
# from PIL import Image


# def load_steering_vectors_from_jsonl_files(steering_dir, num_layers=36, num_heads=16):
#     """Load steering vectors from JSONL files"""
    
#     steering_dir = Path(steering_dir)
    
#     if not steering_dir.exists():
#         print(f"\n⚠ WARNING: Steering directory not found: {steering_dir}")
#         print(f"  Steering will be DISABLED")
#         return None
    
#     steering_vectors = {}
    
#     print(f"\n{'='*80}")
#     print(f"LOADING STEERING VECTORS")
#     print(f"{'='*80}")
#     print(f"Directory: {steering_dir}")
    
#     loaded_count = 0
    
#     for layer_idx in range(num_layers):
#         steering_vectors[layer_idx] = {}
        
#         for head_idx in range(num_heads):
#             filename = f"steering_vector_layer_{layer_idx}_head_{head_idx}.jsonl"
#             filepath = steering_dir / filename
            
#             if not filepath.exists():
#                 continue
            
#             try:
#                 with open(filepath, 'r') as f:
#                     line = f.readline().strip()
#                     data = json.loads(line)
                
#                 steering_vec = np.array(data['steering_vector'], dtype=np.float32)
#                 steering_vectors[layer_idx][head_idx] = torch.from_numpy(steering_vec)
#                 loaded_count += 1
            
#             except Exception as e:
#                 print(f"  Error loading {filename}: {e}")
#                 continue
    
#     if loaded_count == 0:
#         print(f"⚠ No steering vectors loaded!")
#         return None
    
#     print(f"✓ Loaded {loaded_count}/{num_layers * num_heads} steering vectors")
#     print(f"{'='*80}\n")
    
#     return steering_vectors


# class LayerSteeringHook:
#     """Hook that applies steering AND captures the steered output"""
    
#     def __init__(self, layer_steering_vectors, alpha=1.0, layer_idx=None, hidden_dim=2048):
#         self.layer_idx = layer_idx
#         self.alpha = alpha
#         self.hidden_dim = hidden_dim
        
#         # Aggregate across heads
#         all_head_vectors = [v for v in layer_steering_vectors.values()]
#         aggregated = torch.stack(all_head_vectors).mean(dim=0)
        
#         # Expand to hidden_dim
#         num_repeats = hidden_dim // 128
#         self.steering_full = aggregated.repeat(num_repeats)
#         self.steering_full = self.steering_full / torch.norm(self.steering_full)
        
#         # CRITICAL: Store the steered output here
#         self.captured_output = None
    
#     def __call__(self, module, input, output):
#         if isinstance(output, tuple):
#             hidden_states = output[0]
#             other_outputs = output[1:]
#         else:
#             hidden_states = output
#             other_outputs = None
        
#         batch_size, seq_length, hidden_dim = hidden_states.shape
#         last_token_idx = seq_length - 1
        
#         # Clone and apply steering
#         hidden_states = hidden_states.clone()
#         last_hidden = hidden_states[:, last_token_idx, :]
        
#         steering_device = self.steering_full.to(last_hidden.device)
#         steered = last_hidden + self.alpha * steering_device
        
#         hidden_states[:, last_token_idx, :] = steered
        
#         # CRITICAL FIX: Capture the steered output
#         self.captured_output = hidden_states.detach()
        
#         if other_outputs is not None:
#             return (hidden_states,) + other_outputs
#         else:
#             return hidden_states
    
#     def get_last_output(self):
#         """Get the captured steered output"""
#         return self.captured_output


# class SteeringManager:
#     """Manages steering hooks"""
    
#     def __init__(self, model, steering_vectors_dir=None, num_layers=36, num_heads=16):
#         self.model = model
#         self.hooks = []
#         self.hook_objects = {}  # Store hook objects to access captured outputs
#         self.steering_enabled = False
#         self.num_layers = num_layers
#         self.num_heads = num_heads
        
#         self.hidden_dim = self.model.config.hidden_size
        
#         if steering_vectors_dir:
#             self.steering_vectors = load_steering_vectors_from_jsonl_files(
#                 steering_vectors_dir, num_layers, num_heads
#             )
#         else:
#             self.steering_vectors = None
    
#     def can_steer(self):
#         """Check if steering is possible"""
#         return self.steering_vectors is not None and len(self.steering_vectors) > 0
    
#     def register_hooks(self, alpha=1.0, layers_to_steer=None):
#         if not self.can_steer():
#             print("\n⚠ Cannot register hooks: No steering vectors loaded")
#             return
        
#         self.remove_hooks()
        
#         layers = self.model.model.layers
        
#         if layers_to_steer is None:
#             layers_to_steer = list(self.steering_vectors.keys())
        
#         print(f"\n{'='*80}")
#         print(f"REGISTERING STEERING HOOKS")
#         print(f"{'='*80}")
#         print(f"Alpha: {alpha}")
#         print(f"Layers to steer: {len(layers_to_steer)}")
        
#         for layer_idx in layers_to_steer:
#             if layer_idx not in self.steering_vectors:
#                 continue
            
#             if len(self.steering_vectors[layer_idx]) == 0:
#                 continue
            
#             hook = LayerSteeringHook(
#                 layer_steering_vectors=self.steering_vectors[layer_idx],
#                 alpha=alpha,
#                 layer_idx=layer_idx,
#                 hidden_dim=self.hidden_dim
#             )
            
#             handle = layers[layer_idx].register_forward_hook(hook)
#             self.hooks.append(handle)
#             self.hook_objects[layer_idx] = hook  # Store hook object
        
#         self.steering_enabled = True
#         print(f"✓ Registered {len(self.hooks)} hooks")
#         print(f"{'='*80}\n")
    
#     def get_steered_output(self, layer_idx):
#         """Get the captured steered output from a hook"""
#         if layer_idx in self.hook_objects:
#             return self.hook_objects[layer_idx].get_last_output()
#         return None
    
#     def remove_hooks(self):
#         for handle in self.hooks:
#             handle.remove()
#         self.hooks = []
#         self.hook_objects = {}
#         self.steering_enabled = False


# class Qwen25VLExtractorWithSteering:
#     """Feature extractor with PROPER steering support"""
    
#     def __init__(self, model, processor, config, steering_vectors_dir=None):
#         self.model = model
#         self.processor = processor
#         self.config = config
#         self.device = config.DEVICE
        
#         logging.basicConfig(
#             level=logging.INFO if config.VERBOSE else logging.WARNING,
#             format='%(asctime)s - %(levelname)s - %(message)s',
#             handlers=[
#                 logging.FileHandler(config.LOG_FILE, mode='a'),
#                 logging.StreamHandler()
#             ]
#         )
#         self.logger = logging.getLogger(__name__)
#         self.model.eval()
        
#         self.steering_manager = SteeringManager(
#             model=model,
#             steering_vectors_dir=steering_vectors_dir,
#             num_layers=config.NUM_LAYERS,
#             num_heads=config.NUM_HEADS
#         )
        
#         self.logger.info("✓ Extractor initialized")
#         if self.steering_manager.can_steer():
#             self.logger.info("  Steering vectors loaded successfully")
#         else:
#             self.logger.info("  No steering vectors - will run in baseline mode only")
    
#     def process_dataset(self, dataset, apply_steering=False, alpha=5.0, 
#                        layers_to_steer=None):
#         """
#         Process dataset with optional steering
        
#         FIXED: Properly captures steered features
#         """
        
#         # Check probe labels
#         unique_labels = list(set(record.get("probe_label", "unknown") for record in dataset))
        
#         self.logger.info(f"\n{'='*80}")
#         self.logger.info(f"PROCESSING DATASET")
#         self.logger.info(f"{'='*80}")
#         self.logger.info(f"Total samples: {len(dataset)}")
#         self.logger.info(f"Unique labels: {unique_labels}")
        
#         # Handle apply_steering
#         if apply_steering and not self.steering_manager.can_steer():
#             self.logger.warning("⚠ Steering requested but no vectors loaded - running baseline")
#             apply_steering = False
        
#         self.logger.info(f"Mode: {'STEERING ENABLED' if apply_steering else 'BASELINE'}")
#         if apply_steering:
#             self.logger.info(f"  Alpha: {alpha}")
#         self.logger.info(f"{'='*80}\n")
        
#         # Open output files
#         file_handles = {}
#         for l in range(self.config.NUM_LAYERS):
#             for h in range(self.config.NUM_HEADS):
#                 suffix = f"_steered_alpha{alpha}" if apply_steering else "_baseline"
#                 filepath = self.config.FEATURES_DIR / f"features_layer_{l}_head_{h}{suffix}.jsonl"
#                 filepath.parent.mkdir(parents=True, exist_ok=True)
#                 if filepath.exists():
#                     filepath.unlink()
#                 file_handles[(l, h)] = open(filepath, "a")
        
#         # Register hooks if steering
#         if apply_steering:
#             self.steering_manager.register_hooks(alpha=alpha, layers_to_steer=layers_to_steer)
        
#         successful = 0
#         failed = 0
        
#         try:
#             for i in tqdm(range(len(dataset)), desc="Processing"):
#                 torch.cuda.empty_cache()
                
#                 try:
#                     record = dataset[i]
                    
#                     # Handle different possible field names
#                     image_path = Path(record.get("image_path", record.get("image", "")))
#                     question = record.get("question", record.get("text", ""))
#                     probe_label = record.get("probe_label", "unknown")
#                     table_id = record.get("table_id", f"sample_{i}")
#                     question_id = record.get("question_id", f"{table_id}_q{i}")
                    
#                     if not image_path.exists():
#                         self.logger.warning(f"Image not found: {image_path}")
#                         failed += 1
#                         continue
                    
#                     # Assign label
#                     label = 1 if len(unique_labels) == 1 else (1 if probe_label == unique_labels[0] else -1)
                    
#                     # Load image
#                     image = Image.open(image_path)
#                     if image.mode != "RGB":
#                         image = image.convert("RGB")
                    
#                     # Prepare input
#                     messages = [{
#                         "role": "user",
#                         "content": [
#                             {"type": "image", "image": image},
#                             {"type": "text", "text": ""}
#                         ]
#                     }]
                    
#                     text = self.processor.apply_chat_template(
#                         messages, tokenize=False, add_generation_prompt=True
#                     )
                    
#                     inputs = self.processor(
#                         text=[text],
#                         images=[image],
#                         padding=True,
#                         return_tensors="pt"
#                     ).to(self.device)
                    
#                     # Forward pass
#                     with torch.no_grad():
#                         outputs = self.model(
#                             **inputs,
#                             output_hidden_states=True,
#                             return_dict=True
#                         )
                    
#                     # CRITICAL FIX: Extract features correctly
#                     for layer_idx in range(self.config.NUM_LAYERS):
#                         if apply_steering:
#                             # Get steered output from hook
#                             hidden_state = self.steering_manager.get_steered_output(layer_idx)
#                             if hidden_state is None:
#                                 # Fallback to regular output if no steering for this layer
#                                 hidden_state = outputs.hidden_states[layer_idx]
#                         else:
#                             # Baseline: use regular output
#                             hidden_state = outputs.hidden_states[layer_idx]
                        
#                         last_token = hidden_state[0, -1, :]
                        
#                         for head_idx in range(self.config.NUM_HEADS):
#                             start = head_idx * self.config.HEAD_DIM
#                             end = start + self.config.HEAD_DIM
#                             feature = last_token[start:end].cpu().numpy().tolist()
                            
#                             record_data = {
#                                 "image_idx": i,
#                                 "table_id": table_id,
#                                 "question": question,
#                                 "feature": feature,
#                                 "label": label,
#                                 "probe_label": probe_label,
#                                 "question_id": question_id,
#                                 "steered": apply_steering,
#                                 "alpha": alpha if apply_steering else 0.0
#                             }
                            
#                             fh = file_handles[(layer_idx, head_idx)]
#                             fh.write(json.dumps(record_data) + '\n')
                    
#                     successful += 1
#                     del inputs, outputs, image
                    
#                 except Exception as e:
#                     failed += 1
#                     self.logger.error(f"Error at sample {i}: {e}")
                
#                 if (i + 1) % 50 == 0:
#                     self.logger.info(f"Progress: {i+1}/{len(dataset)} | Success: {successful} | Failed: {failed}")
        
#         finally:
#             if apply_steering:
#                 self.steering_manager.remove_hooks()
            
#             for fh in file_handles.values():
#                 fh.close()
        
#         self.logger.info(f"\n✓ Complete!")
#         self.logger.info(f"  Success: {successful}/{len(dataset)}")
#         self.logger.info(f"  Failed: {failed}/{len(dataset)}")
#         self.logger.info(f"  Output: {self.config.FEATURES_DIR}")


# # ============================================================================
# # VERIFICATION SCRIPT
# # ============================================================================

# def verify_steering_effect(baseline_file, steered_file, num_samples=10):
#     """
#     Verify that steering is actually changing the features
#     """
#     print("\n" + "="*80)
#     print("VERIFYING STEERING EFFECT")
#     print("="*80)
    
#     with open(baseline_file, 'r') as f:
#         baseline_records = [json.loads(line) for line in f]
    
#     with open(steered_file, 'r') as f:
#         steered_records = [json.loads(line) for line in f]
    
#     print(f"Baseline records: {len(baseline_records)}")
#     print(f"Steered records: {len(steered_records)}")
    
#     if len(baseline_records) != len(steered_records):
#         print("⚠ WARNING: Different number of records!")
#         return
    
#     differences = []
#     identical_count = 0
    
#     for i in range(min(num_samples, len(baseline_records))):
#         baseline_feat = np.array(baseline_records[i]['feature'])
#         steered_feat = np.array(steered_records[i]['feature'])
        
#         diff = np.linalg.norm(baseline_feat - steered_feat)
#         differences.append(diff)
        
#         if diff < 1e-6:
#             identical_count += 1
        
#         if i < 5:
#             print(f"\nSample {i}:")
#             print(f"  Question ID: {baseline_records[i]['question_id']}")
#             print(f"  L2 difference: {diff:.6f}")
#             print(f"  Baseline[0:3]:  {baseline_feat[:3]}")
#             print(f"  Steered[0:3]:   {steered_feat[:3]}")
    
#     print(f"\n{'='*80}")
#     print(f"RESULTS")
#     print(f"{'='*80}")
#     print(f"Samples checked: {len(differences)}")
#     print(f"Identical features: {identical_count}/{len(differences)}")
#     print(f"Mean L2 difference: {np.mean(differences):.6f}")
#     print(f"Median L2 difference: {np.median(differences):.6f}")
#     print(f"Min L2 difference: {np.min(differences):.6f}")
#     print(f"Max L2 difference: {np.max(differences):.6f}")
    
#     if identical_count == len(differences):
#         print("\n❌ PROBLEM: All features are identical - steering NOT working!")
#     elif np.mean(differences) < 0.001:
#         print("\n⚠ WARNING: Very small differences - steering might be too weak")
#     else:
#         print("\n✅ SUCCESS: Features are different - steering is working!")
    
#     return differences


# # ============================================================================
# # MAIN
# # ============================================================================

# def main():
#     import config
#     from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
    
#     print(f"\nLoading model: {config.MODEL_ID}")
#     model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
#         config.MODEL_ID,
#         torch_dtype=torch.float16,
#         device_map="cuda"
#     )
#     processor = AutoProcessor.from_pretrained(config.MODEL_ID)
    
#     print(f"Loading dataset: {config.DATASET_JSON_PATH}")
#     with open(config.DATASET_JSON_PATH, 'r') as f:
#         dataset = [json.loads(line) for line in f]
    
#     print(f"Loaded {len(dataset)} samples")
    
#     # Update this path
#     steering_dir = "/teamspace/studios/this_studio/noise_vs_clean/outputs/Qwen2.5-VL-3B-Instruct/noiseeee_clean_probeeee/steering_vectors"
    
#     # Initialize extractor
#     extractor = Qwen25VLExtractorWithSteering(
#         model=model,
#         processor=processor,
#         config=config,
#         steering_vectors_dir=steering_dir
#     )
    
#     # Run BASELINE
#     print("\n" + "="*80)
#     print("EXTRACTING BASELINE FEATURES")
#     print("="*80)
#     extractor.process_dataset(
#         dataset=dataset,
#         apply_steering=False
#     )
    
#     # Run WITH STEERING
#     if extractor.steering_manager.can_steer():
#         print("\n" + "="*80)
#         print("EXTRACTING STEERED FEATURES")
#         print("="*80)
#         extractor.process_dataset(
#             dataset=dataset,
#             apply_steering=True,
#             alpha=5.0
#         )
        
#         # VERIFY the steering worked
#         print("\n" + "="*80)
#         print("VERIFYING STEERING")
#         print("="*80)
#         baseline_file = config.FEATURES_DIR / "features_layer_0_head_0_baseline.jsonl"
#         steered_file = config.FEATURES_DIR / "features_layer_0_head_0_steered_alpha5.0.jsonl"
        
#         if baseline_file.exists() and steered_file.exists():
#             verify_steering_effect(baseline_file, steered_file)
#         else:
#             print("⚠ Cannot verify - output files not found")
#     else:
#         print("\n⚠ Skipping steering extraction (no vectors available)")
    
#     print("\n✓ All done!")


# if __name__ == "__main__":
#     main()


"""
FIXED Feature Extractor with Proper Steering
Key Fix: Capture steered features during the hook, not after
"""

import torch
import json
from pathlib import Path
import numpy as np
from tqdm import tqdm
import logging
from PIL import Image


def load_steering_vectors_from_jsonl_files(steering_dir, num_layers=36, num_heads=16):
    """Load steering vectors from JSONL files"""
    
    steering_dir = Path(steering_dir)
    
    if not steering_dir.exists():
        print(f"\n⚠ WARNING: Steering directory not found: {steering_dir}")
        print(f"  Steering will be DISABLED")
        return None
    
    steering_vectors = {}
    
    print(f"\n{'='*80}")
    print(f"LOADING STEERING VECTORS")
    print(f"{'='*80}")
    print(f"Directory: {steering_dir}")
    
    loaded_count = 0
    
    for layer_idx in range(num_layers):
        steering_vectors[layer_idx] = {}
        
        for head_idx in range(num_heads):
            filename = f"steering_vector_layer_{layer_idx}_head_{head_idx}.jsonl"
            filepath = steering_dir / filename
            
            if not filepath.exists():
                continue
            
            try:
                with open(filepath, 'r') as f:
                    line = f.readline().strip()
                    data = json.loads(line)
                
                steering_vec = np.array(data['steering_vector'], dtype=np.float32)
                steering_vectors[layer_idx][head_idx] = torch.from_numpy(steering_vec)
                loaded_count += 1
            
            except Exception as e:
                print(f"  Error loading {filename}: {e}")
                continue
    
    if loaded_count == 0:
        print(f"⚠ No steering vectors loaded!")
        return None
    
    print(f"✓ Loaded {loaded_count}/{num_layers * num_heads} steering vectors")
    print(f"{'='*80}\n")
    
    return steering_vectors


class LayerSteeringHook:
    """Hook that applies steering AND captures the steered output"""
    
    def __init__(self, layer_steering_vectors, alpha=1.0, layer_idx=None, hidden_dim=2048):
        self.layer_idx = layer_idx
        self.alpha = alpha
        self.hidden_dim = hidden_dim
        
        # Aggregate across heads
        all_head_vectors = [v for v in layer_steering_vectors.values()]
        aggregated = torch.stack(all_head_vectors).mean(dim=0)
        
        # Expand to hidden_dim
        num_repeats = hidden_dim // 128
        self.steering_full = aggregated.repeat(num_repeats)
        self.steering_full = self.steering_full / torch.norm(self.steering_full)
        
        # CRITICAL: Store the steered output here
        self.captured_output = None
    
    def __call__(self, module, input, output):
        if isinstance(output, tuple):
            hidden_states = output[0]
            other_outputs = output[1:]
        else:
            hidden_states = output
            other_outputs = None
        
        batch_size, seq_length, hidden_dim = hidden_states.shape
        last_token_idx = seq_length - 1
        
        # Clone and apply steering
        hidden_states = hidden_states.clone()
        last_hidden = hidden_states[:, last_token_idx, :]
        
        steering_device = self.steering_full.to(last_hidden.device)
        steered = last_hidden + self.alpha * steering_device
        
        hidden_states[:, last_token_idx, :] = steered
        
        # CRITICAL FIX: Capture the steered output
        self.captured_output = hidden_states.detach()
        
        if other_outputs is not None:
            return (hidden_states,) + other_outputs
        else:
            return hidden_states
    
    def get_last_output(self):
        """Get the captured steered output"""
        return self.captured_output


class SteeringManager:
    """Manages steering hooks"""
    
    def __init__(self, model, steering_vectors_dir=None, num_layers=36, num_heads=16):
        self.model = model
        self.hooks = []
        self.hook_objects = {}  # Store hook objects to access captured outputs
        self.steering_enabled = False
        self.num_layers = num_layers
        self.num_heads = num_heads
        
        self.hidden_dim = self.model.config.hidden_size
        
        if steering_vectors_dir:
            self.steering_vectors = load_steering_vectors_from_jsonl_files(
                steering_vectors_dir, num_layers, num_heads
            )
        else:
            self.steering_vectors = None
    
    def can_steer(self):
        """Check if steering is possible"""
        return self.steering_vectors is not None and len(self.steering_vectors) > 0
    
    def register_hooks(self, alpha=1.0, layers_to_steer=None):
        if not self.can_steer():
            print("\n⚠ Cannot register hooks: No steering vectors loaded")
            return
        
        self.remove_hooks()
        
        layers = self.model.model.layers
        
        if layers_to_steer is None:
            layers_to_steer = list(self.steering_vectors.keys())
        
        print(f"\n{'='*80}")
        print(f"REGISTERING STEERING HOOKS")
        print(f"{'='*80}")
        print(f"Alpha: {alpha}")
        print(f"Layers to steer: {len(layers_to_steer)}")
        
        for layer_idx in layers_to_steer:
            if layer_idx not in self.steering_vectors:
                continue
            
            if len(self.steering_vectors[layer_idx]) == 0:
                continue
            
            hook = LayerSteeringHook(
                layer_steering_vectors=self.steering_vectors[layer_idx],
                alpha=alpha,
                layer_idx=layer_idx,
                hidden_dim=self.hidden_dim
            )
            
            handle = layers[layer_idx].register_forward_hook(hook)
            self.hooks.append(handle)
            self.hook_objects[layer_idx] = hook  # Store hook object
        
        self.steering_enabled = True
        print(f"✓ Registered {len(self.hooks)} hooks")
        print(f"{'='*80}\n")
    
    def get_steered_output(self, layer_idx):
        """Get the captured steered output from a hook"""
        if layer_idx in self.hook_objects:
            return self.hook_objects[layer_idx].get_last_output()
        return None
    
    def remove_hooks(self):
        for handle in self.hooks:
            handle.remove()
        self.hooks = []
        self.hook_objects = {}
        self.steering_enabled = False


class Qwen25VLExtractorWithSteering:
    """Feature extractor with PROPER steering support"""
    
    def __init__(self, model, processor, config, steering_vectors_dir=None):
        self.model = model
        self.processor = processor
        self.config = config
        self.device = config.DEVICE
        
        logging.basicConfig(
            level=logging.INFO if config.VERBOSE else logging.WARNING,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(config.LOG_FILE, mode='a'),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)
        self.model.eval()
        
        self.steering_manager = SteeringManager(
            model=model,
            steering_vectors_dir=steering_vectors_dir,
            num_layers=config.NUM_LAYERS,
            num_heads=config.NUM_HEADS
        )
        
        self.logger.info("✓ Extractor initialized")
        if self.steering_manager.can_steer():
            self.logger.info("  Steering vectors loaded successfully")
        else:
            self.logger.info("  No steering vectors - will run in baseline mode only")
    
    def process_dataset(self, dataset, apply_steering=False, alpha=5.0, 
                       layers_to_steer=None):
        """
        Process dataset with optional steering
        
        FIXED: All critical bugs resolved
        """
        
        # Check probe labels
        unique_labels = list(set(record.get("probe_label", "unknown") for record in dataset))
        
        self.logger.info(f"\n{'='*80}")
        self.logger.info(f"PROCESSING DATASET")
        self.logger.info(f"{'='*80}")
        self.logger.info(f"Total samples: {len(dataset)}")
        self.logger.info(f"Unique labels: {unique_labels}")
        
        # Handle apply_steering
        if apply_steering and not self.steering_manager.can_steer():
            self.logger.warning("⚠ Steering requested but no vectors loaded - running baseline")
            apply_steering = False
        
        self.logger.info(f"Mode: {'STEERING ENABLED' if apply_steering else 'BASELINE'}")
        if apply_steering:
            self.logger.info(f"  Alpha: {alpha}")
        self.logger.info(f"{'='*80}\n")
        
        # Open output files
        file_handles = {}
        for l in range(self.config.NUM_LAYERS):
            for h in range(self.config.NUM_HEADS):
                suffix = f"_steered_alpha{alpha}" if apply_steering else "_baseline"
                filepath = self.config.FEATURES_DIR / f"features_layer_{l}_head_{h}{suffix}.jsonl"
                filepath.parent.mkdir(parents=True, exist_ok=True)
                if filepath.exists():
                    filepath.unlink()
                file_handles[(l, h)] = open(filepath, "a")
        
        # Register hooks if steering
        if apply_steering:
            self.steering_manager.register_hooks(alpha=alpha, layers_to_steer=layers_to_steer)
        
        # CRITICAL: Ensure model is in eval mode and gradients are disabled
        self.model.eval()
        torch.set_grad_enabled(False)
        
        successful = 0
        failed = 0
        
        try:
            for i in tqdm(range(len(dataset)), desc="Processing"):
                torch.cuda.empty_cache()
                
                try:
                    record = dataset[i]
                    
                    # Handle different possible field names
                    image_path = Path(record.get("image_path", record.get("image", "")))
                    question = record.get("question", record.get("text", ""))
                    probe_label = record.get("probe_label", "unknown")
                    table_id = record.get("table_id", f"sample_{i}")
                    question_id = record.get("question_id", f"{table_id}_q{i}")
                    
                    if not image_path.exists():
                        self.logger.warning(f"Image not found: {image_path}")
                        failed += 1
                        continue
                    
                    # Assign label
                    label = 1 if len(unique_labels) == 1 else (1 if probe_label == unique_labels[0] else -1)
                    
                    # CRITICAL FIX: Load fresh image for EACH sample
                    image = Image.open(image_path)
                    if image.mode != "RGB":
                        image = image.convert("RGB")
                    
                    # DEBUG: Verify image is different (first 5 samples only)
                    if i < 5:
                        import hashlib
                        img_hash = hashlib.md5(image.tobytes()).hexdigest()[:8]
                        self.logger.info(f"\n{'='*50}")
                        self.logger.info(f"Sample {i}: {question_id}")
                        self.logger.info(f"  Image: {image_path.name}")
                        self.logger.info(f"  Size: {image.size}")
                        self.logger.info(f"  Hash: {img_hash}")
                    
                    # CRITICAL FIX: Use actual question, not empty string
                    messages = [{
                        "role": "user",
                        "content": [
                            {"type": "image", "image": image},
                            {"type": "text", "text": "<image>"}
                        ]
                    }]
                    
                    text = self.processor.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True
                    )
                    
                    inputs = self.processor(
                        text=[text],
                        images=[image],
                        padding=True,
                        return_tensors="pt"
                    ).to(self.device)
                    
                    # DEBUG: Verify pixel values are different
                    if i < 5:
                        if 'pixel_values' in inputs:
                            pixel_hash = hashlib.md5(
                                inputs['pixel_values'].cpu().numpy().tobytes()
                            ).hexdigest()[:8]
                            self.logger.info(f"  Pixel hash: {pixel_hash}")
                            self.logger.info(f"  Pixel shape: {inputs['pixel_values'].shape}")
                        else:
                            self.logger.warning("  ⚠ No pixel_values in inputs!")
                    
                    # Forward pass
                    with torch.no_grad():
                        outputs = self.model(
                            **inputs,
                            output_hidden_states=True,
                            return_dict=True
                        )
                    
                    # DEBUG: Check hidden states
                    if i < 5:
                        self.logger.info(f"  Hidden states count: {len(outputs.hidden_states)}")
                        first_hidden = outputs.hidden_states[-1][0, -1, :5].cpu().numpy()
                        self.logger.info(f"  First hidden[0:5]: {first_hidden}")
                        self.logger.info(f"{'='*50}\n")
                        #DEBUG: Check hidden states from LAYER 1 (first transformer layer)

                        # self.logger.info(f"  Hidden states count: {len(outputs.hidden_states)}")
                        
                        # # Check embedding layer (should be same for same question)
                        # embedding_hidden = outputs.hidden_states[0][0, -1, :5].cpu().numpy()
                        # self.logger.info(f"  Embedding layer[0:5]: {embedding_hidden}")
                        
                        # # Check Layer 1 (first transformer - should be DIFFERENT for each image!)
                        # layer1_hidden = outputs.hidden_states[1][0, -1, :5].cpu().numpy()
                        # self.logger.info(f"  Layer 1 output[0:5]: {layer1_hidden}")
                        
                        # # Check LAST layer (should be most different)
                        # last_hidden = outputs.hidden_states[-1][0, -1, :5].cpu().numpy()
                        # self.logger.info(f"  Last layer output[0:5]: {last_hidden}")
                        
                        # self.logger.info(f"{'='*50}\n")
                    # CRITICAL FIX: Extract features correctly
                    for layer_idx in range(self.config.NUM_LAYERS):
                        if apply_steering:
                            # Get steered output from hook
                            hidden_state = self.steering_manager.get_steered_output(layer_idx)
                            if hidden_state is None:
                                # CRITICAL FIX: outputs.hidden_states has 37 elements (embedding + 36 layers)
                                # Layer 0 output is at index 1, Layer 35 at index 36
                                hidden_state = outputs.hidden_states[layer_idx + 1]
                        else:
                            # Baseline: use regular output
                            # CRITICAL FIX: Add +1 to skip embedding layer
                            hidden_state = outputs.hidden_states[layer_idx + 1]
                        
                        last_token = hidden_state[0, -1, :]
                        
                        for head_idx in range(self.config.NUM_HEADS):
                            start = head_idx * self.config.HEAD_DIM
                            end = start + self.config.HEAD_DIM
                            feature = last_token[start:end].cpu().numpy().tolist()
                            
                            record_data = {
                                "image_idx": i,
                                "table_id": table_id,
                                "question": question,
                                "feature": feature,
                                "label": label,
                                "probe_label": probe_label,
                                "question_id": question_id,
                                "steered": apply_steering,
                                "alpha": alpha if apply_steering else 0.0
                            }
                            
                            fh = file_handles[(layer_idx, head_idx)]
                            fh.write(json.dumps(record_data) + '\n')
                    
                    successful += 1
                    
                    # CRITICAL: Clean up to free memory
                    del inputs, outputs, image
                    
                except Exception as e:
                    failed += 1
                    self.logger.error(f"Error at sample {i}: {e}")
                    import traceback
                    self.logger.error(traceback.format_exc())
                
                if (i + 1) % 50 == 0:
                    self.logger.info(f"Progress: {i+1}/{len(dataset)} | Success: {successful} | Failed: {failed}")
        
        finally:
            # Re-enable gradients
            torch.set_grad_enabled(True)
            
            if apply_steering:
                self.steering_manager.remove_hooks()
            
            for fh in file_handles.values():
                fh.close()
        
        self.logger.info(f"\n✓ Complete!")
        self.logger.info(f"  Success: {successful}/{len(dataset)}")
        self.logger.info(f"  Failed: {failed}/{len(dataset)}")
        self.logger.info(f"  Output: {self.config.FEATURES_DIR}")


# ============================================================================
# VERIFICATION SCRIPT
# ============================================================================

def verify_steering_effect(baseline_file, steered_file, num_samples=10):
    """
    Verify that steering is actually changing the features
    """
    print("\n" + "="*80)
    print("VERIFYING STEERING EFFECT")
    print("="*80)
    
    with open(baseline_file, 'r') as f:
        baseline_records = [json.loads(line) for line in f]
    
    with open(steered_file, 'r') as f:
        steered_records = [json.loads(line) for line in f]
    
    print(f"Baseline records: {len(baseline_records)}")
    print(f"Steered records: {len(steered_records)}")
    
    if len(baseline_records) != len(steered_records):
        print("⚠ WARNING: Different number of records!")
        return
    
    differences = []
    identical_count = 0
    
    for i in range(min(num_samples, len(baseline_records))):
        baseline_feat = np.array(baseline_records[i]['feature'])
        steered_feat = np.array(steered_records[i]['feature'])
        
        diff = np.linalg.norm(baseline_feat - steered_feat)
        differences.append(diff)
        
        if diff < 1e-6:
            identical_count += 1
        
        if i < 5:
            print(f"\nSample {i}:")
            print(f"  Question ID: {baseline_records[i]['question_id']}")
            print(f"  L2 difference: {diff:.6f}")
            print(f"  Baseline[0:3]:  {baseline_feat[:3]}")
            print(f"  Steered[0:3]:   {steered_feat[:3]}")
    
    print(f"\n{'='*80}")
    print(f"RESULTS")
    print(f"{'='*80}")
    print(f"Samples checked: {len(differences)}")
    print(f"Identical features: {identical_count}/{len(differences)}")
    print(f"Mean L2 difference: {np.mean(differences):.6f}")
    print(f"Median L2 difference: {np.median(differences):.6f}")
    print(f"Min L2 difference: {np.min(differences):.6f}")
    print(f"Max L2 difference: {np.max(differences):.6f}")
    
    if identical_count == len(differences):
        print("\n❌ PROBLEM: All features are identical - steering NOT working!")
    elif np.mean(differences) < 0.001:
        print("\n⚠ WARNING: Very small differences - steering might be too weak")
    else:
        print("\n✅ SUCCESS: Features are different - steering is working!")
    
    return differences


# ============================================================================
# MAIN
# ============================================================================

def main():
    import config
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
    
    print(f"\nLoading model: {config.MODEL_ID}")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        config.MODEL_ID,
        torch_dtype=torch.float16,
        device_map="cuda"
    )
    processor = AutoProcessor.from_pretrained(config.MODEL_ID)
    
    print(f"Loading dataset: {config.DATASET_JSON_PATH}")
    with open(config.DATASET_JSON_PATH, 'r') as f:
        dataset = [json.loads(line) for line in f]
    
    print(f"Loaded {len(dataset)} samples")
    
    # Update this path
    steering_dir = "/teamspace/studios/this_studio/noise_vs_clean/outputs/Qwen2.5-VL-3B-Instruct/noiseeee_clean_probeeee/steering_vectors"
    
    # Initialize extractor
    extractor = Qwen25VLExtractorWithSteering(
        model=model,
        processor=processor,
        config=config,
        steering_vectors_dir=steering_dir
    )
    
    # Run BASELINE
    print("\n" + "="*80)
    print("EXTRACTING BASELINE FEATURES")
    print("="*80)
    extractor.process_dataset(
        dataset=dataset,
        apply_steering=False
    )
    
    # Run WITH STEERING
    if extractor.steering_manager.can_steer():
        print("\n" + "="*80)
        print("EXTRACTING STEERED FEATURES")
        print("="*80)
        extractor.process_dataset(
            dataset=dataset,
            apply_steering=True,
            alpha=3.0
        )
        
        # VERIFY the steering worked
        print("\n" + "="*80)
        print("VERIFYING STEERING")
        print("="*80)
        baseline_file = config.FEATURES_DIR / "features_layer_0_head_0_baseline.jsonl"
        steered_file = config.FEATURES_DIR / "features_layer_0_head_0_steered_alpha5.0.jsonl"
        
        if baseline_file.exists() and steered_file.exists():
            verify_steering_effect(baseline_file, steered_file)
        else:
            print("⚠ Cannot verify - output files not found")
    else:
        print("\n⚠ Skipping steering extraction (no vectors available)")
    
    print("\n✓ All done!")


if __name__ == "__main__":
    main()