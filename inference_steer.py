"""
Complete Pipeline: VQA with Noise-Robust Steering
==================================================

What this does:
1. Loads steering vectors computed from NOISE images
2. Tests model on both CLEAN and NOISE datasets
3. Applies steering to steer AWAY from noise patterns
4. Compares performance before/after steering

Expected outcome:
- Clean images: baseline already good, steering may help slightly
- Noise images: baseline worse, steering should IMPROVE significantly
"""

import json
import torch
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple
from tqdm import tqdm
from PIL import Image
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
import pandas as pd


class NoiseSteeringVectorLoader:
    """Load steering vectors computed from noise images"""
    
    def __init__(self, steering_dir, num_layers=36, num_heads=16, hidden_dim=2048):
        """
        Args:
            steering_dir: Path to directory with steering_vector_layer_X_head_Y.jsonl files
            num_layers: 36 for Qwen2.5-VL-3B
            num_heads: 16 attention heads
            hidden_dim: 2048 hidden dimension
        """
        self.steering_dir = Path(steering_dir)
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.hidden_dim = hidden_dim
        self.head_dim = 128  # 2048 / 16 = 128
        self.steering_vectors = {}
        
        self._load_all_vectors()
    
    def _load_all_vectors(self):
        """Load all steering vectors from JSONL files"""
        print(f"\n{'='*80}")
        print("LOADING NOISE STEERING VECTORS")
        print(f"{'='*80}")
        print(f"Directory: {self.steering_dir}")
        
        if not self.steering_dir.exists():
            print(f"❌ ERROR: Directory not found!")
            return
        
        loaded_count = 0
        
        for layer_idx in range(self.num_layers):
            self.steering_vectors[layer_idx] = {}
            
            for head_idx in range(self.num_heads):
                filename = f"steering_vector_layer_{layer_idx}_head_{head_idx}.jsonl"
                filepath = self.steering_dir / filename
                
                if not filepath.exists():
                    continue
                
                try:
                    with open(filepath, 'r') as f:
                        line = f.readline().strip()
                        if not line:
                            continue
                        data = json.loads(line)
                    
                    # Extract steering vector
                    steering_vec = np.array(data['steering_vector'], dtype=np.float32)
                    
                    # Verify dimension
                    if len(steering_vec) != self.head_dim:
                        print(f"  ⚠ Warning: {filename} has wrong dimension {len(steering_vec)}, expected {self.head_dim}")
                        continue
                    
                    # Convert to torch tensor
                    self.steering_vectors[layer_idx][head_idx] = torch.from_numpy(steering_vec)
                    loaded_count += 1
                    
                except Exception as e:
                    print(f"  ⚠ Error loading {filename}: {e}")
                    continue
        
        print(f"✓ Loaded {loaded_count}/{self.num_layers * self.num_heads} steering vectors")
        
        # Show statistics
        vectors_per_layer = [len(self.steering_vectors[l]) for l in range(self.num_layers)]
        print(f"  Vectors per layer: min={min(vectors_per_layer)}, max={max(vectors_per_layer)}, mean={np.mean(vectors_per_layer):.1f}")
        print(f"{'='*80}\n")
        
        if loaded_count == 0:
            print("❌ ERROR: No steering vectors loaded!")
    
    def has_vectors(self):
        """Check if any vectors were loaded"""
        return len(self.steering_vectors) > 0 and any(
            len(heads) > 0 for heads in self.steering_vectors.values()
        )
    
    def get_layer_steering_vector(self, layer_idx):
        """
        Get aggregated steering vector for a layer
        
        Aggregation strategy: Average across all heads, then expand to hidden_dim
        """
        if layer_idx not in self.steering_vectors or not self.steering_vectors[layer_idx]:
            return None
        
        # Get all head vectors for this layer
        head_vectors = list(self.steering_vectors[layer_idx].values())
        
        if not head_vectors:
            return None
        
        # Average across heads
        aggregated = torch.stack(head_vectors).mean(dim=0)  # Shape: [128]
        
        # Expand to hidden_dim by repeating
        num_repeats = self.hidden_dim // self.head_dim
        steering_full = aggregated.repeat(num_repeats)  # Shape: [2048]
        
        # Normalize to unit vector
        steering_full = steering_full / torch.norm(steering_full)
        
        return steering_full


class NoiseRobustSteeringHook:
    """
    Hook that steers AWAY from noise patterns
    
    Since steering vectors represent noise, we SUBTRACT them to make model more robust
    """
    
    def __init__(self, steering_vector, alpha=1.0):
        """
        Args:
            steering_vector: Direction representing NOISE (to steer away from)
            alpha: Steering strength (higher = stronger effect)
        """
        self.steering_vector = steering_vector
        self.alpha = alpha
    
    def __call__(self, module, input, output):
        # Handle tuple output
        if isinstance(output, tuple):
            hidden_states = output[0]
            other_outputs = output[1:]
        else:
            hidden_states = output
            other_outputs = None
        
        # Clone to avoid in-place modification
        hidden_states = hidden_states.clone()
        
        # Get last token (the one we care about for answer generation)
        batch_size, seq_length, hidden_dim = hidden_states.shape
        last_token = hidden_states[:, -1, :]  # Shape: [batch_size, hidden_dim]
        
        # Move steering vector to same device
        steering = self.steering_vector.to(last_token.device)
        
        # STEER AWAY from noise pattern
        # Subtract the noise direction to make model more robust
        steered = last_token - self.alpha * steering
        
        # Update hidden states
        hidden_states[:, -1, :] = steered
        
        # Return with same structure
        if other_outputs is not None:
            return (hidden_states,) + other_outputs
        else:
            return hidden_states


class NoiseRobustVQA:
    """VQA system with noise-robust steering"""
    
    SYSTEM_PROMPT = """You are a precise AI model specialized in visual table question answering.
Your goal is to answer the given question *strictly based on the table shown in the image* — without using any external knowledge, assumptions, or inferred context.

### Guidelines:
1. *Understand the Table:* Examine all visible headers, rows, and cell values carefully.
2. *Answer Accurately:* Use only the table's content to derive your answer.
3. *Perform Calculations:* When needed, compute numeric results (sum, average, differences, etc.) using the visible table data only.
4. *Output Format (MANDATORY):*
   - Respond *only* with valid JSON.
   - The JSON must contain a single key "data".
   - The value of "data" must be a list of lists, where each inner list corresponds to one row of the answer.
   - Do *not* include explanations, extra text, formatting, or commentary.

### Example Outputs
*Example 1*
Question: "What was the revenue for the 'Alpha' product in 2023?"  
→ {"data": [["180"]]}

*Example 2*
Question: "List the products that had units sold greater than 2800 in 2022."  
→ {"data": [["Alpha"]]}

*Example 3*
Question: "What were the product and revenue for all entries in 2022?"  
→ {"data": [["Alpha", "150"], ["Beta", "200"]]}

---
Your response must contain *only* the valid JSON object — no prose, no code blocks, and no additional explanation. Do not hallucinate any answer, if not sure."""
    
    def __init__(self, model_name: str, steering_dir: str, device: str = "cuda"):
        print(f"\n{'='*80}")
        print("INITIALIZING NOISE-ROBUST VQA")
        print(f"{'='*80}")
        print(f"Model: {model_name}")
        print(f"Steering vectors: {steering_dir}")
        print(f"Device: {device}")
        
        self.device = device
        self.model_name = model_name
        
        # Load model
        print("\nLoading model...")
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_name,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto"
        )
        self.processor = AutoProcessor.from_pretrained(model_name)
        print("✓ Model loaded")
        
        # Load steering vectors
        print("\nLoading steering vectors...")
        self.steering_loader = NoiseSteeringVectorLoader(
            steering_dir=steering_dir,
            num_layers=36,
            num_heads=16,
            hidden_dim=self.model.config.hidden_size
        )
        
        if not self.steering_loader.has_vectors():
            raise ValueError("❌ No steering vectors loaded! Check the directory path.")
        
        self.hooks = []
        print(f"{'='*80}\n")
    
    def register_steering_hooks(self, alpha=1.0, layers_to_steer=None):
        """
        Register hooks to apply noise-robust steering
        
        Args:
            alpha: Steering strength (1-10 typical, higher = stronger)
            layers_to_steer: Which layers to steer (None = middle-to-late layers)
        """
        self.remove_hooks()
        
        # Default: steer middle to late layers (where semantic processing happens)
        if layers_to_steer is None:
            layers_to_steer = list(range(18, 36))  # Layers 18-35
        
        print(f"\n{'='*80}")
        print("REGISTERING STEERING HOOKS")
        print(f"{'='*80}")
        print(f"Alpha (steering strength): {alpha}")
        print(f"Layers to steer: {layers_to_steer}")
        print(f"Total hooks: {len(layers_to_steer)}")
        
        hook_count = 0
        
        for layer_idx in layers_to_steer:
            steering_vec = self.steering_loader.get_layer_steering_vector(layer_idx)
            
            if steering_vec is None:
                print(f"  ⚠ Layer {layer_idx}: No steering vector available")
                continue
            
            hook = NoiseRobustSteeringHook(
                steering_vector=steering_vec,
                alpha=alpha
            )
            
            handle = self.model.model.layers[layer_idx].register_forward_hook(hook)
            self.hooks.append(handle)
            hook_count += 1
        
        print(f"✓ Registered {hook_count} hooks successfully")
        print(f"{'='*80}\n")
    
    def remove_hooks(self):
        """Remove all steering hooks"""
        for handle in self.hooks:
            handle.remove()
        self.hooks = []
    
    def prepare_messages(self, question: str, image_path: str) -> List[Dict]:
        """Prepare messages with system prompt"""
        messages = [
            {"role": "system", "content": self.SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image_path},
                    {"type": "text", "text": question}
                ],
            }
        ]
        return messages
    
    def parse_json_response(self, response_text: str) -> List:
        """Parse JSON response and extract answer list"""
        try:
            response_text = response_text.strip()
            if response_text.startswith("```"):
                response_text = response_text.replace("```json", "").replace("```", "").strip()
            
            parsed = json.loads(response_text)
            
            if "data" in parsed and isinstance(parsed["data"], list):
                data = parsed["data"]
                if data and isinstance(data[0], list):
                    return [str(item) for sublist in data for item in sublist]
                return [str(item) for item in data]
            
            return []
        except:
            return []
    
    def run_inference(self, question: str, image_path: str) -> Tuple[str, List]:
        """Run inference on single sample"""
        try:
            if not Path(image_path).exists():
                return f"ERROR: Image not found", []
            
            messages = self.prepare_messages(question, image_path)
            text = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            
            image_inputs, video_inputs = process_vision_info(messages)
            
            inputs = self.processor(
                text=[text],
                images=image_inputs if image_inputs else None,
                videos=None,
                padding=True,
                return_tensors="pt",
            )
            inputs = inputs.to(self.device)
            
            with torch.no_grad():
                generated_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=512,
                    do_sample=False,
                )
            
            full_output = self.processor.batch_decode(
                generated_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False
            )
            
            input_text = self.processor.batch_decode(
                inputs.input_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False
            )
            
            if len(full_output) > 0 and len(input_text) > 0:
                generated_text = full_output[0]
                prompt_text = input_text[0]
                
                if generated_text.startswith(prompt_text):
                    generated_text = generated_text[len(prompt_text):]
                
                extracted = self.parse_json_response(generated_text.strip())
                return generated_text.strip(), extracted
            else:
                return "ERROR: Empty decode", []
        
        except Exception as e:
            return f"ERROR: {str(e)}", []
    
    def evaluate_dataset(self, dataset: List[Dict], mode: str = "baseline", 
                        alpha: float = 3.0) -> List[Dict]:
        """
        Evaluate on a dataset
        
        Args:
            dataset: List of samples with 'question', 'image_path', 'answer', 'probe_label'
            mode: 'baseline' or 'steered'
            alpha: Steering strength (only for steered mode)
        """
        dataset_type = dataset[0].get('probe_label', 'unknown') if dataset else 'unknown'
        
        print(f"\n{'='*80}")
        print(f"EVALUATING: {dataset_type.upper()} DATASET ({mode.upper()} MODE)")
        print(f"{'='*80}")
        print(f"Samples: {len(dataset)}")
        if mode == 'steered':
            print(f"Alpha: {alpha}")
        print(f"{'='*80}\n")
        
        # Register hooks if steered mode
        if mode == 'steered':
            self.register_steering_hooks(alpha=alpha)
        
        results = []
        
        for idx, sample in enumerate(tqdm(dataset, desc=f"{dataset_type} {mode}")):
            response, extracted = self.run_inference(
                question=sample['question'],
                image_path=sample['image_path']
            )
            
            result = {
                "idx": idx,
                "table_id": sample.get('table_id', f'sample_{idx}'),
                "question_id": sample.get('question_id', f'q{idx}'),
                "question": sample['question'],
                "golden_answer": sample['answer'],
                "model_response": response,
                "extracted_answer": extracted,
                "image_path": sample['image_path'],
                "probe_label": sample.get('probe_label', 'unknown'),
                "mode": mode,
                "alpha": alpha if mode == 'steered' else 0.0
            }
            
            results.append(result)
        
        # Remove hooks
        if mode == 'steered':
            self.remove_hooks()
        
        return results


def evaluate_accuracy(results: List[Dict]) -> Dict:
    """Calculate accuracy metrics"""
    total = len(results)
    correct = 0
    errors = 0
    
    for result in results:
        if result['model_response'].startswith('ERROR'):
            errors += 1
            continue
        
        golden = result['golden_answer']
        extracted = result.get('extracted_answer', [])
        
        is_correct = False
        for gold_ans in golden:
            gold_str = str(gold_ans).lower().strip()
            for ext_ans in extracted:
                ext_str = str(ext_ans).lower().strip()
                if gold_str == ext_str or gold_str in ext_str or ext_str in gold_str:
                    is_correct = True
                    break
            if is_correct:
                break
        
        if is_correct:
            correct += 1
    
    accuracy = (correct / total) * 100 if total > 0 else 0
    error_rate = (errors / total) * 100 if total > 0 else 0
    
    return {
        'total': total,
        'correct': correct,
        'errors': errors,
        'accuracy': accuracy,
        'error_rate': error_rate
    }


def run_complete_experiment(vqa, clean_dataset, noise_dataset, output_dir, alphas=[1.0, 3.0, 5.0]):
    """
    Run complete experiment comparing baseline vs steered on clean and noise
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    all_results = []
    
    # ========================================================================
    # BASELINE: No steering
    # ========================================================================
    
    print("\n" + "="*80)
    print("PHASE 1: BASELINE (NO STEERING)")
    print("="*80)
    
    # Evaluate clean dataset - baseline
    clean_baseline = vqa.evaluate_dataset(clean_dataset, mode="baseline")
    with open(output_dir / "clean_baseline.jsonl", 'w') as f:
        for r in clean_baseline:
            f.write(json.dumps(r) + '\n')
    
    clean_baseline_stats = evaluate_accuracy(clean_baseline)
    print(f"\nClean Baseline: {clean_baseline_stats['accuracy']:.2f}%")
    
    # Evaluate noise dataset - baseline
    noise_baseline = vqa.evaluate_dataset(noise_dataset, mode="baseline")
    with open(output_dir / "noise_baseline.jsonl", 'w') as f:
        for r in noise_baseline:
            f.write(json.dumps(r) + '\n')
    
    noise_baseline_stats = evaluate_accuracy(noise_baseline)
    print(f"Noise Baseline: {noise_baseline_stats['accuracy']:.2f}%")
    
    all_results.append({
        'mode': 'baseline',
        'alpha': 0.0,
        'clean_accuracy': clean_baseline_stats['accuracy'],
        'noise_accuracy': noise_baseline_stats['accuracy'],
        'gap': clean_baseline_stats['accuracy'] - noise_baseline_stats['accuracy']
    })
    
    # ========================================================================
    # STEERED: With different alpha values
    # ========================================================================
    
    print("\n" + "="*80)
    print("PHASE 2: STEERED (WITH NOISE ROBUSTNESS)")
    print("="*80)
    
    for alpha in alphas:
        print(f"\n{'='*80}")
        print(f"Testing Alpha = {alpha}")
        print(f"{'='*80}")
        
        # Evaluate clean dataset - steered
        clean_steered = vqa.evaluate_dataset(clean_dataset, mode="steered", alpha=alpha)
        with open(output_dir / f"clean_steered_alpha{alpha}.jsonl", 'w') as f:
            for r in clean_steered:
                f.write(json.dumps(r) + '\n')
        
        clean_steered_stats = evaluate_accuracy(clean_steered)
        print(f"\nClean Steered (α={alpha}): {clean_steered_stats['accuracy']:.2f}%")
        print(f"  Change: {clean_steered_stats['accuracy'] - clean_baseline_stats['accuracy']:+.2f}%")
        
        # Evaluate noise dataset - steered
        noise_steered = vqa.evaluate_dataset(noise_dataset, mode="steered", alpha=alpha)
        with open(output_dir / f"noise_steered_alpha{alpha}.jsonl", 'w') as f:
            for r in noise_steered:
                f.write(json.dumps(r) + '\n')
        
        noise_steered_stats = evaluate_accuracy(noise_steered)
        print(f"Noise Steered (α={alpha}): {noise_steered_stats['accuracy']:.2f}%")
        print(f"  Change: {noise_steered_stats['accuracy'] - noise_baseline_stats['accuracy']:+.2f}%")
        
        all_results.append({
            'mode': 'steered',
            'alpha': alpha,
            'clean_accuracy': clean_steered_stats['accuracy'],
            'noise_accuracy': noise_steered_stats['accuracy'],
            'gap': clean_steered_stats['accuracy'] - noise_steered_stats['accuracy'],
            'clean_improvement': clean_steered_stats['accuracy'] - clean_baseline_stats['accuracy'],
            'noise_improvement': noise_steered_stats['accuracy'] - noise_baseline_stats['accuracy']
        })
    
    # ========================================================================
    # SUMMARY
    # ========================================================================
    
    print("\n" + "="*80)
    print("FINAL RESULTS SUMMARY")
    print("="*80)
    
    df = pd.DataFrame(all_results)
    print("\n" + df.to_string(index=False))
    
    df.to_csv(output_dir / "summary_results.csv", index=False)
    
    # Find best alpha
    best_idx = df['noise_improvement'].idxmax()
    best_row = df.loc[best_idx]
    
    print(f"\n{'='*80}")
    print("BEST CONFIGURATION")
    print(f"{'='*80}")
    print(f"Alpha: {best_row['alpha']}")
    print(f"Noise improvement: {best_row['noise_improvement']:+.2f}%")
    print(f"Clean change: {best_row.get('clean_improvement', 0):+.2f}%")
    print(f"{'='*80}\n")
    
    print(f"✓ All results saved to {output_dir}/")
    
    return df


# ============================================================================
# MAIN
# ============================================================================

def main():
    """Main execution"""
    
    # ========================================================================
    # CONFIGURATION - UPDATE THESE PATHS
    # ========================================================================
    
    MODEL_NAME = "Qwen/Qwen2.5-VL-3B-Instruct"
    STEERING_DIR = "/teamspace/studios/this_studio/noise_vs_clean/outputs/Qwen2.5-VL-3B-Instruct/noiseeee_clean_probeeee/steering_vectors"
    CLEAN_DATASET = "/teamspace/studios/this_studio/500_cln_nois_/vqa_results/sampled_clean.jsonl"  # Your clean images dataset
    NOISE_DATASET = "/teamspace/studios/this_studio/500_cln_nois_/vqa_results/sampled_noise.jsonl"  # Your noise images dataset
    OUTPUT_DIR = "steering_resultss"
    
    ALPHAS_TO_TEST = [1.0, 2.0, 3.0, 5.0]  # Different steering strengths to try
    
    # ========================================================================
    # LOAD DATASETS
    # ========================================================================
    
    print("Loading datasets...")
    with open(CLEAN_DATASET, 'r') as f:
        clean_dataset = [json.loads(line) for line in f]
    
    with open(NOISE_DATASET, 'r') as f:
        noise_dataset = [json.loads(line) for line in f]
    
    print(f"Clean samples: {len(clean_dataset)}")
    print(f"Noise samples: {len(noise_dataset)}")
    
    # ========================================================================
    # INITIALIZE VQA SYSTEM
    # ========================================================================
    
    vqa = NoiseRobustVQA(
        model_name=MODEL_NAME,
        steering_dir=STEERING_DIR,
        device="cuda"
    )
    
    # ========================================================================
    # RUN EXPERIMENTS
    # ========================================================================
    
    results_df = run_complete_experiment(
        vqa=vqa,
        clean_dataset=clean_dataset,
        noise_dataset=noise_dataset,
        output_dir=OUTPUT_DIR,
        alphas=ALPHAS_TO_TEST
    )
    
    print("\n✓ Experiment complete!")
    print(f"  Check {OUTPUT_DIR}/ for detailed results")


if __name__ == "__main__":
    main()