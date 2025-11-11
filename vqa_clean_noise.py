# import json
# import random
# from pathlib import Path
# from typing import List, Dict, Tuple
# import torch
# from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
# from qwen_vl_utils import process_vision_info  # Import the correct function
# from PIL import Image
# from tqdm import tqdm
# import os

# class VQADatasetSampler:
#     """Sample clean and noise pairs from dataset"""
    
#     def __init__(self, dataset_path: str, random_seed: int = 42):
#         self.dataset_path = Path(dataset_path)
#         self.random_seed = random_seed
#         random.seed(random_seed)
        
#     def load_dataset(self) -> List[Dict]:
#         """Load all questions from JSONL file"""
#         print("Loading dataset...")
#         data = []
#         with open(self.dataset_path, 'r') as f:
#             for line in f:
#                 if line.strip():
#                     data.append(json.loads(line))
#         print(f"Loaded {len(data)} total questions")
#         return data
    
#     def group_by_pairs(self, data: List[Dict]) -> Dict[str, Dict]:
#         """Group clean and noise pairs together"""
#         print("Grouping clean/noise pairs...")
#         pairs = {}
        
#         for item in data:
#             # Extract base question ID (remove _clean or _noise suffix)
#             question_id = item['question_id']
            
#             if question_id.endswith('_clean'):
#                 base_id = question_id[:-6]  # Remove '_clean'
#             elif question_id.endswith('_noise'):
#                 base_id = question_id[:-6]  # Remove '_noise'
#             else:
#                 print(f"Warning: Unknown format for {question_id}")
#                 continue
            
#             if base_id not in pairs:
#                 pairs[base_id] = {}
            
#             pairs[base_id][item['probe_label']] = item
        
#         # Keep only complete pairs (both clean and noise)
#         complete_pairs = {k: v for k, v in pairs.items() if 'clean' in v and 'noise' in v}
        
#         print(f"Found {len(complete_pairs)} complete clean/noise pairs")
#         return complete_pairs
    
#     def sample_pairs(self, pairs: Dict[str, Dict], n_samples: int = 500) -> Tuple[List[Dict], List[Dict]]:
#         """Sample n random pairs and separate into clean and noise lists"""
#         print(f"Sampling {n_samples} random pairs...")
        
#         if len(pairs) < n_samples:
#             print(f"WARNING: Only {len(pairs)} pairs available, sampling all")
#             n_samples = len(pairs)
        
#         # Random sample
#         sampled_base_ids = random.sample(list(pairs.keys()), n_samples)
        
#         clean_samples = []
#         noise_samples = []
        
#         for base_id in sampled_base_ids:
#             clean_samples.append(pairs[base_id]['clean'])
#             noise_samples.append(pairs[base_id]['noise'])
        
#         print(f"✓ Sampled {len(clean_samples)} clean and {len(noise_samples)} noise questions")
#         return clean_samples, noise_samples
    
#     def save_samples(self, clean_samples: List[Dict], noise_samples: List[Dict], 
#                      output_dir: str = "sampled_data"):
#         """Save sampled data for reference"""
#         output_path = Path(output_dir)
#         output_path.mkdir(parents=True, exist_ok=True)
        
#         # Save clean samples
#         with open(output_path / 'sampled_clean.jsonl', 'w') as f:
#             for item in clean_samples:
#                 f.write(json.dumps(item) + '\n')
        
#         # Save noise samples
#         with open(output_path / 'sampled_noise.jsonl', 'w') as f:
#             for item in noise_samples:
#                 f.write(json.dumps(item) + '\n')
        
#         print(f"✓ Saved samples to {output_dir}/")


# class QwenVQAInference:
#     """Run Qwen2.5-VL inference on sampled questions"""
    
#     def __init__(self, model_name: str = "Qwen/Qwen2.5-VL-3B-Instruct", device: str = "cuda", cache_dir: str = None):
#         print(f"Loading model: {model_name}")
#         self.device = device
#         self.model_name = model_name
        
#         # Prepare kwargs
#         load_kwargs = {
#             'torch_dtype': torch.bfloat16 if torch.cuda.is_available() else torch.float32,
#             'device_map': "auto"
#         }
        
#         if cache_dir:
#             load_kwargs['cache_dir'] = cache_dir
#             print(f"Using cache directory: {cache_dir}")
        
#         try:
#             # Load model
#             print("Loading model (this may take a few minutes on first run)...")
#             self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
#                 model_name,
#                 **load_kwargs
#             )
            
#             # Load processor
#             self.processor = AutoProcessor.from_pretrained(
#                 model_name,
#                 cache_dir=cache_dir if cache_dir else None
#             )
            
#             print("✓ Model loaded successfully")
            
#         except OSError as e:
#             print(f"\n✗ Error loading model: {e}")
#             print("\nPossible solutions:")
#             print("1. Clear the cache: python fix_cache.py")
#             print("2. Check disk space: df -h")
#             print("3. Try with a custom cache directory")
#             raise
    
#     def prepare_messages(self, question: str, image_path: str) -> List[Dict]:
#         """Prepare messages for Qwen VL format"""
#         messages = [
#             {
#                 "role": "user",
#                 "content": [
#                     {
#                         "type": "image",
#                         "image": image_path,
#                     },
#                     {
#                         "type": "text",
#                         "text": question
#                     },
#                 ],
#             }
#         ]
#         return messages
    
#     def run_inference(self, question: str, image_path: str) -> str:
#         """Run inference on a single question-image pair"""
#         try:
#             # Check if image exists
#             if not Path(image_path).exists():
#                 return f"ERROR: Image not found at {image_path}"
            
#             # Prepare messages
#             messages = self.prepare_messages(question, image_path)
            
#             # Apply chat template
#             text = self.processor.apply_chat_template(
#                 messages, tokenize=False, add_generation_prompt=True
#             )
            
#             # Process vision info using the imported function
#             image_inputs, video_inputs = process_vision_info(messages)
            
#             # Check if we got images
#             if not image_inputs:
#                 return "ERROR: No images found in messages"
            
#             # Prepare inputs
#             inputs = self.processor(
#                 text=[text],
#                 images=image_inputs if image_inputs else None,
#                 videos=None,  # Always None since we're not using videos
#                 padding=True,
#                 return_tensors="pt",
#             )
#             inputs = inputs.to(self.device)
            
#             # Generate
#             with torch.no_grad():
#                 generated_ids = self.model.generate(
#                     **inputs,
#                     max_new_tokens=512,
#                     do_sample=False,  # Deterministic
#                 )
            
#             # Decode using a simpler, more robust approach
#             # Decode the full output first
#             full_output = self.processor.batch_decode(
#                 generated_ids,
#                 skip_special_tokens=True,
#                 clean_up_tokenization_spaces=False
#             )
            
#             # Also decode just the input to subtract it
#             input_text = self.processor.batch_decode(
#                 inputs.input_ids,
#                 skip_special_tokens=True,
#                 clean_up_tokenization_spaces=False
#             )
            
#             # Extract only the generated part by removing the input text
#             if len(full_output) > 0 and len(input_text) > 0:
#                 generated_text = full_output[0]
#                 prompt_text = input_text[0]
                
#                 # Remove the prompt from the output
#                 if generated_text.startswith(prompt_text):
#                     generated_text = generated_text[len(prompt_text):]
                
#                 return generated_text.strip()
#             else:
#                 return "ERROR: Empty decode result"
        
#         except Exception as e:
#             import traceback
#             error_details = traceback.format_exc()
#             # Save to file for debugging
#             with open("error_log.txt", "a") as f:
#                 f.write(f"\n{'='*80}\n")
#                 f.write(f"Question: {question}\n")
#                 f.write(f"Image: {image_path}\n")
#                 f.write(f"Error: {error_details}\n")
#             return f"ERROR: {type(e).__name__}: {str(e)}"
    
#     def batch_inference(self, samples: List[Dict], output_file: str, 
#                        probe_label: str) -> List[Dict]:
#         """Run inference on all samples and save results"""
#         print(f"\n{'='*80}")
#         print(f"Running inference on {len(samples)} {probe_label} samples")
#         print(f"{'='*80}")
        
#         results = []
        
#         for idx, item in enumerate(tqdm(samples, desc=f"Processing {probe_label}")):
#             question = item['question']
#             image_path = item['image_path']
            
#             # Run inference
#             model_response = self.run_inference(question, image_path)
            
#             # Prepare result
#             result = {
#                 "table_id": item['table_id'],
#                 "question_id": item['question_id'],
#                 "question": question,
#                 "golden_answer": item['answer'],
#                 "model_response": model_response,
#                 "image_path": image_path,
#                 "probe_label": probe_label,
#                 "sample_index": idx,
#             }
            
#             results.append(result)
            
#             # Save incrementally (in case of interruption)
#             if (idx + 1) % 50 == 0:
#                 self._save_results(results, output_file)
#                 print(f"  ✓ Saved checkpoint at {idx + 1} samples")
        
#         # Final save
#         self._save_results(results, output_file)
#         print(f"✓ Completed! Results saved to {output_file}")
        
#         return results
    
#     def _save_results(self, results: List[Dict], output_file: str):
#         """Save results to JSONL file"""
#         with open(output_file, 'w') as f:
#             for result in results:
#                 f.write(json.dumps(result) + '\n')


# def evaluate_predictions(results_file: str) -> Dict:
#     """Evaluate model predictions against ground truth"""
#     print(f"\nEvaluating predictions from {results_file}...")
    
#     with open(results_file, 'r') as f:
#         results = [json.loads(line) for line in f]
    
#     total = len(results)
#     correct = 0
#     errors = 0
    
#     for result in results:
#         if result['model_response'].startswith('ERROR:'):
#             errors += 1
#             continue
        
#         golden = result['golden_answer']
#         response = result['model_response'].lower().strip()
        
#         # Simple matching: check if any golden answer is in response
#         is_correct = any(str(ans).lower() in response for ans in golden)
        
#         if is_correct:
#             correct += 1
    
#     accuracy = (correct / total) * 100 if total > 0 else 0
#     error_rate = (errors / total) * 100 if total > 0 else 0
    
#     stats = {
#         'total': total,
#         'correct': correct,
#         'errors': errors,
#         'accuracy': accuracy,
#         'error_rate': error_rate,
#     }
    
#     print(f"\nResults:")
#     print(f"  Total samples: {total}")
#     print(f"  Correct: {correct}")
#     print(f"  Errors: {errors}")
#     print(f"  Accuracy: {accuracy:.2f}%")
#     print(f"  Error rate: {error_rate:.2f}%")
    
#     return stats


# def main():
#     """Main pipeline"""
#     print("\n" + "="*80)
#     print("VQA PIPELINE: SAMPLING & INFERENCE")
#     print("="*80)
    
#     # Configuration
#     DATASET_PATH = "/teamspace/studios/this_studio/noise_vs_clean/noise_clean_pairing_probe.jsonl"  # UPDATE THIS
#     OUTPUT_DIR = "/teamspace/studios/this_studio/500_cln_nois_/vqa_results"
#     RANDOM_SEED = 42
#     N_SAMPLES = 500
#     MODEL_NAME = "Qwen/Qwen2.5-VL-3B-Instruct"
#     CACHE_DIR = None  # Set to custom path if needed, e.g., "/path/to/cache"
    
#     # Create output directory
#     Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
    
#     # Step 1: Sample data
#     print("\n" + "="*80)
#     print("STEP 1: SAMPLING DATA")
#     print("="*80)
    
#     sampler = VQADatasetSampler(DATASET_PATH, random_seed=RANDOM_SEED)
#     data = sampler.load_dataset()
#     pairs = sampler.group_by_pairs(data)
#     clean_samples, noise_samples = sampler.sample_pairs(pairs, n_samples=N_SAMPLES)
#     sampler.save_samples(clean_samples, noise_samples, output_dir=OUTPUT_DIR)
    
#     # Step 2: Run inference
#     print("\n" + "="*80)
#     print("STEP 2: RUNNING INFERENCE")
#     print("="*80)
    
#     # Check if CUDA is available
#     device = "cuda" if torch.cuda.is_available() else "cpu"
#     print(f"Using device: {device}")
    
#     if device == "cpu":
#         print("WARNING: Running on CPU - this will be very slow!")
#         response = input("Continue? (y/n): ")
#         if response.lower() != 'y':
#             print("Exiting...")
#             return
    
#     # Initialize model
#     vqa = QwenVQAInference(model_name=MODEL_NAME, device=device, cache_dir=CACHE_DIR)
    
#     # Run inference on clean samples
#     clean_results = vqa.batch_inference(
#         clean_samples,
#         output_file=f"{OUTPUT_DIR}/vqa_results_clean.jsonl",
#         probe_label="clean"
#     )
    
#     # Run inference on noise samples
#     noise_results = vqa.batch_inference(
#         noise_samples,
#         output_file=f"{OUTPUT_DIR}/vqa_results_noise.jsonl",
#         probe_label="noise"
#     )
    
#     # Step 3: Evaluate
#     print("\n" + "="*80)
#     print("STEP 3: EVALUATION")
#     print("="*80)
    
#     clean_stats = evaluate_predictions(f"{OUTPUT_DIR}/vqa_results_clean.jsonl")
#     noise_stats = evaluate_predictions(f"{OUTPUT_DIR}/vqa_results_noise.jsonl")
    
#     # Save statistics
#     stats_summary = {
#         'clean': clean_stats,
#         'noise': noise_stats,
#         'comparison': {
#             'accuracy_drop': clean_stats['accuracy'] - noise_stats['accuracy'],
#             'clean_accuracy': clean_stats['accuracy'],
#             'noise_accuracy': noise_stats['accuracy'],
#         }
#     }
    
#     with open(f"{OUTPUT_DIR}/evaluation_summary.json", 'w') as f:
#         json.dump(stats_summary, f, indent=2)
    
#     print("\n" + "="*80)
#     print("PIPELINE COMPLETE!")
#     print("="*80)
#     print(f"\nOutput files in '{OUTPUT_DIR}/':")
#     print("  - sampled_clean.jsonl           (500 sampled clean questions)")
#     print("  - sampled_noise.jsonl           (500 sampled noise questions)")
#     print("  - vqa_results_clean.jsonl       (Clean predictions)")
#     print("  - vqa_results_noise.jsonl       (Noise predictions)")
#     print("  - evaluation_summary.json       (Accuracy statistics)")
#     print()
#     print(f"Accuracy Comparison:")
#     print(f"  Clean: {clean_stats['accuracy']:.2f}%")
#     print(f"  Noise: {noise_stats['accuracy']:.2f}%")
#     print(f"  Drop:  {stats_summary['comparison']['accuracy_drop']:.2f}%")
#     print()


# if __name__ == "__main__":
#     main()


import json
import random
from pathlib import Path
from typing import List, Dict, Tuple
import torch
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
from PIL import Image
from tqdm import tqdm
import os

class VQADatasetSampler:
    """Sample clean and noise pairs from dataset"""
    
    def __init__(self, dataset_path: str, random_seed: int = 42):
        self.dataset_path = Path(dataset_path)
        self.random_seed = random_seed
        random.seed(random_seed)
        
    def load_dataset(self) -> List[Dict]:
        """Load all questions from JSONL file"""
        print("Loading dataset...")
        data = []
        with open(self.dataset_path, 'r') as f:
            for line in f:
                if line.strip():
                    data.append(json.loads(line))
        print(f"Loaded {len(data)} total questions")
        return data
    
    def group_by_pairs(self, data: List[Dict]) -> Dict[str, Dict]:
        """Group clean and noise pairs together"""
        print("Grouping clean/noise pairs...")
        pairs = {}
        
        for item in data:
            question_id = item['question_id']
            
            if question_id.endswith('_clean'):
                base_id = question_id[:-6]
            elif question_id.endswith('_noise'):
                base_id = question_id[:-6]
            else:
                print(f"Warning: Unknown format for {question_id}")
                continue
            
            if base_id not in pairs:
                pairs[base_id] = {}
            
            pairs[base_id][item['probe_label']] = item
        
        complete_pairs = {k: v for k, v in pairs.items() if 'clean' in v and 'noise' in v}
        
        print(f"Found {len(complete_pairs)} complete clean/noise pairs")
        return complete_pairs
    
    def sample_pairs(self, pairs: Dict[str, Dict], n_samples: int = 500) -> Tuple[List[Dict], List[Dict]]:
        """Sample n random pairs and separate into clean and noise lists"""
        print(f"Sampling {n_samples} random pairs...")
        
        if len(pairs) < n_samples:
            print(f"WARNING: Only {len(pairs)} pairs available, sampling all")
            n_samples = len(pairs)
        
        sampled_base_ids = random.sample(list(pairs.keys()), n_samples)
        
        clean_samples = []
        noise_samples = []
        
        for base_id in sampled_base_ids:
            clean_samples.append(pairs[base_id]['clean'])
            noise_samples.append(pairs[base_id]['noise'])
        
        print(f"✓ Sampled {len(clean_samples)} clean and {len(noise_samples)} noise questions")
        return clean_samples, noise_samples
    
    def save_samples(self, clean_samples: List[Dict], noise_samples: List[Dict], 
                     output_dir: str = "sampled_data"):
        """Save sampled data for reference"""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        with open(output_path / 'sampled_clean.jsonl', 'w') as f:
            for item in clean_samples:
                f.write(json.dumps(item) + '\n')
        
        with open(output_path / 'sampled_noise.jsonl', 'w') as f:
            for item in noise_samples:
                f.write(json.dumps(item) + '\n')
        
        print(f"✓ Saved samples to {output_dir}/")


class QwenVQAInference:
    """Run Qwen2.5-VL inference on sampled questions"""
    
    # System prompt for structured JSON output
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
    
    def __init__(self, model_name: str = "Qwen/Qwen2.5-VL-3B-Instruct", device: str = "cuda", cache_dir: str = None):
        print(f"Loading model: {model_name}")
        self.device = device
        self.model_name = model_name
        
        load_kwargs = {
            'torch_dtype': torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            'device_map': "auto"
        }
        
        if cache_dir:
            load_kwargs['cache_dir'] = cache_dir
            print(f"Using cache directory: {cache_dir}")
        
        try:
            print("Loading model (this may take a few minutes on first run)...")
            self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                model_name,
                **load_kwargs
            )
            
            self.processor = AutoProcessor.from_pretrained(
                model_name,
                cache_dir=cache_dir if cache_dir else None
            )
            
            print("✓ Model loaded successfully")
            
        except OSError as e:
            print(f"\n✗ Error loading model: {e}")
            print("\nPossible solutions:")
            print("1. Clear the cache: python fix_cache.py")
            print("2. Check disk space: df -h")
            print("3. Try with a custom cache directory")
            raise
    
    def prepare_messages(self, question: str, image_path: str) -> List[Dict]:
        """Prepare messages for Qwen VL format with system prompt"""
        messages = [
            {
                "role": "system",
                "content": self.SYSTEM_PROMPT
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "image": image_path,
                    },
                    {
                        "type": "text",
                        "text": question
                    },
                ],
            }
        ]
        return messages
    
    def parse_json_response(self, response_text: str) -> List:
        """Parse JSON response and extract data as flat list"""
        try:
            response_text = response_text.strip()
            
            # Remove markdown code blocks if present
            if response_text.startswith("```"):
                response_text = response_text.replace("```json", "").replace("```", "").strip()
            
            # Parse JSON
            parsed = json.loads(response_text)
            
            # Extract and flatten data
            if "data" in parsed and isinstance(parsed["data"], list):
                data = parsed["data"]
                # Flatten list of lists
                if data and isinstance(data[0], list):
                    return [str(item) for sublist in data for item in sublist]
                return [str(item) for item in data]
            
            return []
            
        except:
            # Fallback: return empty list if parsing fails
            return []
    
    def run_inference(self, question: str, image_path: str) -> str:
        """Run inference on a single question-image pair"""
        try:
            if not Path(image_path).exists():
                return f"ERROR: Image not found at {image_path}"
            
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
            
            # Decode full output and input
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
            
            # Extract generated part
            if len(full_output) > 0 and len(input_text) > 0:
                generated_text = full_output[0]
                prompt_text = input_text[0]
                
                if generated_text.startswith(prompt_text):
                    generated_text = generated_text[len(prompt_text):]
                
                return generated_text.strip()
            else:
                return "ERROR: Empty decode result"
        
        except Exception as e:
            return f"ERROR: {str(e)}"
    
    def batch_inference(self, samples: List[Dict], output_file: str, 
                       probe_label: str) -> List[Dict]:
        """Run inference on all samples and save results"""
        print(f"\n{'='*80}")
        print(f"Running inference on {len(samples)} {probe_label} samples")
        print(f"{'='*80}")
        
        results = []
        
        for idx, item in enumerate(tqdm(samples, desc=f"Processing {probe_label}")):
            question = item['question']
            image_path = item['image_path']
            
            model_response = self.run_inference(question, image_path)
            
            # Parse JSON to extract answer list
            extracted_answer = self.parse_json_response(model_response)
            
            result = {
                "table_id": item['table_id'],
                "question_id": item['question_id'],
                "question": question,
                "golden_answer": item['answer'],
                "model_response": model_response,
                "extracted_answer": extracted_answer,
                "image_path": image_path,
                "probe_label": probe_label,
                "sample_index": idx,
            }
            
            results.append(result)
            
            if (idx + 1) % 50 == 0:
                self._save_results(results, output_file)
                print(f"  ✓ Saved checkpoint at {idx + 1} samples")
        
        self._save_results(results, output_file)
        print(f"✓ Completed! Results saved to {output_file}")
        
        return results
    
    def _save_results(self, results: List[Dict], output_file: str):
        """Save results to JSONL file"""
        with open(output_file, 'w') as f:
            for result in results:
                f.write(json.dumps(result) + '\n')


def evaluate_predictions(results_file: str) -> Dict:
    """Evaluate model predictions against ground truth"""
    print(f"\nEvaluating predictions from {results_file}...")
    
    with open(results_file, 'r') as f:
        results = [json.loads(line) for line in f]
    
    total = len(results)
    correct = 0
    errors = 0
    
    for result in results:
        if result['model_response'].startswith('ERROR:'):
            errors += 1
            continue
        
        golden = result['golden_answer']
        extracted = result.get('extracted_answer', [])
        
        # Check if any golden answer matches any extracted answer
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
    
    stats = {
        'total': total,
        'correct': correct,
        'errors': errors,
        'accuracy': accuracy,
        'error_rate': error_rate,
    }
    
    print(f"\nResults:")
    print(f"  Total samples: {total}")
    print(f"  Correct: {correct}")
    print(f"  Errors: {errors}")
    print(f"  Accuracy: {accuracy:.2f}%")
    print(f"  Error rate: {error_rate:.2f}%")
    
    return stats


def main():
    """Main pipeline"""
    print("\n" + "="*80)
    print("VQA PIPELINE: SAMPLING & INFERENCE")
    print("="*80)
    
    DATASET_PATH = "/teamspace/studios/this_studio/noise_vs_clean/noise_clean_pairing_probe.jsonl"
    OUTPUT_DIR = "/teamspace/studios/this_studio/500_cln_nois_/vqa_results"
    RANDOM_SEED = 42
    N_SAMPLES = 500
    MODEL_NAME = "Qwen/Qwen2.5-VL-3B-Instruct"
    CACHE_DIR = None
    
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
    
    print("\n" + "="*80)
    print("STEP 1: SAMPLING DATA")
    print("="*80)
    
    sampler = VQADatasetSampler(DATASET_PATH, random_seed=RANDOM_SEED)
    data = sampler.load_dataset()
    pairs = sampler.group_by_pairs(data)
    clean_samples, noise_samples = sampler.sample_pairs(pairs, n_samples=N_SAMPLES)
    sampler.save_samples(clean_samples, noise_samples, output_dir=OUTPUT_DIR)
    
    print("\n" + "="*80)
    print("STEP 2: RUNNING INFERENCE")
    print("="*80)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    if device == "cpu":
        print("WARNING: Running on CPU - this will be very slow!")
        response = input("Continue? (y/n): ")
        if response.lower() != 'y':
            print("Exiting...")
            return
    
    vqa = QwenVQAInference(model_name=MODEL_NAME, device=device, cache_dir=CACHE_DIR)
    
    clean_results = vqa.batch_inference(
        clean_samples,
        output_file=f"{OUTPUT_DIR}/vqa_results_clean.jsonl",
        probe_label="clean"
    )
    
    noise_results = vqa.batch_inference(
        noise_samples,
        output_file=f"{OUTPUT_DIR}/vqa_results_noise.jsonl",
        probe_label="noise"
    )
    
    print("\n" + "="*80)
    print("STEP 3: EVALUATION")
    print("="*80)
    
    clean_stats = evaluate_predictions(f"{OUTPUT_DIR}/vqa_results_clean.jsonl")
    noise_stats = evaluate_predictions(f"{OUTPUT_DIR}/vqa_results_noise.jsonl")
    
    stats_summary = {
        'clean': clean_stats,
        'noise': noise_stats,
        'comparison': {
            'accuracy_drop': clean_stats['accuracy'] - noise_stats['accuracy'],
            'clean_accuracy': clean_stats['accuracy'],
            'noise_accuracy': noise_stats['accuracy'],
        }
    }
    
    with open(f"{OUTPUT_DIR}/evaluation_summary.json", 'w') as f:
        json.dump(stats_summary, f, indent=2)
    
    print("\n" + "="*80)
    print("PIPELINE COMPLETE!")
    print("="*80)
    print(f"\nOutput files in '{OUTPUT_DIR}/':")
    print("  - sampled_clean.jsonl")
    print("  - sampled_noise.jsonl")
    print("  - vqa_results_clean.jsonl")
    print("  - vqa_results_noise.jsonl")
    print("  - evaluation_summary.json")
    print()
    print(f"Accuracy Comparison:")
    print(f"  Clean: {clean_stats['accuracy']:.2f}%")
    print(f"  Noise: {noise_stats['accuracy']:.2f}%")
    print(f"  Drop:  {stats_summary['comparison']['accuracy_drop']:.2f}%")
    print()


if __name__ == "__main__":
    main()