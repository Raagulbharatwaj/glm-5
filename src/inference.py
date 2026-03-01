import os
import time
import logging
import yaml
from typing import List, Dict, Any, Optional

try:
    from vllm import LLM, SamplingParams
    VLLM_AVAILABLE = True
except ImportError:
    VLLM_AVAILABLE = False
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import torch

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger("GLM-5-Inference")

class GLMInferenceEngine:
    def __init__(self, config_path: str, use_test_model: bool = False):
        """
        Initialize the inference engine for GLM-5.
        
        Args:
            config_path: Path to the YAML configuration file.
            use_test_model: Whether to use the small test model for validation.
        """
        self.config = self._load_config(config_path)
        self.model_cfg = self.config['test_model'] if use_test_model else self.config['model']
        
        logger.info(f"Initializing engine with model: {self.model_cfg['model_id']}")
        
        if VLLM_AVAILABLE:
            self._init_vllm()
        else:
            logger.warning("vLLM not available or failed to load. Falling back to Transformers.")
            self._init_transformers()

    def _init_vllm(self):
        try:
            from vllm import LLM, SamplingParams
            self.llm = LLM(
                model=self.model_cfg['model_id'],
                trust_remote_code=self.model_cfg.get('trust_remote_code', True),
                quantization=self.model_cfg.get('quantization'),
                tensor_parallel_size=self.model_cfg.get('tensor_parallel_size', 1),
                gpu_memory_utilization=self.model_cfg.get('gpu_memory_utilization', 0.9),
                max_model_len=self.model_cfg.get('max_model_len', 8192)
            )
            self.sampling_params = SamplingParams(
                temperature=self.config['inference'].get('temperature', 0.2),
                top_p=self.config['inference'].get('top_p', 0.95),
                max_tokens=self.config['inference'].get('max_tokens', 1024)
            )
            self.engine_type = "vllm"
            logger.info("vLLM engine initialized successfully.")
        except Exception as e:
            logger.error(f"vLLM initialization failed: {e}. Trying Transformers fallback.")
            self._init_transformers()

    def _init_transformers(self):
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            model_id = self.model_cfg['model_id']
            self.tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
            
            # Handle quantization for fallback
            load_kwargs = {
                "device_map": "auto",
                "trust_remote_code": True,
                "torch_dtype": torch.float16 if torch.cuda.is_available() else torch.float32
            }
            
            quant = self.model_cfg.get('quantization')
            if quant == "awq" or quant == "gptq" or quant == "4bit":
                load_kwargs["load_in_4bit"] = True
            elif quant == "8bit":
                load_kwargs["load_in_8bit"] = True
                
            self.model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
            self.engine_type = "transformers"
            logger.info("Transformers engine initialized successfully.")
        except Exception as e:
            logger.error(f"Transformers initialization failed: {e}")
            raise

    def _load_config(self, path: str) -> Dict[str, Any]:
        with open(path, 'r') as f:
            return yaml.safe_load(f)

    def generate(self, prompts: List[str]) -> List[Dict[str, Any]]:
        """
        Generate code completions for the given prompts.
        """
        start_time = time.time()
        logger.info(f"Starting generation using {self.engine_type}...")
        
        results = []
        total_tokens = 0
        
        try:
            if self.engine_type == "vllm":
                outputs = self.llm.generate(prompts, self.sampling_params)
                for output in outputs:
                    generated_text = output.outputs[0].text
                    num_tokens = len(output.outputs[0].token_ids)
                    total_tokens += num_tokens
                    results.append({
                        "prompt": output.prompt,
                        "generated_code": generated_text,
                        "tokens_generated": num_tokens
                    })
            else:
                for prompt in prompts:
                    inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
                    with torch.no_grad():
                        output_ids = self.model.generate(
                            **inputs,
                            max_new_tokens=self.config['inference'].get('max_tokens', 1024),
                            temperature=self.config['inference'].get('temperature', 0.2),
                            top_p=self.config['inference'].get('top_p', 0.95),
                            do_sample=True
                        )
                    generated_text = self.tokenizer.decode(output_ids[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
                    num_tokens = len(output_ids[0]) - inputs.input_ids.shape[1]
                    total_tokens += num_tokens
                    results.append({
                        "prompt": prompt,
                        "generated_code": generated_text,
                        "tokens_generated": num_tokens
                    })
            
            duration = time.time() - start_time
            tokens_per_sec = total_tokens / duration if duration > 0 else 0
            logger.info(f"Generation completed in {duration:.2f}s ({tokens_per_sec:.2f} tokens/sec)")
            
            return results
            
        except Exception as e:
            logger.error(f"Error during generation: {str(e)}")
            raise

if __name__ == "__main__":
    # Smoke test logic
    import sys
    config_file = os.path.join(os.path.dirname(__file__), "..", "configs", "model_config.yaml")
    
    # Check if we should use the test model (default to True for local environment)
    use_test = True if "--test" in sys.argv or os.environ.get("SMOKE_TEST") == "1" else False
    
    try:
        engine = GLMInferenceEngine(config_file, use_test_model=use_test)
        test_prompts = ["def fibonacci(n):", "class DatabaseConnector:"]
        results = engine.generate(test_prompts)
        for res in results:
            print(f"\n--- PROMPT: {res['prompt']} ---\n{res['generated_code']}\n")
    except Exception as e:
        print(f"Execution failed: {e}")
