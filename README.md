# GLM-5 Coding Model Inference with vLLM

This project provides an optimized inference suite for the **GLM-5** coding model using the **vLLM** framework.

## Project Structure
- `src/`: Core inference engine implementation.
- `configs/`: Model and inference parameter configurations.
- `examples/`: Example scripts for code generation tasks.
- `requirements.txt`: Project dependencies.

## Hardware Requirements
**CRITICAL WARNING:** GLM-5 is a massive model (744B total / 40B active parameters).
- **VRAM:** 
  - Full Precision: ~1.5TB+ VRAM (Multi-node H100/A100 cluster)
  - FP8 Quantized: ~800GB+ VRAM
  - 4-bit Quantized: ~400GB+ VRAM
- **GPU:** NVIDIA GPUs with high VRAM (H100, A100, H200 recommended).
- **OS:** Linux (vLLM officially supports Linux; Windows users should use WSL2).

## Installation
1. Ensure you have a compatible Linux environment or WSL2.
2. Create a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage
### Running GLM-5 Inference
To run the main inference engine with GLM-5 (requires high-end hardware):
```bash
python examples/generate_code.py
```

### Local Testing (Smoke Test)
If you are on a consumer GPU (like GTX 1650 4GB), you can run a smoke test using a much smaller model (Qwen-0.5B) to verify the pipeline logic:
```bash
python examples/generate_code.py --test
```

## Configuration
Modify `configs/model_config.yaml` to adjust:
- `model_id`: HuggingFace model identifier.
- `quantization`: Quantization method (fp8, awq, gptq).
- `tensor_parallel_size`: Number of GPUs to split the model across.
- `temperature`, `top_p`, `max_tokens`: Inference parameters.

## Metrics
The inference engine logs:
- Initialization status.
- Generation duration.
- Throughput (tokens/sec).
- Token counts per request.
