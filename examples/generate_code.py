import os
import sys
import argparse

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.inference import GLMInferenceEngine

def main():
    parser = argparse.ArgumentParser(description="GLM-5 Code Generation Examples")
    parser.add_argument("--test", action="store_true", help="Use small test model instead of GLM-5")
    parser.add_argument("--prompt", type=str, help="Custom prompt for code generation")
    args = parser.parse_args()

    config_path = os.path.join(os.path.dirname(__file__), "..", "configs", "model_config.yaml")
    
    try:
        engine = GLMInferenceEngine(config_path, use_test_model=args.test)
        
        if args.prompt:
            prompts = [args.prompt]
        else:
            # Diverse code generation prompts
            prompts = [
                "def calculate_area(radius):",
                "// React component for a user profile card",
                "/* SQL query to find top 5 customers by revenue */",
                "class Singleton:\n    _instance = None",
                "def quick_sort(arr):"
            ]
        
        results = engine.generate(prompts)
        
        print("\n" + "="*50)
        print("CODE GENERATION RESULTS")
        print("="*50)
        
        for res in results:
            print(f"\n>>> PROMPT: {res['prompt']}")
            print("-" * 20)
            print(res['generated_code'])
            print("-" * 20)
            print(f"Tokens generated: {res['tokens_generated']}")
            
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()
