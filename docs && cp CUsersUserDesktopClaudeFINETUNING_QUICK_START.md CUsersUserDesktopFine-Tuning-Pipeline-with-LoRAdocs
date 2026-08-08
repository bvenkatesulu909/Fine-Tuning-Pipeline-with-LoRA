# LoRA Fine-Tuning Pipeline Guide

A comprehensive end-to-end fine-tuning pipeline with LoRA, PEFT, Hugging Face, DPO alignment, and catastrophic forgetting detection.

## Features

✅ **LoRA-based fine-tuning** - Parameter-efficient adaptation using Low-Rank Adapters  
✅ **Instruction tuning** - Supervised fine-tuning on instruction-following tasks  
✅ **DPO alignment** - Direct Preference Optimization for preference learning  
✅ **Catastrophic forgetting detection** - Multiple strategies to prevent knowledge loss  
✅ **Before/after evaluation** - Comprehensive benchmarking and comparison  
✅ **Golden set tracking** - Maintain reference samples for consistency checks  
✅ **Fisher Information Matrix** - Elastic Weight Consolidation regularization  
✅ **CLI interface** - Easy command-line usage  

## Installation

### Dependencies

```bash
pip install torch transformers peft datasets tqdm numpy
```

### For training:
```bash
pip install accelerate wandb tensorboard
```

## Architecture

```
FineTuningPipeline/
├── config.py              # Configuration classes
├── dataset.py             # Dataset preparation & validation
├── trainer.py             # LoRA & DPO training
├── evaluator.py           # Model evaluation & forgetting detection
├── pipeline.py            # Main pipeline orchestration
├── cli.py                 # Command-line interface
└── examples.py            # Usage examples
```

## Dataset Format

### Instruction Dataset (JSONL)

```json
{
  "instruction": "Summarize the following text",
  "input": "The quick brown fox jumps over the lazy dog.",
  "output": "A quick brown fox jumps over a lazy dog.",
  "system_prompt": "You are a helpful assistant that summarizes text."
}
```

Required fields:
- `instruction` - The task description
- `output` - The expected model output
- `input` - (Optional) Additional input context
- `system_prompt` - (Optional) System message

### DPO Dataset (JSONL)

```json
{
  "prompt": "Summarize this: The quick brown fox",
  "chosen": "A quick brown fox jumps over a lazy dog.",
  "rejected": "The fox is brown and quick..."
}
```

Required fields:
- `prompt` - The prompt/query
- `chosen` - The preferred model response
- `rejected` - The dispreferred model response

## Usage

### 1. Instruction Tuning

#### Python API

```python
from src.ragstack.finetuning import FineTuningPipeline, FineTuningConfig, TrainingArgs

# Configure LoRA
lora_config = FineTuningConfig(
    model_name="meta-llama/Llama-2-7b-hf",
    lora_r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    target_modules=["q_proj", "v_proj"]
)

# Configure training
training_args = TrainingArgs(
    output_dir="./outputs",
    num_train_epochs=3,
    per_device_train_batch_size=4,
    learning_rate=2e-4,
    warmup_steps=100
)

# Create pipeline
pipeline = FineTuningPipeline(
    "meta-llama/Llama-2-7b-hf",
    output_dir="./outputs",
    lora_config=lora_config,
    training_args=training_args
)

# Run instruction tuning
result = pipeline.run_instruction_tuning(
    instruction_data_path="./data/instructions.jsonl",
    benchmark_data_path="./data/benchmark.jsonl",
    use_golden_set=True
)
```

#### CLI

```bash
python -m src.ragstack.finetuning.cli instruction-tuning \
  --model meta-llama/Llama-2-7b-hf \
  --data ./data/instructions.jsonl \
  --benchmark ./data/benchmark.jsonl \
  --output ./outputs \
  --epochs 3 \
  --batch-size 4 \
  --lora-r 8 \
  --lora-alpha 16
```

### 2. DPO Alignment

#### Python API

```python
# Run DPO alignment after instruction tuning
result = pipeline.run_dpo_alignment(
    dpo_data_path="./data/dpo.jsonl",
    pretrained_adapter_path="./outputs/instruction_tuning/lora_adapters"
)
```

#### CLI

```bash
python -m src.ragstack.finetuning.cli dpo-alignment \
  --model meta-llama/Llama-2-7b-hf \
  --data ./data/dpo.jsonl \
  --adapter ./outputs/instruction_tuning/lora_adapters \
  --output ./outputs/dpo \
  --epochs 1 \
  --beta 0.1
```

### 3. Catastrophic Forgetting Detection

#### Python API

```python
result = pipeline.evaluate_catastrophic_forgetting(
    instruction_tuning_path="./outputs/instruction_tuning/lora_adapters",
    golden_set_path="./data/golden_set.jsonl",
    threshold=0.7
)

print(f"Catastrophic forgetting detected: {result['is_catastrophic_forgetting']}")
print(f"Embedding distance: {result['embedding_distance']:.4f}")
```

#### CLI

```bash
python -m src.ragstack.finetuning.cli detect-forgetting \
  --model meta-llama/Llama-2-7b-hf \
  --adapter ./outputs/instruction_tuning/lora_adapters \
  --golden-set ./data/golden_set.jsonl \
  --threshold 0.7
```

### 4. Before/After Evaluation

#### Python API

```python
comparison = pipeline.run_before_after_evaluation(
    benchmark_data_path="./data/benchmark.jsonl",
    finetuned_adapter_path="./outputs/instruction_tuning/lora_adapters"
)

print("Base model accuracy:", comparison['base_model']['exact_match_rate'])
print("Fine-tuned accuracy:", comparison['finetuned_model']['exact_match_rate'])
print("Improvement:", comparison['improvement']['exact_match'])
```

#### CLI

```bash
python -m src.ragstack.finetuning.cli evaluate \
  --model meta-llama/Llama-2-7b-hf \
  --benchmark ./data/benchmark.jsonl \
  --adapter ./outputs/instruction_tuning/lora_adapters \
  --output ./outputs
```

## Catastrophic Forgetting Prevention

The pipeline implements multiple strategies to prevent knowledge loss:

### 1. Golden Set Tracking

Maintain a reference set of original model outputs:

```python
preparator = DatasetPreparator("meta-llama/Llama-2-7b-hf")
samples = preparator.load_jsonl("data.jsonl")

# Create 5% golden set
golden_set = preparator.create_golden_set(samples, ratio=0.05)
```

### 2. Embedding Distance Monitoring

Track how much hidden representations change:

```python
detector = CatastrophicForgettingDetector("meta-llama/Llama-2-7b-hf")

distance = detector.compute_embedding_distance(model, golden_set)
is_forgetting, distance = detector.detect_forgetting(
    model, 
    golden_set, 
    threshold=0.7  # Adjust based on your needs
)
```

### 3. Fisher Information Matrix (Elastic Weight Consolidation)

Compute importance of parameters for original tasks:

```python
# Compute Fisher Information
fisher = detector.compute_fisher_information(model, golden_set)

# Use in training to regularize important parameters
ewc_loss = detector.compute_ewc_loss(
    model, 
    fisher, 
    reference_params,
    lambda_ewc=0.4
)
```

### 4. Perplexity Tracking

Monitor language modeling performance on golden set:

```python
evaluator = ModelEvaluator("meta-llama/Llama-2-7b-hf")

base_ppl = evaluator.compute_perplexity(base_model, golden_dataset)
finetuned_ppl = evaluator.compute_perplexity(finetuned_model, golden_dataset)

print(f"Base perplexity: {base_ppl:.4f}")
print(f"Fine-tuned perplexity: {finetuned_ppl:.4f}")
```

## Configuration

### LoRA Parameters

```python
FineTuningConfig(
    model_name: str                    # Base model name
    lora_r: int = 8                   # LoRA rank (lower = fewer params)
    lora_alpha: int = 16              # LoRA scaling factor
    lora_dropout: float = 0.05        # Dropout in LoRA layers
    target_modules: List[str]         # Which modules to adapt (q_proj, v_proj, etc.)
    task_type: str = "CAUSAL_LM"      # Task type
    bias: str = "none"                # How to adapt bias
)
```

### Training Parameters

```python
TrainingArgs(
    output_dir: str = "./outputs"
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 4
    per_device_eval_batch_size: int = 8
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-4
    warmup_steps: int = 100
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    
    # Evaluation
    eval_steps: int = 100
    save_steps: int = 100
    save_total_limit: int = 3
    
    # Hardware
    bf16: bool = True
    tf32: bool = True
    
    # DPO specific
    beta: float = 0.1
    loss_type: str = "sigmoid"
)
```

## Examples

### Complete End-to-End Pipeline

```python
from src.ragstack.finetuning.examples import example_end_to_end_pipeline

result = example_end_to_end_pipeline()
```

This runs:
1. Instruction tuning with benchmark evaluation
2. DPO alignment on preference data
3. Catastrophic forgetting detection
4. Before/after model comparison

### Custom Workflow

```python
from src.ragstack.finetuning import (
    FineTuningPipeline, 
    DatasetPreparator,
    FineTuningConfig,
    TrainingArgs
)

# 1. Prepare data
preparator = DatasetPreparator("meta-llama/Llama-2-7b-hf")
instruction_data = preparator.load_jsonl("instructions.jsonl")
train_dataset, eval_dataset = preparator.prepare_instruction_dataset(
    instruction_data
)

# 2. Configure and train
config = FineTuningConfig("meta-llama/Llama-2-7b-hf")
training_args = TrainingArgs(num_train_epochs=3)
pipeline = FineTuningPipeline(
    "meta-llama/Llama-2-7b-hf",
    lora_config=config,
    training_args=training_args
)

# 3. Run pipeline
result = pipeline.run_instruction_tuning("instructions.jsonl")

# 4. Evaluate
from src.ragstack.finetuning import ModelEvaluator
evaluator = ModelEvaluator("meta-llama/Llama-2-7b-hf")
benchmark = evaluator.evaluate_on_benchmark(
    model,
    preparator.load_jsonl("benchmark.jsonl")
)
```

## Output Structure

After running the pipeline, you'll get:

```
outputs/
├── instruction_tuning/
│   ├── lora_adapters/          # LoRA weights
│   ├── tokenizer/               # Tokenizer
│   └── instruction_tuning_result.json
├── dpo_alignment/
│   ├── model/
│   └── dpo_result.json
├── evaluation_result.json       # Before/after comparison
├── forgetting_detection.json    # Forgetting metrics
└── pipeline_config.json         # Configuration used
```

## Best Practices

1. **Start small**: Use LoRA rank 8-16 and test on a subset
2. **Golden set size**: Keep 5-10% of training data for forgetting detection
3. **Monitor metrics**: Track perplexity and embedding distance regularly
4. **Benchmark frequently**: Evaluate before/after on held-out test set
5. **Adjust beta for DPO**: Start at 0.1, increase if model favors rejected more
6. **Use bfloat16**: Faster training on modern GPUs with minimal quality loss
7. **Save checkpoints**: Set `save_steps` to frequently save intermediate models

## Troubleshooting

### Out of Memory

```python
# Reduce batch size
training_args.per_device_train_batch_size = 2

# Increase gradient accumulation
training_args.gradient_accumulation_steps = 8

# Use lower rank LoRA
lora_config.lora_r = 4
```

### Catastrophic Forgetting Detected

```python
# Increase golden set size
golden_set = preparator.create_golden_set(samples, ratio=0.1)

# Reduce learning rate
training_args.learning_rate = 1e-4

# Use Fisher Information regularization
lambda_ewc = 0.4  # Increase if forgetting continues
```

### Training Too Slow

```python
# Reduce sequence length
max_length = 256  # Instead of 512

# Increase batch size (if VRAM allows)
training_args.per_device_train_batch_size = 8

# Use gradient checkpointing
model.config.use_cache = False
```

## References

- [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)
- [DPO: Direct Preference Optimization](https://arxiv.org/abs/2305.18290)
- [Overcoming Catastrophic Forgetting in Neural Networks](https://arxiv.org/abs/1612.00796)
- [PEFT Library Documentation](https://huggingface.co/docs/peft/)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers/)

## License

Same as parent project.
