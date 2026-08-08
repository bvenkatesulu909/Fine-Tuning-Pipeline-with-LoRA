# Fine-Tuning Pipeline - Quick Start

Get up and running with LoRA fine-tuning in 5 minutes.

## 1. Install Dependencies

```bash
pip install torch transformers peft datasets tqdm accelerate
```

## 2. Prepare Your Data

Create a JSONL file (`instructions.jsonl`):

```json
{"instruction": "Summarize", "input": "Long text...", "output": "Summary", "system_prompt": "You are helpful"}
{"instruction": "Translate", "input": "Hello", "output": "Hola", "system_prompt": "You are a translator"}
{"instruction": "Explain", "input": "What is AI?", "output": "AI is...", "system_prompt": "You are educational"}
```

## 3. Run CLI Command

### Instruction Tuning

```bash
python -m src.ragstack.finetuning.cli instruction-tuning \
  --model meta-llama/Llama-2-7b-hf \
  --data instructions.jsonl \
  --output ./outputs \
  --epochs 3 \
  --batch-size 4 \
  --lora-r 8
```

### DPO Alignment (after instruction tuning)

Create `dpo.jsonl`:
```json
{"prompt": "Summarize...", "chosen": "Good summary", "rejected": "Bad summary"}
```

```bash
python -m src.ragstack.finetuning.cli dpo-alignment \
  --model meta-llama/Llama-2-7b-hf \
  --data dpo.jsonl \
  --adapter ./outputs/instruction_tuning/lora_adapters \
  --output ./outputs/dpo \
  --epochs 1
```

### Detect Catastrophic Forgetting

```bash
python -m src.ragstack.finetuning.cli detect-forgetting \
  --model meta-llama/Llama-2-7b-hf \
  --adapter ./outputs/instruction_tuning/lora_adapters \
  --golden-set instructions.jsonl \
  --threshold 0.7
```

## 4. Python API

```python
from src.ragstack.finetuning import FineTuningPipeline, FineTuningConfig, TrainingArgs

# Configure
config = FineTuningConfig(
    model_name="meta-llama/Llama-2-7b-hf",
    lora_r=8
)
args = TrainingArgs(
    output_dir="./outputs",
    num_train_epochs=3,
    per_device_train_batch_size=4
)

# Create pipeline
pipeline = FineTuningPipeline(
    "meta-llama/Llama-2-7b-hf",
    lora_config=config,
    training_args=args
)

# Run instruction tuning
result = pipeline.run_instruction_tuning("instructions.jsonl")

# Run DPO
dpo_result = pipeline.run_dpo_alignment("dpo.jsonl")

# Check for forgetting
forgetting = pipeline.evaluate_catastrophic_forgetting(
    "./outputs/instruction_tuning/lora_adapters",
    "instructions.jsonl"
)

print(f"Forgetting detected: {forgetting['is_catastrophic_forgetting']}")
```

## 5. Key Features

| Feature | Details |
|---------|---------|
| **LoRA** | Parameter-efficient tuning (8 vs millions of params) |
| **Instruction Tuning** | Supervised fine-tuning on your data |
| **DPO** | Preference optimization without reward models |
| **Forgetting Detection** | Monitor if model loses original knowledge |
| **Before/After** | Compare base vs fine-tuned models |
| **Golden Set** | Maintain reference samples for safety |

## 6. Performance Tips

- **Start with rank 8**: Grows to 16/32 if needed
- **Batch size 4**: GPU-efficient, increase only if VRAM available
- **Learning rate 2e-4**: Sweet spot for most models
- **1-3 epochs**: More often hurts than helps
- **Use bf16**: Faster with minimal quality loss

```python
args = TrainingArgs(
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,  # Effective batch = 16
    learning_rate=2e-4,
    bf16=True,  # Fast + stable
    warmup_steps=100
)
```

## 7. Monitor Training

Logs saved to `./logs/`. View with tensorboard:

```bash
tensorboard --logdir ./logs
```

Output directory structure:
```
outputs/
├── instruction_tuning/
│   ├── lora_adapters/       ← Use this for inference
│   └── tokenizer/
├── dpo_alignment/
│   └── model/
└── pipeline_config.json
```

## 8. Use Fine-Tuned Model

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# Load base + adapters
base_model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-2-7b-hf")
model = PeftModel.from_pretrained(base_model, "./outputs/instruction_tuning/lora_adapters")
tokenizer = AutoTokenizer.from_pretrained("./outputs/instruction_tuning/tokenizer")

# Generate
inputs = tokenizer("Summarize: ...", return_tensors="pt")
outputs = model.generate(**inputs, max_length=100)
print(tokenizer.decode(outputs[0]))
```

## 9. Common Issues

| Issue | Solution |
|-------|----------|
| OOM | Reduce batch_size, increase gradient_accumulation_steps |
| Slow training | Use smaller max_length (256 instead of 512) |
| Forgetting detected | Increase golden_set ratio, lower learning_rate |
| Model overfits | Increase eval_steps, use warmup_steps |
| Bad results | Check data format, increase num_epochs to 3-5 |

## 10. Dataset Examples

### Instruction Format
```json
{
  "instruction": "Translate to Spanish",
  "input": "Hello world",
  "output": "Hola mundo",
  "system_prompt": "You are a translator"
}
```

### Benchmark Format
```json
{
  "prompt": "Translate to Spanish: Hello",
  "expected_output": "Hola",
  "keywords": ["Hola", "Spanish"]
}
```

### DPO Format
```json
{
  "prompt": "Translate to Spanish: Hello",
  "chosen": "Hola",
  "rejected": "Saludo"
}
```

## Next Steps

- Read [FINETUNING_GUIDE.md](FINETUNING_GUIDE.md) for detailed docs
- Check [examples.py](src/ragstack/finetuning/examples.py) for more examples
- Use CLI help: `python -m src.ragstack.finetuning.cli --help`
- Monitor with TensorBoard while training
- Save best checkpoint (check save_steps in config)

## Support

For issues:
1. Check [FINETUNING_GUIDE.md](FINETUNING_GUIDE.md) Troubleshooting section
2. Enable debug logging: `logging.basicConfig(level=logging.DEBUG)`
3. Review output logs in `./logs/` directory
