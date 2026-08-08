import json
import tempfile
from pathlib import Path
import pytest
import torch

from src.ragstack.finetuning import (
    DatasetPreparator,
    FineTuningConfig,
    TrainingArgs,
    LoRAInstructionTuner,
    ModelEvaluator,
    CatastrophicForgettingDetector,
)


@pytest.fixture
def sample_instruction_data():
    """Create sample instruction data."""
    return [
        {
            "instruction": "Summarize",
            "input": "Long text here",
            "output": "Summary",
            "system_prompt": "You are helpful",
        },
        {
            "instruction": "Translate",
            "input": "Hello",
            "output": "Hola",
            "system_prompt": "You are a translator",
        },
        {
            "instruction": "Explain",
            "input": "What is AI?",
            "output": "AI is...",
            "system_prompt": "You are educational",
        },
    ]


@pytest.fixture
def sample_dpo_data():
    """Create sample DPO data."""
    return [
        {
            "prompt": "Summarize: text",
            "chosen": "Good summary",
            "rejected": "Bad summary",
        },
        {
            "prompt": "Translate: hello",
            "chosen": "Hola",
            "rejected": "Bonjour",
        },
    ]


@pytest.fixture
def temp_data_dir(sample_instruction_data, sample_dpo_data):
    """Create temporary directory with sample data."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)

        # Write instruction data
        instruction_path = tmpdir / "instructions.jsonl"
        with open(instruction_path, "w") as f:
            for sample in sample_instruction_data:
                f.write(json.dumps(sample) + "\n")

        # Write DPO data
        dpo_path = tmpdir / "dpo.jsonl"
        with open(dpo_path, "w") as f:
            for sample in sample_dpo_data:
                f.write(json.dumps(sample) + "\n")

        yield tmpdir


class TestDatasetPreparator:
    """Test dataset preparation."""

    def test_load_jsonl(self, temp_data_dir, sample_instruction_data):
        """Test loading JSONL."""
        preparator = DatasetPreparator()
        path = temp_data_dir / "instructions.jsonl"

        data = preparator.load_jsonl(str(path))

        assert len(data) == len(sample_instruction_data)
        assert data[0]["instruction"] == "Summarize"

    def test_validate_instruction_format(self, preparator, sample_instruction_data):
        """Test instruction format validation."""
        assert preparator.validate_instruction_format(sample_instruction_data)

    def test_validate_instruction_format_missing_field(self, preparator):
        """Test validation fails on missing field."""
        invalid_data = [{"instruction": "Test"}]  # Missing required 'output'
        assert not preparator.validate_instruction_format(invalid_data)

    def test_validate_dpo_format(self, preparator, sample_dpo_data):
        """Test DPO format validation."""
        assert preparator.validate_dpo_format(sample_dpo_data)

    def test_split_dataset(self, preparator, sample_instruction_data):
        """Test dataset splitting."""
        train, eval_data = preparator.split_dataset(sample_instruction_data, train_ratio=0.67)

        assert len(train) == 2
        assert len(eval_data) == 1
        assert len(train) + len(eval_data) == len(sample_instruction_data)

    def test_create_golden_set(self, preparator, sample_instruction_data):
        """Test golden set creation."""
        golden = preparator.create_golden_set(sample_instruction_data, ratio=0.33)

        assert len(golden) == 1
        assert golden[0]["instruction"] == "Summarize"

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_prepare_instruction_dataset(self, preparator, temp_data_dir):
        """Test instruction dataset preparation."""
        path = temp_data_dir / "instructions.jsonl"
        data = preparator.load_jsonl(str(path))

        train_dataset, eval_dataset = preparator.prepare_instruction_dataset(
            data, max_length=128
        )

        assert len(train_dataset) > 0
        assert len(eval_dataset) > 0

        # Test getting an item
        item = train_dataset[0]
        assert "input_ids" in item
        assert "attention_mask" in item
        assert "labels" in item


class TestFineTuningConfig:
    """Test fine-tuning configuration."""

    def test_default_config(self):
        """Test default configuration."""
        config = FineTuningConfig(model_name="test-model")

        assert config.lora_r == 8
        assert config.lora_alpha == 16
        assert config.lora_dropout == 0.05

    def test_custom_config(self):
        """Test custom configuration."""
        config = FineTuningConfig(
            model_name="test-model",
            lora_r=16,
            lora_alpha=32,
            target_modules=["q_proj", "v_proj", "o_proj"],
        )

        assert config.lora_r == 16
        assert len(config.target_modules) == 3


class TestTrainingArgs:
    """Test training arguments."""

    def test_default_args(self):
        """Test default training arguments."""
        args = TrainingArgs()

        assert args.num_train_epochs == 3
        assert args.per_device_train_batch_size == 4
        assert args.learning_rate == 2e-4

    def test_custom_args(self):
        """Test custom training arguments."""
        args = TrainingArgs(
            num_train_epochs=5,
            per_device_train_batch_size=8,
            learning_rate=1e-4,
        )

        assert args.num_train_epochs == 5
        assert args.per_device_train_batch_size == 8
        assert args.learning_rate == 1e-4


class TestModelEvaluator:
    """Test model evaluation."""

    def test_evaluator_creation(self):
        """Test evaluator initialization."""
        evaluator = ModelEvaluator("gpt2")

        assert evaluator.model_name == "gpt2"
        assert evaluator.tokenizer is not None

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_generate_text(self):
        """Test text generation."""
        evaluator = ModelEvaluator("gpt2", device="cpu")
        model = evaluator.load_model()

        prompt = "The future of AI is"
        generated = evaluator.generate_text(
            model, prompt, max_length=30, temperature=0.5
        )

        assert isinstance(generated, str)
        assert len(generated) > len(prompt)


class TestCatastrophicForgettingDetector:
    """Test catastrophic forgetting detection."""

    def test_detector_creation(self):
        """Test detector initialization."""
        detector = CatastrophicForgettingDetector("gpt2")

        assert detector.model_name == "gpt2"
        assert detector.tokenizer is not None

    def test_detect_forgetting_no_reference(self):
        """Test forgetting detection without reference."""
        detector = CatastrophicForgettingDetector("gpt2")

        # Should handle gracefully when no reference model
        assert detector.reference_embeddings == {}


@pytest.fixture
def preparator():
    """Create dataset preparator."""
    return DatasetPreparator("gpt2")


# Integration tests
@pytest.mark.integration
class TestIntegration:
    """Integration tests for the full pipeline."""

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_end_to_end_pipeline(self, temp_data_dir):
        """Test end-to-end pipeline."""
        from src.ragstack.finetuning import FineTuningPipeline

        config = FineTuningConfig(
            model_name="gpt2",
            lora_r=4,
        )

        args = TrainingArgs(
            output_dir=str(temp_data_dir / "outputs"),
            num_train_epochs=1,
            per_device_train_batch_size=2,
            eval_steps=1,
            save_steps=1,
        )

        pipeline = FineTuningPipeline(
            "gpt2",
            output_dir=str(temp_data_dir / "outputs"),
            lora_config=config,
            training_args=args,
        )

        assert pipeline is not None
        assert pipeline.lora_config.lora_r == 4


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
