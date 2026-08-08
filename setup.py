from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="lora-finetuning-pipeline",
    version="0.1.0",
    author="Fine-Tuning Pipeline Contributors",
    author_email="",
    description="Production-ready fine-tuning pipeline with LoRA, DPO, and catastrophic forgetting prevention",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/Fine-Tuning-Pipeline-with-LoRA",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Software Development :: Libraries :: Python Modules",
    ],
    python_requires=">=3.8",
    install_requires=[
        "torch>=2.0.0",
        "transformers>=4.35.0",
        "peft>=0.7.0",
        "accelerate>=0.24.0",
        "datasets>=2.14.0",
        "tqdm>=4.66.0",
        "numpy>=1.24.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.4.0",
            "pytest-cov>=4.1.0",
            "black>=23.9.0",
            "isort>=5.12.0",
            "mypy>=1.5.0",
        ],
        "train": [
            "accelerate>=0.24.0",
            "bitsandbytes>=0.41.0",
            "tensorboard>=2.14.0",
            "wandb>=0.15.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "finetuning-cli=src.finetuning.cli:main",
        ],
    },
)
