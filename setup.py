"""Package setup for ganllm."""

from setuptools import find_packages, setup

setup(
    name="ganllm",
    version="0.1.0",
    description="Adversarial GRPO Refinement Framework for human-like text generation",
    packages=find_packages(exclude=["tests*"]),
    python_requires=">=3.9",
    install_requires=[
        "torch>=2.0",
        "transformers>=4.35",
        "numpy>=1.24",
    ],
)
