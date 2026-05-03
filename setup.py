from setuptools import setup, find_packages

setup(
    name="autoinfer",
    version="1.0.0",
    packages=find_packages(),
    install_requires=[
        "onnxruntime>=1.16.0",
        "onnx>=1.14.0",
        "numpy>=1.24.0",
        "click>=8.1.0",
        "rich>=13.0.0",
        "psutil>=5.9.0",
        "scikit-learn>=1.3.0",
        "pandas>=2.0.0",
        "onnxconverter-common>=1.13.0",
    ],
    extras_require={
        "torch": ["torch>=2.0.0", "torchvision>=0.15.0"],
    },
    entry_points={
        "console_scripts": [
            "autoinfer=autoinfer.cli.commands:cli",
        ],
    },
    python_requires=">=3.9",
)
