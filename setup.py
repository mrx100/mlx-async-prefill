from setuptools import setup, find_packages

setup(
    name="mlx-async-prefill",
    version="0.1.0",
    description="Pipelined KV-cache quantization for MLX models",
    author="mrx100",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[
        "mlx>=0.31.0",
        "mlx-lm>=0.20.0",
    ],
    extras_require={
        "turboquant": [
            "turboquant-mlx @ git+https://github.com/mrx100/turboquant-mlx.git",
        ],
    },
    entry_points={
        "console_scripts": [
            "mlx-async-benchmark=benchmark:main",
        ],
    },
)
