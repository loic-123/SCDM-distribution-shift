from setuptools import setup, find_packages

setup(
    name="mssd",
    version="0.1.0",
    description="Multi-Scale Sequential Shift Detector",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[
        "numpy>=1.24",
        "scipy>=1.10",
        "scikit-learn>=1.2",
        "pandas>=1.5",
        "matplotlib>=3.7",
        "seaborn>=0.12",
        "tqdm>=4.65",
    ],
    extras_require={
        "baselines": ["alibi-detect[torch]>=0.11", "torch>=2.0"],
        "datasets": ["folktables>=0.0.11"],
        "notebooks": ["jupyter>=1.0"],
    },
)
