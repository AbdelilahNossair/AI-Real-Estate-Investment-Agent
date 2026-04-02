from setuptools import setup, find_packages

setup(
    name="addoha-investment-agent",
    version="1.0.0",
    description="AI Investment Decision Agent for Addoha Real Estate",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "scikit-learn>=1.4.0",
        "xgboost>=2.0.0",
        "lightgbm>=4.3.0",
        "numpy>=1.26.0",
        "pandas>=2.2.0",
        "scipy>=1.12.0",
        "joblib>=1.3.0",
        "pydantic>=2.6.0",
        "click>=8.1.0",
        "rich>=13.7.0",
        "streamlit>=1.32.0",
        "plotly>=5.19.0",
        "matplotlib>=3.8.0",
        "seaborn>=0.13.0",
    ],
    entry_points={
        "console_scripts": [
            "addoha=addoha.interface.cli:main",
        ],
    },
)
