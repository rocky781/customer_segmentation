from setuptools import setup, find_packages

setup(
    name='customer-segmentation',
    version='1.0.0',
    description='Customer Segmentation using K-Means Clustering',
    author='Rakesh_A_RATHINAM_ARTS',
    packages=find_packages(),
    install_requires=[
        'pandas',
        'numpy',
        'scikit-learn',
        'matplotlib',
        'joblib',
    ],
    python_requires='>=3.7',
    entry_points={
        'console_scripts': [
            'customer-segmentation=main:main',
        ],
    },
)
