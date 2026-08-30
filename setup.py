from setuptools import setup, find_packages

with open("README.md", "r") as fh:
    long_description = fh.read()

setup(
    name='hklearn',
    version='0.26',
    packages=find_packages(exclude=['tests', 'tests.*']),
    install_requires=['numpy', 'scikit-learn', 'scipy', 'natsort', 'dill', 'hylite'],
    url='https://github.com/samthiele/hklearn',
    license='MIT',
    author='Sam Thiele',
    author_email='s.thiele@hzdr.de',
    description='Machine learning tools for hyperspectral mapping',
    long_description=long_description,
    long_description_content_type='text/markdown',
    python_requires='>=3.8',
    project_urls={
        'Documentation': 'https://samthiele.github.io/hklearn/hklearn.html',
        'Source': 'https://github.com/samthiele/hklearn',
    },
)
