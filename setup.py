from setuptools import setup

setup(
    name='hklearn',
    version='0.25',
    packages=['tests', 'hklearn', 'hklearn.estimators', 'hklearn.transforms'],
    install_requires=['numpy', 'scikit-learn', 'scipy', 'natsort', 'dill', 'hylite'],
    url='',
    license='',
    author='Sam Thiele',
    author_email='s.thiele@hzdr.de',
    description='Machine learning tools for hyperspectral mapping'
)
