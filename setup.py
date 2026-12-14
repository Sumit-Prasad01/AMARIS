from setuptools import find_packages, setup

with open("requirements.txt", "r", encoding="utf-8") as f:
    requirements = [
        line.strip() for line in f if line.strip() and not line.lstrip().startswith("#")
    ]

setup(
    name="Autonomous Multi-Agent Research Intelligence System",
    version="0.1",
    author="Sumit Prasad",
    packages=find_packages(include=["api*", "frontend*", "src*"]),
    install_requires=requirements,
)
