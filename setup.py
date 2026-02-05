from __future__ import annotations

from pathlib import Path

from setuptools import find_packages, setup


def get_requirements(file_path: str) -> list[str]:
    """
    Parse a requirements file into a list suitable for setup(install_requires=...).

    We intentionally skip editable install lines like `-e .` to avoid recursion.
    """
    req_path = Path(__file__).parent / file_path
    requirements: list[str] = []
    for line in req_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line == "-e .":
            continue
        requirements.append(line)
    return requirements


setup(
    name="generative-ai-project",
    version="0.0.0",
    author="Hrishabh",
    author_email="hrishabh14122004@gmail.com",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    install_requires=get_requirements("requirements.txt"),
)