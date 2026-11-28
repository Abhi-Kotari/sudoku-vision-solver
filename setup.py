from setuptools import setup, find_packages

setup(
    name="sudoku-vision-solver",
    version="1.0.0",
    description="Autonomous Sudoku Grid Scanner, Digit OCR, and Constraint Solver",
    author="Abhi Kotari",
    author_email="abhi.kotari007@gmail.com",
    packages=find_packages(),
    py_modules=["pipeline", "sudoku_detector", "digit_recognizer", "sudoku_solver", "cli", "app", "gui"],
    install_requires=[
        "torch>=2.0.0",
        "torchvision>=0.15.0",
        "opencv-python>=4.7.0",
        "pillow>=9.0.0",
        "numpy>=1.20.0",
        "flask>=2.2.0",
    ],
    entry_points={
        "console_scripts": [
            "sudoku-scan=cli:main",
            "sudoku-gui=gui:main",
            "sudoku-web=app:main",
        ],
    },
    python_requires=">=3.8",
    include_package_data=True,
)
