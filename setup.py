"""
Quick setup + dependency check script.
Run: python setup.py
"""
import subprocess
import sys
import os


def install(packages):
    subprocess.check_call([sys.executable, "-m", "pip", "install", *packages])


def check_rdkit():
    try:
        from rdkit import Chem
        print("[OK] RDKit available")
        return True
    except ImportError:
        print("[MISSING] RDKit — installing rdkit-pypi...")
        install(["rdkit-pypi"])
        return True


def check_all():
    deps = [
        ("numpy", "numpy"),
        ("pandas", "pandas"),
        ("sklearn", "scikit-learn"),
        ("xgboost", "xgboost"),
        ("shap", "shap"),
        ("streamlit", "streamlit"),
        ("matplotlib", "matplotlib"),
        ("seaborn", "seaborn"),
        ("plotly", "plotly"),
        ("imblearn", "imbalanced-learn"),
        ("tqdm", "tqdm"),
        ("joblib", "joblib"),
    ]
    missing = []
    for import_name, pkg_name in deps:
        try:
            __import__(import_name)
            print(f"[OK] {pkg_name}")
        except ImportError:
            print(f"[MISSING] {pkg_name}")
            missing.append(pkg_name)

    if missing:
        print(f"\nInstalling: {missing}")
        install(missing)

    check_rdkit()

    print("\n" + "="*50)
    print("Setup complete!")
    print("="*50)
    print("\nNext steps:")
    print("1. Download Tox21 dataset from Kaggle:")
    print("   https://www.kaggle.com/datasets/epicskills/tox21-dataset")
    print("2. Place the CSV file in the data/ folder")
    print("3. Run: python main.py")
    print("4. Run: streamlit run app/streamlit_app.py")


if __name__ == "__main__":
    check_all()
