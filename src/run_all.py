import subprocess
import sys

commands = [
    [sys.executable, "src/chunk_text.py"],
    [sys.executable, "src/embed_store.py"],
    [sys.executable, "src/search_milvus.py"],
    [sys.executable, "-m", "streamlit", "run", "src/app.py"],
]

for cmd in commands:
    print("\n>>> Running:", " ".join(cmd))
    result = subprocess.run(cmd)
    if result.returncode != 0:
        print(f"\nStopped because command failed: {' '.join(cmd)}")
        sys.exit(result.returncode)