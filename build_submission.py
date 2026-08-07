"""
Phase 0.4 & 4.3 — Submission Builder (build_submission.py)
Packages agent.py, deck.csv, and src/ into submission.tar.gz for Kaggle upload.
"""

import tarfile
import os


def build_submission(output_filename="submission.tar.gz"):
    root_dir = os.path.dirname(os.path.abspath(__file__))
    files_to_include = [
        ("agent.py", "agent.py"),
        ("deck.csv", "deck.csv"),
    ]

    src_dir = os.path.join(root_dir, "src")

    archive_path = os.path.join(root_dir, output_filename)
    print(f"Building submission archive: {archive_path}")

    with tarfile.open(archive_path, "w:gz") as tar:
        for local_file, arc_name in files_to_include:
            full_path = os.path.join(root_dir, local_file)
            if os.path.exists(full_path):
                tar.add(full_path, arcname=arc_name)
                print(f"  + Added {local_file} -> {arc_name}")
            else:
                print(f"  ⚠️ Warning: missing required file {local_file}")

        if os.path.exists(src_dir):
            for root, dirs, files in os.walk(src_dir):
                for file in files:
                    if file.endswith(".py") and not file.startswith("."):
                        full_path = os.path.join(root, file)
                        rel_path = os.path.relpath(full_path, root_dir)
                        tar.add(full_path, arcname=rel_path)
                        print(f"  + Added {rel_path}")

    print(f"[OK] Submission build successful! File size: {os.path.getsize(archive_path)} bytes.")
    return archive_path


if __name__ == "__main__":
    build_submission()
