import json
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "kaggle"

OUT = DATA_DIR / "kaggle_dataset.jsonl"
OUT.parent.mkdir(parents=True, exist_ok=True)

INPUT_FILE = DATA_DIR / "kaggle_dataset.csv"

def convert_csv_to_jsonl(input_path, output_path):
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    with open(input_path, mode="r", encoding="cp1252") as csv_file, \
         open(output_path, mode="w", encoding="utf-8") as jsonl_file:
        
        reader = csv.DictReader(csv_file)

        for row in reader:
            json_obj = {
                "question": row.get("Question", "").strip(),
                "answer": row.get("Answer", "").strip()
            }

            jsonl_file.write(json.dumps(json_obj, ensure_ascii=False) + "\n")

    print("✅ Conversion completed.")
    print(f"📁 Output saved at: {output_path}")

if __name__ == "__main__":
    convert_csv_to_jsonl(INPUT_FILE, OUT)
