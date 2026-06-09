from datasets import load_dataset

ds = load_dataset("microsoft/webgym_tasks", split="test")

ds = ds.filter(lambda row: row["domain"] == "Science & Research")

ds.to_json("/workspace/data/test.jsonl", lines=True)
