import json
for fname in ["spider_test.json", "spider_train_others.json", "spider_train.json"]:
    with open(f"data/raw/classifier/{fname}") as f:
        data = json.load(f)
    print(fname, "-> count:", len(data))
    print("  keys:", list(data[0].keys()))
    print("  sample:", {k: str(v)[:100] for k, v in data[0].items()})