import os, re, json

TRAIN = "logged_data_train_merged"
VAL = "logged_data_valid_merged"
TEST = "logged_data_test_merged"
names = set()
for d in (TRAIN, VAL, TEST):
    if not os.path.isdir(d):
        continue
    for f in os.listdir(d):
        if f.endswith(".jsonl"):
            names.add(re.sub(r"_(train|val|test)\.jsonl$", "", f))
with open("_staging_time_mmd/configs.json", "w") as w:
    json.dump(sorted(names), w, indent=2)
print("Wrote _staging_time_mmd/configs.json")
