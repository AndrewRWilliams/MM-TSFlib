from datasets import load_dataset

import debugpy

print("waiting for debug")
debugpy.listen(5679)
debugpy.wait_for_client()


from datasets import get_dataset_config_names

names = get_dataset_config_names(
    "AndrewRWilliams/time-mmd-DC",
)
print(names)


for name in names:
    # # List configs on the Hub page; pick a config name (matches subfolder in data/)
    ds = load_dataset("AndrewRWilliams/time-mmd-DC", name=name)
    for split in ds.keys():
        print(f"{name} - {split}: {len(ds[split])}")

# from datasets import get_dataset_config_names

# names = get_dataset_config_names("AndrewRWilliams/time-mmd-DC")
# print(names)
