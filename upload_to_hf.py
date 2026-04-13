# upload_repo.py
from huggingface_hub import create_repo, upload_folder

REPO_ID = "AndrewRWilliams/time-mmd-DC"  # change me
create_repo(REPO_ID, repo_type="dataset", private=True, exist_ok=True)
upload_folder(repo_id=REPO_ID, repo_type="dataset", folder_path="_staging_time_mmd")
print("Uploaded:", f"https://huggingface.co/datasets/{REPO_ID}")
