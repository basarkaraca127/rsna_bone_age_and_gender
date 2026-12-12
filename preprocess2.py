import csv
import os
import shutil


def parse_is_male(raw_value):
    if raw_value is None:
        return True

    if isinstance(raw_value, str):
        value = raw_value.strip().lower()
        if value in {"true", "1", "male", "m"}:
            return True
        if value in {"false", "0", "female", "f"}:
            return False
        return value != "female"

    return bool(raw_value)


def split_npy_by_gender(csv_path, dataset_dir):
    csv_path = os.path.abspath(csv_path)
    dataset_dir = os.path.abspath(dataset_dir)

    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV file not found: {csv_path}")
    if not os.path.exists(dataset_dir):
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    female_dir = os.path.join(dataset_dir, "boneage-training-dataset-female-npy")
    male_dir = os.path.join(dataset_dir, "boneage-training-dataset-male-npy")

    os.makedirs(female_dir, exist_ok=True)
    os.makedirs(male_dir, exist_ok=True)

    female_ids = set()
    with open(csv_path, newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        if "male" not in reader.fieldnames:
            raise ValueError(f"CSV file does not contain a 'male' column: {csv_path}")

        for row in reader:
            img_id = str(row.get("id", "")).strip()
            if not img_id:
                continue

            is_male = parse_is_male(row.get("male"))
            if not is_male:
                female_ids.add(img_id)

    moved_count = 0
    missing_count = 0
    already_present_count = 0

    print(f"Reading CSV: {csv_path}")
    print("Checking female images...")

    for img_id in sorted(female_ids):
        filename = f"{img_id}.npy"
        src_candidates = [
            os.path.join(dataset_dir, filename),
            os.path.join(male_dir, filename),
        ]

        dest_path = os.path.join(female_dir, filename)
        if os.path.exists(dest_path):
            already_present_count += 1
            continue

        src_path = next((p for p in src_candidates if os.path.exists(p)), None)
        if src_path is None:
            missing_count += 1
            continue

        shutil.move(src_path, dest_path)
        moved_count += 1

    print("\nProcessing completed!")
    print(f"Moved female files: {moved_count}")
    print(f"Files already in the female directory: {already_present_count}")
    print(f"Female files not found: {missing_count}")


if __name__ == "__main__":
    project_dir = os.path.expanduser("~/rsna_bone_age")
    csv_file = os.path.join(project_dir, "boneage-training-dataset.csv")
    train_npy_dir = os.path.join(project_dir, "boneage-training-dataset")

    split_npy_by_gender(csv_file, train_npy_dir)