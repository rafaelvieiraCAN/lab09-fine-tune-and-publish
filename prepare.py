"""Prepare train, validation, and test splits."""

from pathlib import Path

from sklearn.model_selection import train_test_split

from tickets_data import make_tickets


def main() -> None:
    """Create stratified train/validation/test datasets."""

    output_dir = Path("data")
    output_dir.mkdir(exist_ok=True)

    df = make_tickets()

    train_df, temp_df = train_test_split(
        df,
        test_size=0.40,
        stratify=df["label"],
        random_state=2026,
    )

    valid_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        stratify=temp_df["label"],
        random_state=2026,
    )

    train_df.to_csv(output_dir / "train.csv", index=False)
    valid_df.to_csv(output_dir / "valid.csv", index=False)
    test_df.to_csv(output_dir / "test.csv", index=False)

    print("Train:", train_df.shape)
    print("Validation:", valid_df.shape)
    print("Test:", test_df.shape)


if __name__ == "__main__":
    main()