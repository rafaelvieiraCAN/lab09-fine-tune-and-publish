"""Explore the Lab 09 ticket dataset."""

from tickets_data import make_tickets


def main() -> None:
    """Generate the dataset and display basic statistics."""

    df = make_tickets()

    print("\nDATASET SHAPE")
    print(df.shape)

    print("\nLABEL DISTRIBUTION")
    print(df["label"].value_counts())

    print("\nLABEL PERCENTAGES")
    print(df["label"].value_counts(normalize=True).round(3) * 100)

    print("\nSAMPLE ROWS")
    print(df.head(10))

    print("\nEXAMPLE PER LABEL")

    for label in sorted(df["label"].unique()):
        print(f"\n--- {label} ---")

        examples = df[df["label"] == label]["text"].head(3)

        for idx, text in enumerate(examples, start=1):
            print(f"{idx}. {text}")


if __name__ == "__main__":
    main()