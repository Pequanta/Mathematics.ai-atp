import pandas as pd

INPUT_FILE = "maths_ai/data/raw_data/train.csv"
OUTPUT_FILE = "maths_ai/data/preprocessed/proof_sequences.csv"


def build_state(context, goal):
    return f"CONTEXT: {str(context).strip()} GOAL: {str(goal).strip()}"


def main():
    df = pd.read_csv(INPUT_FILE)

    # Clean missing values
    df = df.fillna("")

    # Optional: remove useless tactics
    INVALID_TACTICS = {"", "skip", "trivial"}
    df = df[~df["tactic"].isin(INVALID_TACTICS)]
    df = df.reset_index(drop=True)

    rows = []

    # Group by theorem (this ensures correct step sequencing)
    for theorem_id, group in df.groupby("full_name"):
        group = group.reset_index(drop=True)

        for step, row in group.iterrows():
            input_state = build_state(row["context_before"], row["goal_before"])
            target_state = build_state(row["context_after"], row["goal_after"])

            rows.append({
                "theorem_id": theorem_id,
                "step": step,
                "input_state": input_state,
                "tactic": row["tactic"],
                "target_state": target_state,
                "file_path": row["file_path"],
                "commit": row["commit"]
            })

    out_df = pd.DataFrame(rows)
    out_df.to_csv(OUTPUT_FILE, index=False)

    print(f"Saved {len(out_df)} rows to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()