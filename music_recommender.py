import os
import sys
import textwrap

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors


# 🔹 Path to your dataset
DATA_PATH = "spotify_tracks.csv"


class MusicRecommender:
    def __init__(self, csv_path: str = DATA_PATH):
        if not os.path.exists(csv_path):
            print(f"[ERROR] Could not find CSV file at: {csv_path}")
            sys.exit(1)

        print(f"[INFO] Loading dataset from: {csv_path}")
        self.df = pd.read_csv(csv_path)

        # Try to detect typical Spotify columns
        self.track_col = self._find_column(["track_name", "name", "song", "title"])
        self.artist_col = self._find_column(["artists", "artist_name", "artist"])
        self.id_col = self._find_column(["id", "track_id", "spotify_id"], required=False)

        print(f"[INFO] Using track column:  {self.track_col}")
        print(f"[INFO] Using artist column: {self.artist_col}")

        # Candidate numeric feature columns commonly present in Spotify datasets
        candidate_numeric_cols = [
            "danceability", "energy", "key", "loudness", "mode",
            "speechiness", "acousticness", "instrumentalness",
            "liveness", "valence", "tempo", "duration_ms",
            "popularity"
        ]

        self.feature_cols = [c for c in candidate_numeric_cols if c in self.df.columns]

        if not self.feature_cols:
            print("[ERROR] No expected numeric feature columns found in the dataset.")
            print("Available columns are:")
            print(list(self.df.columns))
            sys.exit(1)

        print("[INFO] Using these feature columns for similarity:")
        for c in self.feature_cols:
            print(f"   - {c}")

        # Optional: drop duplicates for cleaner recommendations
        self.df = self.df.drop_duplicates(subset=[self.track_col, self.artist_col])

        # Handle missing values in feature columns
        self.df[self.feature_cols] = self.df[self.feature_cols].fillna(
            self.df[self.feature_cols].mean()
        )

        # Build feature matrix
        X = self.df[self.feature_cols].values.astype(float)

        # Standardize features
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)

        # Fit Nearest Neighbors model (cosine distance ~ similarity)
        self.nn_model = NearestNeighbors(
            n_neighbors=11,  # 1 (itself) + 10 recommendations
            metric="cosine"
        )
        self.nn_model.fit(X_scaled)
        print("[INFO] Recommender model is ready.")

    def _find_column(self, candidates, required=True):
        """Find first matching column from candidates list."""
        for c in candidates:
            if c in self.df.columns:
                return c
        if required:
            print(
                f"[ERROR] None of the expected columns {candidates} found "
                f"in dataset. Available columns: {list(self.df.columns)}"
            )
            sys.exit(1)
        return None

    def _search_tracks(self, query: str, top_k: int = 5):
        """Return DataFrame of tracks whose name contains the query (case-insensitive)."""
        mask = self.df[self.track_col].str.contains(query, case=False, na=False)
        results = self.df[mask].copy()
        return results.head(top_k)

    def recommend_for_track(self, track_index: int, n_recs: int = 10) -> pd.DataFrame:
        """Given an index in self.df, return n_recs most similar tracks."""
        if track_index < 0 or track_index >= len(self.df):
            raise IndexError("track_index out of range.")

        # Get feature vector for this track
        track_features = self.df.loc[track_index, self.feature_cols].values.astype(float)
        track_scaled = self.scaler.transform([track_features])

        # Find neighbors
        distances, indices = self.nn_model.kneighbors(track_scaled, n_neighbors=n_recs + 1)

        indices = indices[0]
        distances = distances[0]

        # First neighbor is the track itself, skip it
        indices = indices[1:]
        distances = distances[1:]

        recs = self.df.iloc[indices].copy()
        recs["similarity_score"] = 1.0 - distances  # cosine distance → similarity

        cols_to_show = [self.track_col, self.artist_col, "similarity_score"]
        if self.id_col is not None:
            cols_to_show.insert(0, self.id_col)

        return recs[cols_to_show]
def main():
    print("=" * 60)
    print("  MUSIC RECOMMENDER SYSTEM USING SPOTIFY DATASET")
    print("=" * 60)
    print("This program will recommend songs similar to a song you type.")
    print("Type part of the song name, choose the correct one, and get recommendations.")
    print("Type 'exit' to quit.\n")

    recommender = MusicRecommender(DATA_PATH)

    while True:
        query = input("\nEnter a song name (or 'exit' to quit): ").strip()
        if query.lower() in ("exit", "quit"):
            print("Goodbye!")
            break

        if not query:
            print("Please type something.")
            continue

        matches = recommender._search_tracks(query, top_k=5)

        if matches.empty:
            print("No songs found matching that name. Try again with a different keyword.")
            continue

        print("\nFound these songs:")
        for i, (_, row) in enumerate(matches.iterrows()):
            track = row[recommender.track_col]
            artist = row[recommender.artist_col]
            print(f"  {i} -> {track}  —  {artist}")

        try:
            choice = int(input("Select the correct song number (0–4), or -1 to cancel: "))
        except ValueError:
            print("Invalid input. Please type a number.")
            continue

        if choice == -1:
            continue
        if choice < 0 or choice >= len(matches):
            print("Invalid choice index.")
            continue

        chosen_global_index = matches.index[choice]
        chosen_track = matches.loc[chosen_global_index, recommender.track_col]
        chosen_artist = matches.loc[chosen_global_index, recommender.artist_col]

        print(f"\nYou selected: {chosen_track} — {chosen_artist}")
        print("Generating recommendations...\n")

        recs = recommender.recommend_for_track(chosen_global_index, n_recs=10)

        print("Top 10 similar songs:")
        for i, (_, row) in enumerate(recs.iterrows(), start=1):
            track = row[recommender.track_col]
            artist = row[recommender.artist_col]
            sim = row["similarity_score"]
            print(f"{i:2d}. {track} — {artist}  (similarity: {sim:.3f})")

        print("\n" + "-" * 60)

if __name__ == "__main__":
    main()
