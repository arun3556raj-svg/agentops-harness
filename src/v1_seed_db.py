"""Seed a realistic, internally consistent IPL analytics SQLite database.

Tables created:
    - matches: match-level metadata, toss, winner, margin, and stage
    - innings: innings totals, wickets, overs, powerplay, and death-over runs
    - deliveries_summary: player/phase-level batting & bowling aggregates

All match winners, margins, and innings totals are derived directly from
the seeded deliveries_summary rows so multi-table SQL queries always agree.
"""

from __future__ import annotations

import argparse
import random
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Final

DEFAULT_DB_PATH: Final[Path] = Path("data/analytics.db")
RANDOM_SEED: Final[int] = 42

TEAMS: Final[list[str]] = [
    "Delhi Capitals",
    "Lucknow Super Giants",
    "Mumbai Indians",
    "Chennai Super Kings",
    "Royal Challengers Bengaluru",
    "Kolkata Knight Riders",
    "Sunrisers Hyderabad",
    "Rajasthan Royals",
    "Punjab Kings",
    "Gujarat Titans",
]

TEAM_HOME_VENUE: Final[dict[str, tuple[str, str]]] = {
    "Delhi Capitals": ("Arun Jaitley Stadium", "Delhi"),
    "Lucknow Super Giants": ("Ekana Cricket Stadium", "Lucknow"),
    "Mumbai Indians": ("Wankhede Stadium", "Mumbai"),
    "Chennai Super Kings": ("MA Chidambaram Stadium", "Chennai"),
    "Royal Challengers Bengaluru": ("M. Chinnaswamy Stadium", "Bengaluru"),
    "Kolkata Knight Riders": ("Eden Gardens", "Kolkata"),
    "Sunrisers Hyderabad": ("Rajiv Gandhi Intl Stadium", "Hyderabad"),
    "Rajasthan Royals": ("Sawai Mansingh Stadium", "Jaipur"),
    "Punjab Kings": ("IS Bindra Stadium", "Mohali"),
    "Gujarat Titans": ("Narendra Modi Stadium", "Ahmedabad"),
}

# Season rosters reflect real IPL storylines (e.g. KL Rahul LSG 2022-2024 -> DC 2025).
BASE_ROSTERS: Final[dict[str, list[tuple[str, str]]]] = {
    "Delhi Capitals": [
        ("KL Rahul", "batter"),
        ("Tristan Stubbs", "batter"),
        ("Axar Patel", "allrounder"),
        ("Kuldeep Yadav", "bowler"),
        ("Jake Fraser-McGurk", "batter"),
    ],
    "Lucknow Super Giants": [
        ("Rishabh Pant", "batter"),
        ("Nicholas Pooran", "batter"),
        ("Marcus Stoinis", "allrounder"),
        ("Ravi Bishnoi", "bowler"),
        ("Mayank Yadav", "bowler"),
    ],
    "Mumbai Indians": [
        ("Rohit Sharma", "batter"),
        ("Suryakumar Yadav", "batter"),
        ("Hardik Pandya", "allrounder"),
        ("Jasprit Bumrah", "bowler"),
        ("Tilak Varma", "batter"),
    ],
    "Chennai Super Kings": [
        ("Ruturaj Gaikwad", "batter"),
        ("MS Dhoni", "batter"),
        ("Ravindra Jadeja", "allrounder"),
        ("Shivam Dube", "allrounder"),
        ("Matheesha Pathirana", "bowler"),
    ],
    "Royal Challengers Bengaluru": [
        ("Virat Kohli", "batter"),
        ("Rajat Patidar", "batter"),
        ("Glenn Maxwell", "allrounder"),
        ("Josh Hazlewood", "bowler"),
        ("Yash Dayal", "bowler"),
    ],
    "Kolkata Knight Riders": [
        ("Sunil Narine", "allrounder"),
        ("Rinku Singh", "batter"),
        ("Andre Russell", "allrounder"),
        ("Varun Chakravarthy", "bowler"),
        ("Harshit Rana", "bowler"),
    ],
    "Sunrisers Hyderabad": [
        ("Travis Head", "batter"),
        ("Abhishek Sharma", "allrounder"),
        ("Heinrich Klaasen", "batter"),
        ("Pat Cummins", "bowler"),
        ("Bhuvneshwar Kumar", "bowler"),
    ],
    "Rajasthan Royals": [
        ("Sanju Samson", "batter"),
        ("Yashasvi Jaiswal", "batter"),
        ("Riyan Parag", "allrounder"),
        ("Yuzvendra Chahal", "bowler"),
        ("Trent Boult", "bowler"),
    ],
    "Punjab Kings": [
        ("Shreyas Iyer", "batter"),
        ("Prabhsimran Singh", "batter"),
        ("Sam Curran", "allrounder"),
        ("Arshdeep Singh", "bowler"),
        ("Kagiso Rabada", "bowler"),
    ],
    "Gujarat Titans": [
        ("Shubman Gill", "batter"),
        ("Sai Sudharsan", "batter"),
        ("Rahul Tewatia", "allrounder"),
        ("Rashid Khan", "bowler"),
        ("Mohammed Siraj", "bowler"),
    ],
}

# Pre-2025 historical roster overrides so player movement across seasons is accurate.
SEASON_OVERRIDES: Final[dict[tuple[int, str], list[tuple[str, str]]]] = {
    (2022, "Delhi Capitals"): [
        ("Rishabh Pant", "batter"),
        ("David Warner", "batter"),
        ("Axar Patel", "allrounder"),
        ("Kuldeep Yadav", "bowler"),
        ("Prithvi Shaw", "batter"),
    ],
    (2023, "Delhi Capitals"): [
        ("Rishabh Pant", "batter"),
        ("David Warner", "batter"),
        ("Axar Patel", "allrounder"),
        ("Kuldeep Yadav", "bowler"),
        ("Prithvi Shaw", "batter"),
    ],
    (2024, "Delhi Capitals"): [
        ("Rishabh Pant", "batter"),
        ("Tristan Stubbs", "batter"),
        ("Axar Patel", "allrounder"),
        ("Kuldeep Yadav", "bowler"),
        ("Jake Fraser-McGurk", "batter"),
    ],
    (2022, "Lucknow Super Giants"): [
        ("KL Rahul", "batter"),
        ("Quinton de Kock", "batter"),
        ("Marcus Stoinis", "allrounder"),
        ("Ravi Bishnoi", "bowler"),
        ("Avesh Khan", "bowler"),
    ],
    (2023, "Lucknow Super Giants"): [
        ("KL Rahul", "batter"),
        ("Nicholas Pooran", "batter"),
        ("Marcus Stoinis", "allrounder"),
        ("Ravi Bishnoi", "bowler"),
        ("Mark Wood", "bowler"),
    ],
    (2024, "Lucknow Super Giants"): [
        ("KL Rahul", "batter"),
        ("Nicholas Pooran", "batter"),
        ("Marcus Stoinis", "allrounder"),
        ("Ravi Bishnoi", "bowler"),
        ("Mayank Yadav", "bowler"),
    ],
    (2022, "Kolkata Knight Riders"): [
        ("Shreyas Iyer", "batter"),
        ("Sunil Narine", "allrounder"),
        ("Andre Russell", "allrounder"),
        ("Pat Cummins", "bowler"),
        ("Varun Chakravarthy", "bowler"),
    ],
    (2023, "Kolkata Knight Riders"): [
        ("Shreyas Iyer", "batter"),
        ("Sunil Narine", "allrounder"),
        ("Rinku Singh", "batter"),
        ("Pat Cummins", "bowler"),
        ("Varun Chakravarthy", "bowler"),
    ],
    (2024, "Kolkata Knight Riders"): [
        ("Shreyas Iyer", "batter"),
        ("Sunil Narine", "allrounder"),
        ("Rinku Singh", "batter"),
        ("Andre Russell", "allrounder"),
        ("Varun Chakravarthy", "bowler"),
    ],
}

PHASES: Final[tuple[str, ...]] = ("powerplay", "middle", "death")


@dataclass(frozen=True)
class MatchSpec:
    match_id: int
    season: int
    match_date: str
    team1: str
    team2: str
    stage: str


def get_roster(season: int, team: str) -> list[tuple[str, str]]:
    """Return the player roster for a given season and franchise."""
    return SEASON_OVERRIDES.get((season, team), BASE_ROSTERS[team])


def build_match_schedule() -> list[MatchSpec]:
    """Create 40 curated IPL fixtures spanning 2022-2025 (10 per season)."""
    season_pairings: list[tuple[str, str, str]] = [
        ("Delhi Capitals", "Lucknow Super Giants", "league"),
        ("Delhi Capitals", "Mumbai Indians", "league"),
        ("Delhi Capitals", "Chennai Super Kings", "league"),
        ("Delhi Capitals", "Royal Challengers Bengaluru", "league"),
        ("Mumbai Indians", "Chennai Super Kings", "league"),
        ("Kolkata Knight Riders", "Sunrisers Hyderabad", "league"),
        ("Rajasthan Royals", "Punjab Kings", "league"),
        ("Gujarat Titans", "Royal Challengers Bengaluru", "league"),
        ("Delhi Capitals", "Kolkata Knight Riders", "qualifier"),
        ("Delhi Capitals", "Mumbai Indians", "final"),
    ]
    schedule: list[MatchSpec] = []
    match_id = 1001
    for season in (2022, 2023, 2024, 2025):
        day = 2
        for team1, team2, stage in season_pairings:
            month = 4 if day <= 28 else 5
            day_of_month = day if day <= 28 else day - 28
            match_date = f"{season}-{month:02d}-{day_of_month:02d}"
            schedule.append(
                MatchSpec(
                    match_id=match_id,
                    season=season,
                    match_date=match_date,
                    team1=team1,
                    team2=team2,
                    stage=stage,
                )
            )
            match_id += 1
            day += 4
    return schedule


def create_schema(conn: sqlite3.Connection) -> None:
    """Drop and recreate the analytics schema."""
    conn.executescript(
        """
        DROP TABLE IF EXISTS deliveries_summary;
        DROP TABLE IF EXISTS innings;
        DROP TABLE IF EXISTS matches;

        CREATE TABLE matches (
            match_id INTEGER PRIMARY KEY,
            season INTEGER NOT NULL,
            match_date TEXT NOT NULL,
            venue TEXT NOT NULL,
            city TEXT NOT NULL,
            team1 TEXT NOT NULL,
            team2 TEXT NOT NULL,
            toss_winner TEXT NOT NULL,
            toss_decision TEXT NOT NULL CHECK (toss_decision IN ('bat', 'field')),
            winner TEXT NOT NULL,
            win_by_runs INTEGER NOT NULL DEFAULT 0,
            win_by_wickets INTEGER NOT NULL DEFAULT 0,
            player_of_match TEXT NOT NULL,
            match_stage TEXT NOT NULL CHECK (match_stage IN ('league', 'qualifier', 'final'))
        );

        CREATE TABLE innings (
            innings_id INTEGER PRIMARY KEY AUTOINCREMENT,
            match_id INTEGER NOT NULL,
            innings_number INTEGER NOT NULL CHECK (innings_number IN (1, 2)),
            batting_team TEXT NOT NULL,
            bowling_team TEXT NOT NULL,
            total_runs INTEGER NOT NULL,
            total_wickets INTEGER NOT NULL,
            overs_played REAL NOT NULL,
            powerplay_runs INTEGER NOT NULL,
            death_over_runs INTEGER NOT NULL,
            FOREIGN KEY (match_id) REFERENCES matches(match_id)
        );

        CREATE TABLE deliveries_summary (
            summary_id INTEGER PRIMARY KEY AUTOINCREMENT,
            match_id INTEGER NOT NULL,
            season INTEGER NOT NULL,
            innings_number INTEGER NOT NULL CHECK (innings_number IN (1, 2)),
            batting_team TEXT NOT NULL,
            bowling_team TEXT NOT NULL,
            player_name TEXT NOT NULL,
            player_role TEXT NOT NULL,
            phase TEXT NOT NULL CHECK (phase IN ('powerplay', 'middle', 'death')),
            runs_scored INTEGER NOT NULL DEFAULT 0,
            balls_faced INTEGER NOT NULL DEFAULT 0,
            fours INTEGER NOT NULL DEFAULT 0,
            sixes INTEGER NOT NULL DEFAULT 0,
            dismissed INTEGER NOT NULL DEFAULT 0,
            overs_bowled REAL NOT NULL DEFAULT 0.0,
            runs_conceded INTEGER NOT NULL DEFAULT 0,
            wickets_taken INTEGER NOT NULL DEFAULT 0,
            dot_balls INTEGER NOT NULL DEFAULT 0,
            FOREIGN KEY (match_id) REFERENCES matches(match_id)
        );

        CREATE INDEX idx_matches_season ON matches(season);
        CREATE INDEX idx_innings_match ON innings(match_id);
        CREATE INDEX idx_deliv_player ON deliveries_summary(player_name);
        CREATE INDEX idx_deliv_team_season ON deliveries_summary(batting_team, season);
        """
    )


def _simulate_batting_row(
    rng: random.Random,
    role: str,
    phase: str,
    player_name: str,
) -> tuple[int, int, int, int, int]:
    """Return (runs, balls, fours, sixes, dismissed) for a single phase appearance."""
    base_balls = {
        "batter": {"powerplay": (8, 16), "middle": (10, 22), "death": (4, 12)},
        "allrounder": {"powerplay": (2, 8), "middle": (6, 15), "death": (5, 13)},
        "bowler": {"powerplay": (0, 2), "middle": (1, 5), "death": (2, 6)},
    }[role][phase]
    balls = rng.randint(*base_balls)
    if balls == 0:
        return 0, 0, 0, 0, 0

    strike_rate_range = {
        "powerplay": (1.15, 1.55),
        "middle": (1.05, 1.40),
        "death": (1.45, 2.05),
    }[phase]
    # Star-player boost keeps realism for flagship batters.
    star_bonus = 0.14 if player_name in {"KL Rahul", "Virat Kohli", "Suryakumar Yadav", "Rishabh Pant", "Travis Head"} else 0.0
    sr = rng.uniform(*strike_rate_range) + star_bonus
    runs = max(0, int(round(balls * sr)))
    sixes = min(runs // 6, rng.randint(0, max(1, balls // 5)) if phase == "death" else rng.randint(0, max(0, balls // 7)))
    remaining = max(0, runs - sixes * 6)
    fours = min(remaining // 4, rng.randint(0, max(1, balls // 4)))
    dismissed = 1 if rng.random() < (0.42 if role == "bowler" else 0.24) else 0
    return runs, balls, fours, sixes, dismissed


def _simulate_bowling_stats(
    rng: random.Random,
    role: str,
    phase: str,
) -> tuple[float, int, int, int]:
    """Return (overs_bowled, runs_conceded, wickets_taken, dot_balls)."""
    if role == "batter":
        return 0.0, 0, 0, 0
    overs = {
        "bowler": {"powerplay": 1.0, "middle": 2.0, "death": 1.0},
        "allrounder": {"powerplay": 0.0, "middle": 1.0, "death": 1.0},
    }[role][phase]
    if overs == 0.0:
        return 0.0, 0, 0, 0
    econ = rng.uniform(6.2, 10.8) if phase != "death" else rng.uniform(7.5, 12.5)
    runs_conceded = int(round(overs * econ))
    wickets = 1 if rng.random() < 0.34 else (2 if rng.random() < 0.08 else 0)
    dot_balls = rng.randint(1, max(1, int(overs * 3)))
    return overs, runs_conceded, wickets, dot_balls


def seed_database(db_path: Path = DEFAULT_DB_PATH) -> dict[str, int]:
    """Populate analytics.db with deterministic IPL data and return table counts."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(RANDOM_SEED)

    conn = sqlite3.connect(db_path)
    try:
        create_schema(conn)
        schedule = build_match_schedule()

        for spec in schedule:
            venue, city = TEAM_HOME_VENUE[spec.team1]
            toss_winner = rng.choice([spec.team1, spec.team2])
            toss_decision = rng.choice(["bat", "field"])
            if toss_decision == "bat":
                bat_first, bat_second = toss_winner, (spec.team2 if toss_winner == spec.team1 else spec.team1)
            else:
                bat_second, bat_first = toss_winner, (spec.team2 if toss_winner == spec.team1 else spec.team1)

            innings_rows: list[tuple[object, ...]] = []
            innings_totals: dict[int, int] = {}
            player_match_impact: dict[str, int] = {}
            deliveries_rows: list[tuple[object, ...]] = []

            for innings_number, (batting_team, bowling_team) in enumerate(
                [(bat_first, bat_second), (bat_second, bat_first)],
                start=1,
            ):
                bat_roster = get_roster(spec.season, batting_team)
                bowl_roster = get_roster(spec.season, bowling_team)

                phase_totals = {"powerplay": 0, "middle": 0, "death": 0}
                total_wickets = 0
                for idx, (player_name, role) in enumerate(bat_roster):
                    bowl_partner_name, bowl_partner_role = bowl_roster[idx % len(bowl_roster)]
                    for phase in PHASES:
                        runs, balls, fours, sixes, dismissed = _simulate_batting_row(
                            rng, role, phase, player_name
                        )
                        overs, conceded, wickets, dots = _simulate_bowling_stats(
                            rng, bowl_partner_role, phase
                        )
                        phase_totals[phase] += runs
                        total_wickets += dismissed
                        player_match_impact[player_name] = player_match_impact.get(player_name, 0) + runs
                        player_match_impact[bowl_partner_name] = (
                            player_match_impact.get(bowl_partner_name, 0) + wickets * 22
                        )
                        deliveries_rows.append(
                            (
                                spec.match_id,
                                spec.season,
                                innings_number,
                                batting_team,
                                bowling_team,
                                player_name,
                                role,
                                phase,
                                runs,
                                balls,
                                fours,
                                sixes,
                                dismissed,
                                overs,
                                conceded,
                                wickets,
                                dots,
                            )
                        )

                total_runs = sum(phase_totals.values())
                total_wickets = min(10, total_wickets)
                overs_played = 20.0 if total_wickets < 10 else round(rng.uniform(17.2, 19.5), 1)
                innings_totals[innings_number] = total_runs
                innings_rows.append(
                    (
                        spec.match_id,
                        innings_number,
                        batting_team,
                        bowling_team,
                        total_runs,
                        total_wickets,
                        overs_played,
                        phase_totals["powerplay"],
                        phase_totals["death"],
                    )
                )

            # Resolve ties cleanly by adding 1 death-over run to the chasing team's last row.
            if innings_totals[1] == innings_totals[2]:
                innings_totals[2] += 1
                last_inn = list(innings_rows[1])
                last_inn[4] = innings_totals[2]  # total_runs
                last_inn[8] = int(last_inn[8]) + 1  # death_over_runs
                innings_rows[1] = tuple(last_inn)
                last_deliv = list(deliveries_rows[-1])
                last_deliv[8] = int(last_deliv[8]) + 1  # runs_scored
                deliveries_rows[-1] = tuple(last_deliv)

            if innings_totals[1] > innings_totals[2]:
                winner = bat_first
                win_by_runs = innings_totals[1] - innings_totals[2]
                win_by_wickets = 0
            else:
                winner = bat_second
                win_by_runs = 0
                second_wickets = int(innings_rows[1][5])
                win_by_wickets = max(1, 10 - second_wickets)

            player_of_match = max(player_match_impact.items(), key=lambda item: (item[1], item[0]))[0]

            conn.execute(
                """
                INSERT INTO matches (
                    match_id, season, match_date, venue, city, team1, team2,
                    toss_winner, toss_decision, winner, win_by_runs, win_by_wickets,
                    player_of_match, match_stage
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    spec.match_id,
                    spec.season,
                    spec.match_date,
                    venue,
                    city,
                    spec.team1,
                    spec.team2,
                    toss_winner,
                    toss_decision,
                    winner,
                    win_by_runs,
                    win_by_wickets,
                    player_of_match,
                    spec.stage,
                ),
            )
            conn.executemany(
                """
                INSERT INTO innings (
                    match_id, innings_number, batting_team, bowling_team,
                    total_runs, total_wickets, overs_played, powerplay_runs, death_over_runs
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                innings_rows,
            )
            conn.executemany(
                """
                INSERT INTO deliveries_summary (
                    match_id, season, innings_number, batting_team, bowling_team,
                    player_name, player_role, phase, runs_scored, balls_faced,
                    fours, sixes, dismissed, overs_bowled, runs_conceded,
                    wickets_taken, dot_balls
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                deliveries_rows,
            )

        conn.commit()
        counts = {
            table: conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            for table in ("matches", "innings", "deliveries_summary")
        }
        return counts
    finally:
        conn.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed data/analytics.db with IPL tables.")
    parser.add_argument(
        "--db-path",
        type=Path,
        default=DEFAULT_DB_PATH,
        help="Destination path for the SQLite analytics database.",
    )
    args = parser.parse_args()
    counts = seed_database(args.db_path)
    print(f"Seeded {args.db_path}: {counts}")


if __name__ == "__main__":
    main()
