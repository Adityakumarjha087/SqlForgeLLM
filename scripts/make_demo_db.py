"""Build the small demo databases used by the hosted demo.

The full Spider databases are 1GB+ and are not shipped with the repo. The hosted
demo serves these two tiny SQLite databases instead (same layout Spider uses:
``<db_id>/<db_id>.sqlite``), so the API and UI work without downloading anything.

    uv run python scripts/make_demo_db.py
"""

import sqlite3
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "data" / "demo" / "database"

SCHEMAS = {
    "concert_singer": """
        CREATE TABLE singer (
            singer_id INTEGER PRIMARY KEY, name TEXT, country TEXT, age INTEGER,
            is_male BOOLEAN
        );
        CREATE TABLE stadium (
            stadium_id INTEGER PRIMARY KEY, name TEXT, location TEXT, capacity INTEGER
        );
        CREATE TABLE concert (
            concert_id INTEGER PRIMARY KEY, concert_name TEXT, theme TEXT,
            stadium_id INTEGER REFERENCES stadium(stadium_id), year INTEGER
        );
        CREATE TABLE singer_in_concert (
            concert_id INTEGER REFERENCES concert(concert_id),
            singer_id INTEGER REFERENCES singer(singer_id),
            PRIMARY KEY (concert_id, singer_id)
        );
    """,
    "student_courses": """
        CREATE TABLE student (
            student_id INTEGER PRIMARY KEY, name TEXT, major TEXT, age INTEGER
        );
        CREATE TABLE course (
            course_id INTEGER PRIMARY KEY, title TEXT, department TEXT, credits INTEGER
        );
        CREATE TABLE enrollment (
            student_id INTEGER REFERENCES student(student_id),
            course_id INTEGER REFERENCES course(course_id),
            grade TEXT,
            PRIMARY KEY (student_id, course_id)
        );
    """,
}

ROWS = {
    "concert_singer": {
        "singer": [
            (1, "Joe Sharp", "Netherlands", 52, 1),
            (2, "Timbaland", "United States", 32, 1),
            (3, "Justin Brown", "France", 29, 1),
            (4, "Rose White", "France", 41, 0),
            (5, "John Nizinik", "France", 43, 1),
            (6, "Tribal King", "France", 25, 1),
        ],
        "stadium": [
            (1, "Somerset Park", "Ayr", 11998),
            (2, "Glebe Park", "Brechin", 3960),
            (3, "Recreation Park", "Alloa", 3100),
            (4, "Balmoor", "Peterhead", 4000),
            (5, "Stark's Park", "Kirkcaldy", 10104),
        ],
        "concert": [
            (1, "Auditions", "Free choice", 1, 2014),
            (2, "Super bootcamp", "Free choice 2", 2, 2014),
            (3, "Home Visits", "Bleeding Love", 2, 2015),
            (4, "Week 1", "Wide Awake", 4, 2014),
            (5, "Week 1", "Happy Tonight", 4, 2015),
            (6, "Week 2", "Party All Night", 5, 2015),
        ],
        "singer_in_concert": [
            (1, 2),
            (1, 3),
            (1, 5),
            (2, 3),
            (2, 6),
            (3, 5),
            (4, 4),
            (4, 6),
            (5, 1),
            (6, 2),
        ],
    },
    "student_courses": {
        "student": [
            (1, "Asha Verma", "Computer Science", 20),
            (2, "Rohan Mehta", "Mathematics", 22),
            (3, "Priya Nair", "Computer Science", 21),
            (4, "Karan Singh", "Physics", 23),
            (5, "Meera Iyer", "Mathematics", 19),
        ],
        "course": [
            (1, "Databases", "Computer Science", 4),
            (2, "Linear Algebra", "Mathematics", 3),
            (3, "Machine Learning", "Computer Science", 4),
            (4, "Quantum Mechanics", "Physics", 4),
        ],
        "enrollment": [
            (1, 1, "A"),
            (1, 3, "A"),
            (2, 2, "B"),
            (3, 1, "B"),
            (3, 3, "A"),
            (4, 4, "C"),
            (5, 2, "A"),
            (2, 3, "B"),
        ],
    },
}


def build(db_id: str) -> Path:
    path = OUT / db_id / f"{db_id}.sqlite"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    with sqlite3.connect(path) as con:
        con.executescript(SCHEMAS[db_id])
        for table, rows in ROWS[db_id].items():
            marks = ",".join("?" * len(rows[0]))
            con.executemany(f"INSERT INTO {table} VALUES ({marks})", rows)
    return path


if __name__ == "__main__":
    for db_id in SCHEMAS:
        print("wrote", build(db_id))
