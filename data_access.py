"""Fetch the public source, run portable SQL, and return encounter-level features."""
from pathlib import Path
from functools import lru_cache
import hashlib
import os
import sqlite3
from urllib.request import urlopen
from zipfile import ZipFile

import pandas as pd

ROOT = Path(__file__).resolve().parent
URL = "https://archive.ics.uci.edu/static/public/296/diabetes+130-us+hospitals+for+years+1999-2008.zip"
DIGEST = "0689e7ec031237dc63031b938805c48377748761a3b26acab621567afa24df97"
COLUMNS = """encounter_id patient_nbr age admission_type_id discharge_disposition_id
time_in_hospital num_lab_procedures num_procedures num_medications number_outpatient
number_emergency number_inpatient number_diagnoses A1Cresult insulin diabetesMed readmitted""".split()


def raw_data():
    path = ROOT / "data" / "uci.zip"
    if not path.exists():
        print("Downloading the original UCI archive ...")
        path.parent.mkdir(exist_ok=True)
        with urlopen(URL, timeout=90) as response:
            payload = response.read()
        path.write_bytes(payload)
    with ZipFile(path) as archive:
        csv = archive.read("diabetic_data.csv")
    if hashlib.sha256(csv).hexdigest() != DIGEST:
        raise ValueError("Unexpected UCI CSV version. Check your download against the README.")
    # The literal 'None' in A1Cresult is a recorded no-test category.
    from io import BytesIO
    raw = pd.read_csv(BytesIO(csv), usecols=COLUMNS, keep_default_na=False)[COLUMNS]
    if not raw.encounter_id.is_unique or set(raw.readmitted) != {"<30", ">30", "NO"}:
        raise ValueError("Check encounter keys and return labels.")
    if raw.isin(["?", ""]).any().any():
        raise ValueError("Unexpected blanks in the selected fields.")
    return raw


@lru_cache(maxsize=1)
def _mysql_password():
    # Reuse the prompt only within this process. No credentials are written to disk.
    from getpass import getpass
    return getpass("MySQL password: ")


def connect(engine):
    if engine == "sqlite":
        return sqlite3.connect(":memory:")
    import mysql.connector
    return mysql.connector.connect(
        host=os.getenv("MYSQL_HOST", "127.0.0.1"), port=int(os.getenv("MYSQL_PORT", "3306")),
        user=os.environ["MYSQL_USER"], database=os.getenv("MYSQL_DATABASE", "readmission_lab"),
        password=os.environ["MYSQL_PASSWORD"] if "MYSQL_PASSWORD" in os.environ else _mysql_password(),
        use_pure=True,
    )


def sql(name):
    return (ROOT / "sql" / name).read_text(encoding="utf-8")


def insert(conn, table, frame):
    # Table and field names come from this module. Bind values separately.
    token = "?" if isinstance(conn, sqlite3.Connection) else "%s"
    params = ", ".join([token] * len(frame.columns))
    statement = f"INSERT INTO {table} ({', '.join(frame.columns)}) VALUES ({params})"
    cur = conn.cursor()
    for start in range(0, len(frame), 2500):
        batch = frame.iloc[start:start+2500].itertuples(index=False, name=None)
        cur.executemany(statement, list(batch))
    conn.commit()
    cur.close()


def query(conn, filename):
    cur = conn.cursor()
    cur.execute(sql(filename))
    fields = [field[0] for field in cur.description]
    data = pd.DataFrame(cur.fetchall(), columns=fields)
    cur.close()
    return data


def cohort(conn, raw):
    cur = conn.cursor()
    cur.execute(sql("01_stage.sql"))
    cur.close()
    insert(conn, "encounters", raw[COLUMNS])
    return query(conn, "02_cohort.sql")


def history(conn, train):
    cur = conn.cursor()
    cur.execute("CREATE TEMPORARY TABLE development (patient_nbr BIGINT PRIMARY KEY)")
    cur.close()
    insert(conn, "development", train[["patient_nbr"]].drop_duplicates())
    table = query(conn, "03_history.sql").astype(
        {"prior_band": int, "stays": int, "early_returns": int, "percent_early": float})
    assert table.stays.sum() == len(train)
    assert table.early_returns.sum() == train.early_return.sum()
    return table
