"""Run the SQL statements in phase1.sql, in order.

The job passes the path to phase1.sql as the first argument.
"""
import sys


def read_statements(sql: str) -> list[str]:
    """Drop full-line comments, then split on semicolons.

    spark.sql runs one statement at a time. This simple split does not support
    a semicolon inside a string or inside a comment at the end of a line.
    """
    lines = [line for line in sql.splitlines() if not line.strip().startswith("--")]
    return [part.strip() for part in "\n".join(lines).split(";") if part.strip()]


def main() -> None:
    from pyspark.sql import SparkSession

    spark = SparkSession.builder.getOrCreate()
    with open(sys.argv[1], encoding="utf-8") as f:
        statements = read_statements(f.read())

    for number, statement in enumerate(statements, start=1):
        print(f"Running statement {number} of {len(statements)}:\n{statement}\n")
        spark.sql(statement)

    print(f"Done. Ran {len(statements)} statement(s).")


if __name__ == "__main__":
    main()
