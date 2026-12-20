"""CSV input/output shared by the client and the server."""
import csv
import io

MAX_UPLOAD_MB = 2
MAX_BYTES = MAX_UPLOAD_MB * 1024**2
MAX_ROWS = 5000
MAX_LENGTH = 500


def check_address(value):
    if len(value) > MAX_LENGTH:
        raise ValueError(f"An address can contain at most {MAX_LENGTH} characters.")
    if not any(c.isalnum() for c in value):
        raise ValueError("Enter an address containing letters or numbers.")
    return value


def parse_upload(raw: bytes):
    if len(raw) > MAX_BYTES:
        raise ValueError(f"Choose a CSV smaller than {MAX_UPLOAD_MB} MB.")
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("Save the CSV as UTF-8 and try again.") from exc

    reader = csv.DictReader(io.StringIO(text, newline=""), strict=True)
    records = []
    try:
        headers = reader.fieldnames or []
        if len(headers) != len(set(headers)) or not {"id", "property_address"} <= set(headers):
            raise ValueError("Use unique headers including id and property_address.")
        for i, row in enumerate(reader, start=1):
            if i > MAX_ROWS:
                raise ValueError(f"Use at most {MAX_ROWS:,} records per file.")
            if None in row or None in row.values():
                raise ValueError(f"Record {i} has a different column count. Quote addresses with commas.")
            identifier = row["id"]
            if not identifier.strip() or len(identifier) > 128:
                raise ValueError(f"Record {i} needs an ID between 1 and 128 characters.")
            # IDs are exported unchanged, so reject formulas before a spreadsheet opens them.
            if identifier.lstrip().startswith(("=", "+", "-", "@")):
                raise ValueError(f"Record {i} has a spreadsheet formula prefix in its ID.")
            try:
                check_address(row["property_address"])
            except ValueError as exc:
                raise ValueError(f"Record {i}. {exc}") from exc
            records.append((identifier, row["property_address"]))
    except csv.Error as exc:
        raise ValueError(f"Invalid quoting or field size near line {reader.line_num}.") from exc
    if not records:
        raise ValueError("Add at least one address below the CSV header.")
    return records


def results_csv(rows, *, labels_only=False):
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    columns = ["id", "categories"]
    if not labels_only:
        columns.extend(["confidence", "needs_review"])
    writer.writerow(columns)
    for row in rows:
        values = [row["id"], row["categories"]]
        if not labels_only:
            values.extend([f"{row['confidence']:.6f}", str(row["needs_review"]).lower()])
        writer.writerow(values)
    return stream.getvalue().encode("utf-8")
