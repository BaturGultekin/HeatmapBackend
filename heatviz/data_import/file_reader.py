
import csv
import io
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import pandas as pd

from .exceptions import DataImportError


TEXT_EXTENSIONS = {".csv", ".tsv", ".txt"}
EXCEL_EXTENSIONS = {".xlsx", ".xls"}

SUPPORTED_DELIMITERS = ["\t", ",", ";", "|"]

SUPPORTED_ENCODINGS = [
    "utf-8-sig",
    "utf-8",
    "cp1252",
    "latin-1",
]


@dataclass
class FileReadResult:
    """Result returned by the ClusterChirp file reader."""

    dataframe: pd.DataFrame
    source_format: str
    delimiter: Optional[str] = None
    encoding: Optional[str] = None
    warnings: List[str] = field(default_factory=list)


def _read_text_sample(file_path, encoding, sample_size=65536):
    """Read a text sample using the specified encoding."""

    with open(
        file_path,
        "r",
        encoding=encoding,
        newline=""
    ) as file:
        return file.read(sample_size)


def _score_delimiter(sample, delimiter):
    """
    Score a delimiter based on consistency of field counts
    across non-empty rows.
    """

    try:
        rows = csv.reader(
            io.StringIO(sample),
            delimiter=delimiter
        )

        widths = [
            len(row)
            for row in rows
            if row and any(cell.strip() for cell in row)
        ]

        if not widths:
            return None

        counts = Counter(widths)
        mode_width, mode_count = counts.most_common(1)[0]

        if mode_width <= 1:
            return None

        consistency = mode_count / len(widths)

        return (
            consistency,
            mode_width,
            mode_count
        )

    except csv.Error:
        return None


def detect_delimiter(sample):
    """Detect the most likely delimiter in a text file."""

    if not sample.strip():
        raise DataImportError(
            "The uploaded file is empty.",
            code="EMPTY_FILE"
        )

    sniffed_delimiter = None

    try:
        dialect = csv.Sniffer().sniff(
            sample,
            delimiters="".join(SUPPORTED_DELIMITERS)
        )

        sniffed_delimiter = dialect.delimiter

    except csv.Error:
        pass

    candidates = []

    for delimiter in SUPPORTED_DELIMITERS:

        score = _score_delimiter(sample, delimiter)

        if score is not None:
            candidates.append(
                (score, delimiter)
            )

    if not candidates:
        raise DataImportError(
            "Could not identify a valid column delimiter. "
            "Please provide a CSV, TSV, or delimited text file.",
            code="DELIMITER_NOT_DETECTED"
        )

    # Prefer consistent column counts, then wider rows.
    # Use Sniffer's result as a tie-breaker.
    candidates.sort(
        key=lambda item: (
            item[0][0],
            item[0][1],
            item[0][2],
            item[1] == sniffed_delimiter
        ),
        reverse=True
    )

    return candidates[0][1]


def _read_delimited_file(file_path):
    """Read CSV, TSV, or TXT without modifying cell identifiers."""

    last_encoding_error = None

    for encoding in SUPPORTED_ENCODINGS:

        try:
            sample = _read_text_sample(
                file_path,
                encoding
            )

        except UnicodeDecodeError as error:
            last_encoding_error = error
            continue

        delimiter = detect_delimiter(sample)

        try:
            dataframe = pd.read_csv(
                file_path,
                sep=delimiter,
                header=None,
                dtype=str,
                keep_default_na=False,
                na_filter=False,
                skip_blank_lines=False,
                encoding=encoding,
                engine="python",
                on_bad_lines="error"
            )

            warnings = []

            if encoding != "utf-8-sig":
                warnings.append(
                    f"File was read using {encoding} encoding."
                )

            return FileReadResult(
                dataframe=dataframe,
                source_format="text",
                delimiter=delimiter,
                encoding=encoding,
                warnings=warnings
            )

        except UnicodeDecodeError as error:
            last_encoding_error = error
            continue

        except pd.errors.EmptyDataError:
            raise DataImportError(
                "The uploaded file contains no readable data.",
                code="EMPTY_FILE"
            )

        except pd.errors.ParserError as error:
            raise DataImportError(
                "The file contains inconsistent rows or malformed "
                "delimited data.",
                code="MALFORMED_DELIMITED_FILE",
                details={"reason": str(error)}
            )

    raise DataImportError(
        "Could not decode the uploaded text file.",
        code="ENCODING_ERROR",
        details={
            "reason": str(last_encoding_error)
            if last_encoding_error else None
        }
    )


def _read_excel_file(file_path, extension):
    """Read an Excel workbook without using the first row as headers."""

    if extension == ".xls":
        raise DataImportError(
            "Legacy .xls files are not currently supported. "
            "Please save your workbook as .xlsx.",
            code="UNSUPPORTED_EXCEL_FORMAT"
        )

    try:
        dataframe = pd.read_excel(
            file_path,
            header=None,
            dtype=object,
            engine="openpyxl",
            keep_default_na=False,
            na_filter=False
        )

        return FileReadResult(
            dataframe=dataframe,
            source_format="xlsx"
        )

    except ImportError as error:
        raise DataImportError(
            "The Excel reader dependency is unavailable.",
            code="EXCEL_DEPENDENCY_ERROR",
            details={"reason": str(error)}
        )

    except Exception as error:
        raise DataImportError(
            "Could not read the Excel workbook.",
            code="INVALID_EXCEL_FILE",
            details={"reason": str(error)}
        )


def read_tabular_file(file_path, original_filename):
    """
    Read an uploaded tabular file.

    This function is intentionally read-only.

    It does not:
      - Modify the original file.
      - Normalize the expression matrix.
      - Extract metadata.
      - Perform imputation.
      - Save TSV files.
    """

    path = Path(file_path)

    if not path.exists():
        raise DataImportError(
            "The uploaded file could not be found.",
            code="FILE_NOT_FOUND"
        )

    if path.stat().st_size == 0:
        raise DataImportError(
            "The uploaded file is empty.",
            code="EMPTY_FILE"
        )

    extension = Path(
        original_filename or path.name
    ).suffix.lower()

    if extension in TEXT_EXTENSIONS:

        result = _read_delimited_file(path)

    elif extension in EXCEL_EXTENSIONS:

        result = _read_excel_file(
            path,
            extension
        )

    else:

        raise DataImportError(
            f"Unsupported file extension: {extension or 'unknown'}. "
            "Supported formats: CSV, TSV, TXT and XLSX.",
            code="UNSUPPORTED_FILE_FORMAT"
        )

    if result.dataframe.empty:
        raise DataImportError(
            "The uploaded file contains no usable rows.",
            code="EMPTY_DATASET"
        )

    return result
