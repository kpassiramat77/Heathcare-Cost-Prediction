from __future__ import annotations

import re
from datetime import date, datetime, time
from typing import Any

from openpyxl import load_workbook


class ExcelParser:
    """Parse an uploaded Excel workbook and expose model metadata."""

    CELL_OR_RANGE_REF_REGEX = re.compile(
        r"(?<![A-Za-z0-9_])"
        r"(?:(?P<sheet1>'(?:[^']|'')+'|[A-Za-z0-9_.]+)!)?"
        r"(?P<cell1>\$?[A-Za-z]{1,3}\$?\d+)"
        r"(?::(?:(?P<sheet2>'(?:[^']|'')+'|[A-Za-z0-9_.]+)!)?(?P<cell2>\$?[A-Za-z]{1,3}\$?\d+))?"
    )

    LOOKUP_FUNCTIONS = ("VLOOKUP", "HLOOKUP", "INDEX", "MATCH", "XLOOKUP")

    def __init__(self, uploaded_xlsx: Any) -> None:
        self.workbook = load_workbook(uploaded_xlsx, data_only=False)
        self.sheet_names = list(self.workbook.sheetnames)
        self._sheet_name_by_lower = {name.lower(): name for name in self.sheet_names}

        self.cells_by_sheet: dict[str, list[dict[str, Any]]] = {
            sheet: [] for sheet in self.sheet_names
        }
        self._cell_lookup: dict[tuple[str, str], dict[str, Any]] = {}
        self._row_label_lookup: dict[tuple[str, str], str] = {}
        self._referenced_cells: set[tuple[str, str]] = set()

        self._parse_cells()
        self._parse_references()
        self._classify_cells()

    def _parse_cells(self) -> None:
        for sheet_name in self.sheet_names:
            worksheet = self.workbook[sheet_name]

            for row in worksheet.iter_rows():
                for cell in row:
                    if self._is_empty(cell.value):
                        continue

                    address = self._normalize_cell_address(cell.coordinate)
                    row_label_value = worksheet.cell(row=cell.row, column=1).value
                    row_label = (
                        str(row_label_value).strip()
                        if not self._is_empty(row_label_value)
                        else ""
                    )

                    formula = self._extract_formula(cell.value, cell.data_type)
                    cell_data = {
                        "sheet": sheet_name,
                        "address": address,
                        "row_label": row_label,
                        "value": cell.value,
                        "formula": formula,
                        "references": [],
                        "classification": "",
                    }

                    self.cells_by_sheet[sheet_name].append(cell_data)
                    self._cell_lookup[(sheet_name, address)] = cell_data
                    if row_label:
                        self._row_label_lookup[(sheet_name, address)] = row_label

    def _parse_references(self) -> None:
        for sheet_name, cells in self.cells_by_sheet.items():
            for cell in cells:
                formula = cell["formula"]
                if not formula:
                    continue

                refs = self._extract_references(formula, current_sheet=sheet_name)
                cell["references"] = refs
                for ref in refs:
                    self._referenced_cells.add((ref["sheet"], ref["address"]))

    def _classify_cells(self) -> None:
        for sheet_name, cells in self.cells_by_sheet.items():
            for cell in cells:
                formula = cell["formula"]
                value = cell["value"]
                address = cell["address"]

                if formula:
                    if any(func in formula.upper() for func in self.LOOKUP_FUNCTIONS):
                        cell["classification"] = "Lookup"
                    else:
                        cell["classification"] = "Calculation"
                    continue

                if isinstance(value, str):
                    text_value = value.strip()
                    if text_value and (
                        self._row_number(address) == 1
                        or (sheet_name, address) not in self._referenced_cells
                    ):
                        cell["classification"] = "Label"
                    else:
                        cell["classification"] = "Input"
                    continue

                if isinstance(value, (int, float, datetime, date, time)):
                    cell["classification"] = "Input"
                else:
                    cell["classification"] = "Input"

    def _extract_references(self, formula: str, current_sheet: str) -> list[dict[str, str]]:
        refs: list[dict[str, str]] = []
        seen: set[tuple[str, str]] = set()

        for match in self.CELL_OR_RANGE_REF_REGEX.finditer(formula):
            raw_sheet_1 = match.group("sheet1")
            raw_cell_1 = match.group("cell1")
            raw_sheet_2 = match.group("sheet2")
            raw_cell_2 = match.group("cell2")

            first_sheet = self._resolve_sheet_name(raw_sheet_1, current_sheet)
            first_cell = self._normalize_cell_address(raw_cell_1)
            key1 = (first_sheet, first_cell)
            if key1 not in seen:
                seen.add(key1)
                refs.append({"sheet": first_sheet, "address": first_cell})

            if raw_cell_2:
                # In ranges like Sheet1!A1:B10, the second cell inherits Sheet1.
                second_sheet_token = raw_sheet_2 if raw_sheet_2 is not None else raw_sheet_1
                second_sheet = self._resolve_sheet_name(second_sheet_token, current_sheet)
                second_cell = self._normalize_cell_address(raw_cell_2)

                key2 = (second_sheet, second_cell)
                if key2 not in seen:
                    seen.add(key2)
                    refs.append({"sheet": second_sheet, "address": second_cell})

        return refs

    def _resolve_sheet_name(self, sheet_token: str | None, current_sheet: str) -> str:
        if not sheet_token:
            return current_sheet

        cleaned = sheet_token
        if cleaned.startswith("'") and cleaned.endswith("'"):
            cleaned = cleaned[1:-1].replace("''", "'")

        if cleaned in self.workbook.sheetnames:
            return cleaned

        lower = cleaned.lower()
        if lower in self._sheet_name_by_lower:
            return self._sheet_name_by_lower[lower]

        return cleaned

    @staticmethod
    def _normalize_cell_address(address: str) -> str:
        return address.replace("$", "").upper()

    @staticmethod
    def _extract_formula(value: Any, data_type: str | None) -> str:
        if value is None:
            return ""

        if data_type == "f":
            text = str(value)
            return text if text.startswith("=") else f"={text}"

        if isinstance(value, str) and value.startswith("="):
            return value

        return ""

    @staticmethod
    def _is_empty(value: Any) -> bool:
        if value is None:
            return True
        if isinstance(value, str) and value.strip() == "":
            return True
        return False

    @staticmethod
    def _row_number(address: str) -> int:
        digits = "".join(ch for ch in address if ch.isdigit())
        return int(digits) if digits else -1

    def _build_readable_formula(self, formula: str, current_sheet: str) -> str:
        if not formula:
            return ""

        def replace_match(match: re.Match[str]) -> str:
            raw_sheet_1 = match.group("sheet1")
            raw_cell_1 = match.group("cell1")
            raw_sheet_2 = match.group("sheet2")
            raw_cell_2 = match.group("cell2")

            first_original = f"{raw_sheet_1}!{raw_cell_1}" if raw_sheet_1 else raw_cell_1
            first_sheet = self._resolve_sheet_name(raw_sheet_1, current_sheet)
            first_cell = self._normalize_cell_address(raw_cell_1)
            first_row_label = self._row_label_lookup.get((first_sheet, first_cell), "").strip()
            first_replacement = f"[{first_row_label}]" if first_row_label else first_original

            if not raw_cell_2:
                return first_replacement

            second_original = f"{raw_sheet_2}!{raw_cell_2}" if raw_sheet_2 else raw_cell_2
            second_sheet_token = raw_sheet_2 if raw_sheet_2 is not None else raw_sheet_1
            second_sheet = self._resolve_sheet_name(second_sheet_token, current_sheet)
            second_cell = self._normalize_cell_address(raw_cell_2)
            second_row_label = self._row_label_lookup.get(
                (second_sheet, second_cell), ""
            ).strip()
            second_replacement = f"[{second_row_label}]" if second_row_label else second_original

            return f"{first_replacement}:{second_replacement}"

        return self.CELL_OR_RANGE_REF_REGEX.sub(replace_match, formula)

    def get_sheet_dependencies(self) -> dict[str, list[str]]:
        dependencies: dict[str, set[str]] = {sheet: set() for sheet in self.sheet_names}

        for sheet_name, cells in self.cells_by_sheet.items():
            for cell in cells:
                if not cell["formula"]:
                    continue
                for ref in cell["references"]:
                    ref_sheet = ref["sheet"]
                    if ref_sheet != sheet_name:
                        dependencies[sheet_name].add(ref_sheet)

        return {sheet: sorted(list(dep_set)) for sheet, dep_set in dependencies.items()}

    def get_sheet_details(self, sheet_name: str) -> list[dict[str, Any]]:
        if sheet_name not in self.cells_by_sheet:
            return []

        details: list[dict[str, Any]] = []
        for cell in self.cells_by_sheet[sheet_name]:
            formula = cell["formula"]
            details.append(
                {
                    "Cell": cell["address"],
                    "Row Label": cell["row_label"],
                    "Type": cell["classification"],
                    "Original Formula": formula,
                    "Readable Formula": self._build_readable_formula(
                        formula, current_sheet=sheet_name
                    ),
                }
            )

        return details
