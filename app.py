import pandas as pd
import streamlit as st

from parser import ExcelParser


st.title("Excel Model Analyzer")

st.header("1) Upload Excel File")
uploaded_file = st.file_uploader("Upload a .xlsx file", type=["xlsx"])

if uploaded_file is not None:
    try:
        parser = ExcelParser(uploaded_file)
    except Exception as exc:
        st.error(f"Failed to parse workbook: {exc}")
        st.stop()

    st.header("2) Sheet Dependency Diagram")
    dependencies = parser.get_sheet_dependencies()

    graph_lines = ["digraph G {"]
    for sheet in dependencies.keys():
        graph_lines.append(f'  "{sheet}" [label="{sheet}"];')
    for dependent_sheet, source_sheets in dependencies.items():
        for source_sheet in source_sheets:
            graph_lines.append(f'  "{source_sheet}" -> "{dependent_sheet}";')
    graph_lines.append("}")

    st.graphviz_chart("\n".join(graph_lines))

    st.header("3) Sheet Details")
    selected_sheet = st.selectbox("Select a sheet", list(dependencies.keys()))
    details = parser.get_sheet_details(selected_sheet)

    if details:
        details_df = pd.DataFrame(
            details,
            columns=[
                "Cell",
                "Row Label",
                "Type",
                "Original Formula",
                "Readable Formula",
            ],
        )
        st.dataframe(details_df, use_container_width=True)
    else:
        st.info("No non-empty cells found in this sheet.")
