"""Generate a Power BI Desktop project from the pipeline's CSV exports."""

import argparse
import json
from pathlib import Path


SCHEMAS = "https://developer.microsoft.com/json-schemas/fabric/"
REPORT = "item/report/definition/"
TABLES = {
    "Evaluation": [
        ("cohort", "Cohort", "string"), ("method", "Method", "string"),
        ("eligible", "Eligible", "int64"), ("nonrenewals", "Non-renewals", "int64"),
        ("contacted", "Contact capacity", "int64"), ("captured", "Non-renewals captured", "int64"),
        ("precision", "Precision", "double"), ("recall", "Recall", "double"),
    ],
    "Outreach": [
        ("rank", "Rank", "int64"), ("PolID", "Customer ID", "string"),
        ("score", "Non-renewal score", "double"),
        ("tenure_segment", "Tenure segment", "string"),
    ],
    "Segments": [
        ("tenure_segment", "Tenure segment", "string"), ("eligible", "Eligible", "int64"),
        ("selected", "Selected", "int64"), ("coverage", "Outreach coverage", "double"),
    ],
}


def write(path, payload, schema=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if schema:
        payload = {"$schema": SCHEMAS + schema + "/schema.json", **payload}
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def table(name, path):
    types = {"string": "type text", "int64": "Int64.Type", "double": "type number"}
    fields = TABLES[name]
    columns = []
    for source, label, kind in fields:
        column = dict(name=label, dataType=kind, sourceColumn=source, summarizeBy="none")
        if kind == "double":
            column["formatString"] = "0.0%"
        columns.append(column)
    quoted = str(path.resolve()).replace('"', '""')
    transforms = ", ".join('{"' + field + '", ' + types[kind] + '}' for field, _, kind in fields)
    expression = [
        "let",
        f'    Source = Csv.Document(File.Contents("{quoted}"), [Delimiter=",", Encoding=65001, QuoteStyle=QuoteStyle.Csv]),',
        "    Headers = Table.PromoteHeaders(Source, [PromoteAllScalars=true]),",
        f'    Typed = Table.TransformColumnTypes(Headers, {{{transforms}}}, "en-US")',
        "in Typed",
    ]
    return dict(name=name, columns=columns, partitions=[
        dict(name=name, mode="import", source=dict(type="m", expression=expression))
    ])


def table_visual(entity, position, sort_column=None):
    def field(label):
        return {"Column": {"Expression": {"SourceRef": {"Entity": entity}}, "Property": label}}

    query = {"queryState": {"Values": {"projections": [
        dict(field=field(label), queryRef=f"{entity}.{label}", nativeQueryRef=label)
        for _, label, _ in TABLES[entity]
    ]}}}
    if sort_column:
        query["sortDefinition"] = {"sort": [{"field": field(sort_column), "direction": "Ascending"}]}
    x, y, width, height = position
    return dict(name=entity, position=dict(x=x, y=y, z=0, width=width, height=height),
                visual=dict(visualType="tableEx", query=query))


def build(evaluation, scores, output):
    inputs = {"Evaluation": evaluation, "Outreach": scores / "outreach.csv",
              "Segments": scores / "segments.csv"}
    for path in inputs.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    output.mkdir(parents=True, exist_ok=False)
    report = output / "Retention.Report"
    semantic = output / "Retention.SemanticModel"
    definition = report / "definition"
    pages = definition / "pages"
    write(output / "Retention.pbip", dict(version="1.0",
          artifacts=[{"report": {"path": report.name}}], settings={"enableAutoRecovery": True}),
          "pbip/pbipProperties/1.0.0")
    write(report / "definition.pbir", dict(version="4.0",
          datasetReference={"byPath": {"path": f"../{semantic.name}"}}),
          "item/report/definitionProperties/2.0.0")
    write(semantic / "definition.pbism", dict(version="1.0", settings={}),
          "item/semanticModel/definitionProperties/1.0.0")
    write(semantic / "model.bim", dict(name="Retention", compatibilityLevel=1600,
          model=dict(culture="en-US", defaultPowerBIDataSourceVersion="powerBI_V3",
                     tables=[table(name, path) for name, path in inputs.items()])))
    write(definition / "version.json", dict(version="2.0.0"), REPORT + "versionMetadata/1.0.0")
    write(definition / "report.json", dict(layoutOptimization="None", themeCollection={"baseTheme": {
        "name": "CY24SU06", "reportVersionAtImport": "5.55", "type": "SharedResources"
    }}), REPORT + "report/1.0.0")
    write(pages / "pages.json", dict(pageOrder=["Results", "Outreach"], activePageName="Results"),
          REPORT + "pagesMetadata/1.0.0")
    for page, label, visuals in [
        ("Results", "Historical evaluation", [("Evaluation", (24, 24, 1120, 360), None)]),
        ("Outreach", "Outreach queue", [("Outreach", (24, 24, 680, 620), "Rank"),
                                         ("Segments", (720, 24, 456, 280), None)]),
    ]:
        write(pages / page / "page.json", dict(name=page, displayName=label, width=1200,
              height=680, displayOption="FitToPage"), REPORT + "page/2.1.0")
        for entity, position, sort_column in visuals:
            write(pages / page / "visuals" / entity / "visual.json",
                  table_visual(entity, position, sort_column), REPORT + "visualContainer/2.9.0")
    print(output / "Retention.pbip")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evaluation", type=Path)
    parser.add_argument("scores", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.evaluation, args.scores, args.output)
