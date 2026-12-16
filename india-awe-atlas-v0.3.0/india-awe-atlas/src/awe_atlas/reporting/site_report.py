"""Site assessment report: JSON (complete, machine-readable), Markdown, CSV tables and PDF (reportlab).

Sections: study location, data sources, data period, methodology, atmospheric profile, validation,
AWE configuration, energy estimates, uncertainty, GIS constraints, limitations, references,
processing metadata. Sections without results state that they were not assessed.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from awe_atlas.pipeline import to_jsonable
from awe_atlas.utils.configuration import output_dir
from awe_atlas.utils.provenance import code_version, utcnow_iso

LIMITATIONS = [
    "Reanalysis winds are model estimates, not observations; grid-box values differ from point winds.",
    "ARCO-ERA5 0.25 deg fields are regridded, not the native ERA5 grid.",
    "Hourly/3-hourly data cannot resolve turbulence; turbulence intensity is not estimated from them.",
    "AWE energy uses a simplified massless quasi-steady pumping-cycle model (no gravity, inertia, transitions).",
    "Energy figures are modelled cycle energy, not measured electricity generation.",
    "Airspace screening is not aviation clearance; grid proximity is not connection capacity.",
    "Results from configurations with analyst-assumed parameters are demonstrations only.",
]

REFERENCES = [
    "Hersbach H. et al. (2020) The ERA5 global reanalysis. Q. J. R. Meteorol. Soc. 146:1999-2049. doi:10.1002/qj.3803",
    "Gelaro R. et al. (2017) The Modern-Era Retrospective Analysis for Research and Applications, Version 2 (MERRA-2). "
    "J. Climate 30:5419-5454. doi:10.1175/JCLI-D-16-0758.1",
    "Durre I. et al. (2018) Enhancing the data coverage in the Integrated Global Radiosonde Archive. "
    "J. Atmos. Oceanic Technol. 35:1753-1770. doi:10.1175/JTECH-D-17-0223.1",
    "Loyd M.L. (1980) Crosswind kite power. J. Energy 4(3):106-111. doi:10.2514/3.48021",
    "Schmehl R., Noom M., van der Vlugt R. (2013) Traction power generation with tethered wings. In: Airborne Wind "
    "Energy, Springer. doi:10.1007/978-3-642-39965-7_2",
    "van der Vlugt R., Bley A., Noom M., Schmehl R. (2019) Quasi-steady model of a pumping kite power system. "
    "Renew. Energy 131:83-99. doi:10.1016/j.renene.2018.07.023",
]


def build_report(site: dict, analysis: dict | None, awe_cfg: dict | None, validation: dict | None,
                 uncertainty: dict | None, screening: dict | None, feasibility: dict | None, sources: list[dict]) -> dict:
    return {"title": "India AWE Atlas — site assessment", "generated_utc": utcnow_iso(), "software_version": code_version(),
            "study_location": site, "data_sources": sources,
            "methodology": "See docs/methodology.md (vertical reconstruction, interpolation, validation, cycle model, UQ).",
            "atmospheric_profile": analysis or "not assessed", "validation": validation or "not assessed",
            "awe_configuration": awe_cfg or "not assessed", "uncertainty": uncertainty or "not assessed",
            "gis_constraints": screening or "not assessed", "feasibility": feasibility or "not assessed",
            "limitations": LIMITATIONS, "references": REFERENCES}


def export(report: dict, name: str) -> dict[str, Path]:
    d = output_dir() / "reports" / name
    d.mkdir(parents=True, exist_ok=True)
    js = to_jsonable(report)
    p_json = d / "report.json"
    p_json.write_text(json.dumps(js, indent=2, default=str))
    md = to_markdown(js)
    p_md = d / "report.md"
    p_md.write_text(md)
    out = {"json": p_json, "markdown": p_md}
    try:
        out["pdf"] = to_pdf(js, d / "report.pdf")
    except ImportError:
        pass
    return out


def to_markdown(js: dict) -> str:
    lines = [f"# {js['title']}", f"Generated {js['generated_utc']} — software {js['software_version']}", ""]
    for key in ("study_location", "data_sources", "atmospheric_profile", "validation", "awe_configuration",
                "uncertainty", "gis_constraints", "feasibility"):
        lines += [f"## {key.replace('_', ' ').title()}", "```json", json.dumps(js.get(key), indent=1, default=str)[:20000], "```", ""]
    lines += ["## Limitations"] + [f"- {l}" for l in js["limitations"]] + ["", "## References"] + [f"- {r}" for r in js["references"]]
    return "\n".join(lines)


def to_pdf(js: dict, path: Path) -> Path:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import Paragraph, Preformatted, SimpleDocTemplate, Spacer
    st = getSampleStyleSheet()
    flow = [Paragraph(js["title"], st["Title"]), Paragraph(f"Generated {js['generated_utc']} — software {js['software_version']}", st["Normal"]), Spacer(1, 12)]
    for key in ("study_location", "feasibility", "atmospheric_profile", "awe_configuration", "uncertainty", "validation",
                "gis_constraints", "data_sources"):
        flow.append(Paragraph(key.replace("_", " ").title(), st["Heading2"]))
        txt = json.dumps(js.get(key), indent=1, default=str)
        flow.append(Preformatted(txt[:6000] + ("\n… (truncated; see report.json)" if len(txt) > 6000 else ""), st["Code"]))
    flow.append(Paragraph("Limitations", st["Heading2"]))
    flow += [Paragraph(f"• {l}", st["Normal"]) for l in js["limitations"]]
    flow.append(Paragraph("References", st["Heading2"]))
    flow += [Paragraph(r, st["Normal"]) for r in js["references"]]
    SimpleDocTemplate(str(path), pagesize=A4).build(flow)
    return path


def tables_to_csv(tables: dict[str, pd.DataFrame], name: str) -> list[Path]:
    d = output_dir() / "tables" / name
    d.mkdir(parents=True, exist_ok=True)
    out = []
    for k, t in tables.items():
        p = d / f"{k}.csv"
        t.to_csv(p)
        out.append(p)
    return out
