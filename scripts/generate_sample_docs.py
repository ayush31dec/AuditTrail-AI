"""Generate the larger, multi-page sample PDFs used by the RAG app and the evaluation pipeline.

All companies, people and numbers are FICTIONAL teaching data for "Aldermoor Industries",
the made-up manufacturer in the four original sample documents. Facts are kept consistent
with those documents (Net-45 for low-risk vendors, EUR 250,000 / EUR 1,000,000 approval
thresholds, 2.2 percent duty on PLC units from Japan, ...).

Run from the repo root (reportlab is a dev dependency):

    uv run python scripts/generate_sample_docs.py

The output is deterministic (fixed random seed), so the golden Q&A dataset in
evals/golden_dataset.jsonl stays valid every time the PDFs are regenerated.
"""
from __future__ import annotations

import random
from datetime import date, timedelta
from pathlib import Path

from reportlab import rl_config
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

rl_config.invariant = 1  # no timestamps inside the PDFs: same input -> byte-identical files

OUT_DIR = Path(__file__).resolve().parents[1] / "sample_docs"
DISCLAIMER = "Fictional teaching data. All companies, people and figures are invented."

# ---------------------------------------------------------------------------
# Rendering helpers: a document is a list of simple blocks
#   ("h1", text) ("h2", text) ("p", text) ("bullets", [..]) ("table", header, rows) ("break",)
# ---------------------------------------------------------------------------

_styles = getSampleStyleSheet()
STYLES = {
    "title": ParagraphStyle("t", parent=_styles["Title"], fontSize=20, leading=24),
    "subtitle": ParagraphStyle("st", parent=_styles["Normal"], fontSize=11, leading=15, alignment=1),
    "h1": ParagraphStyle("h1", parent=_styles["Heading1"], fontSize=15, spaceBefore=10),
    "h2": ParagraphStyle("h2", parent=_styles["Heading2"], fontSize=12, spaceBefore=8),
    "p": ParagraphStyle("p", parent=_styles["BodyText"], fontSize=10, leading=14, spaceAfter=6),
    "cell": ParagraphStyle("c", parent=_styles["BodyText"], fontSize=8, leading=10),
}


def _table(header: list[str], rows: list[list], col_widths=None) -> Table:
    data = [[Paragraph(f"<b>{h}</b>", STYLES["cell"]) for h in header]]
    data += [[Paragraph(str(c), STYLES["cell"]) for c in row] for row in rows]
    table = Table(data, colWidths=col_widths, repeatRows=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f3a5f")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.25, colors.grey),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f2f5f9")]),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    return table


def render(filename: str, title: str, subtitle: str, blocks: list[tuple]) -> None:
    def _footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 7)
        canvas.drawString(2 * cm, 1.2 * cm, f"{title} - {DISCLAIMER}")
        canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {doc.page}")
        canvas.restoreState()

    story = [Spacer(1, 3 * cm), Paragraph(title, STYLES["title"]),
             Paragraph(subtitle, STYLES["subtitle"]), Spacer(1, 0.6 * cm),
             Paragraph(f"<i>{DISCLAIMER}</i>", STYLES["subtitle"]), PageBreak()]
    for block in blocks:
        kind = block[0]
        if kind in ("h1", "h2", "p"):
            story.append(Paragraph(block[1], STYLES[kind]))
        elif kind == "bullets":
            for item in block[1]:
                story.append(Paragraph(f"- {item}", STYLES["p"]))
        elif kind == "table":
            story.append(_table(block[1], block[2], block[3] if len(block) > 3 else None))
            story.append(Spacer(1, 0.4 * cm))
        elif kind == "break":
            story.append(PageBreak())
    OUT_DIR.mkdir(exist_ok=True)
    path = OUT_DIR / filename
    SimpleDocTemplate(str(path), pagesize=A4, title=title, author="Aldermoor Industries (fictional)",
                      leftMargin=2 * cm, rightMargin=2 * cm, topMargin=2 * cm, bottomMargin=2 * cm
                      ).build(story, onFirstPage=_footer, onLaterPages=_footer)
    print(f"wrote {path.relative_to(OUT_DIR.parent)}")


def eur(value: float) -> str:
    return f"EUR {value:,.0f}"


# Shared vendor universe (also used by the invoice register and the supplier scorecard)
VENDORS = [
    ("V-10017", "Voltane Drive Systems Co., Ltd.", "Japan", "Servo motors and PLC units", 82),
    ("V-10022", "Nordhafen Steel AG", "Germany", "Stainless steel sheet and tube", 77),
    ("V-10031", "Wisla Precision Castings Sp. z o.o.", "Poland", "Aluminium and steel castings", 71),
    ("V-10045", "Suzhou Brightline Electronics Ltd.", "China", "Sensors and control boards", 64),
    ("V-10052", "Rheinpack Folien GmbH", "Germany", "Packaging film and labels", 88),
    ("V-10058", "Atlas Pneumatics S.r.l.", "Italy", "Pneumatic cylinders and valves", 79),
    ("V-10063", "Porto Alegre Usinagem Ltda.", "Brazil", "Machined components", 58),
    ("V-10070", "Carolina Conveyor Inc.", "United States", "Conveyor modules", 81),
    ("V-10077", "Baltic Logistics UAB", "Lithuania", "Road freight services", 74),
    ("V-10084", "Helvetia Bearings AG", "Switzerland", "Precision bearings", 91),
    ("V-10091", "Kestrel IT Services Ltd.", "United Kingdom", "IT services and licences", 86),
    ("V-10098", "Danube Chemicals Kft.", "Hungary", "Lubricants and cleaning agents", 69),
    ("V-10105", "Shenzhen Ironleaf Hardware Co.", "China", "Fasteners and small hardware", 47),
    ("V-10112", "Lyon Automation SAS", "France", "Robot cells and integration", 83),
    ("V-10119", "Gdansk Marine Freight Sp. z o.o.", "Poland", "Sea freight forwarding", 72),
]


# ---------------------------------------------------------------------------
# 1. Master Supply Agreement with Voltane Drive Systems
# ---------------------------------------------------------------------------

def master_supply_agreement() -> None:
    rng = random.Random(117)
    b: list[tuple] = []
    b += [("h1", "Parties and background"),
          ("p", "This Master Supply Agreement (agreement number MSA-2024-0117) is made between Aldermoor "
                "Industries GmbH, Hamburg, Germany (the Buyer) and Voltane Drive Systems Co., Ltd., Osaka, "
                "Japan (the Supplier). The agreement is effective from 1 March 2024."),
          ("p", "The Supplier manufactures AC servo motors, servo drives and programmable logic controller "
                "(PLC) units used in Aldermoor filling and packaging lines. The Buyer wishes to secure a "
                "long-term, stable supply of these components for its plants in Hamburg (Germany), Wroclaw "
                "(Poland) and Suzhou (China). The estimated annual contract value is EUR 6.8 million."),
          ("p", "At onboarding the Supplier had a vendor credit score of 82 and was classified as low risk under "
                "the Aldermoor Procurement Policy. The Supplier passed sanctions screening against EU, US OFAC, "
                "UN and German export-control lists on 12 February 2024."),
          ("h1", "1. Definitions"),
          ("p", "In this agreement the following terms have the meanings set out below. Headings are for "
                "convenience only and do not affect interpretation.")]
    definitions = [
        ("Business Day", "A day other than a Saturday, Sunday or public holiday in Hamburg, Germany."),
        ("Components", "The servo motors, servo drives, PLC units and spare parts listed in Schedule A."),
        ("Purchase Order", "A written order for Components issued by the Buyer through its ERP system."),
        ("Delivery Date", "The date stated in a confirmed Purchase Order on which Components must be delivered."),
        ("Defect", "Any failure of a Component to conform to its specification, drawings or this agreement."),
        ("PPM", "Defective parts per million delivered, measured on a rolling twelve-month basis."),
        ("Contract Year", "Each period of twelve months starting on the effective date or an anniversary of it."),
        ("Price Index", "The German producer price index for electrical equipment published by Destatis."),
        ("Confidential Information", "All technical and commercial information disclosed by one party to the other."),
        ("Force Majeure Event", "An event beyond the reasonable control of the affected party, as described in clause 14."),
    ]
    b.append(("table", ["Term", "Meaning"], definitions, [4 * cm, 13 * cm]))
    b += [("h1", "2. Term and renewal"),
          ("p", "The agreement runs for an initial term of three years from the effective date. It then renews "
                "automatically for successive one-year periods unless either party gives written notice of "
                "non-renewal at least six months before the end of the current term."),
          ("p", "Either party may terminate the agreement for convenience by giving 180 days written notice. "
                "Purchase Orders confirmed before the notice date must still be fulfilled on their agreed terms."),
          ("h1", "3. Scope and volume commitment"),
          ("p", "The Buyer commits to a minimum annual purchase volume of 4,000 servo motors per Contract Year "
                "across all plants. If the Buyer purchases less than 85 percent of this minimum volume in a "
                "Contract Year, the Supplier may increase unit prices by up to 4 percent for the following "
                "Contract Year. Volumes above the commitment are supplied at the prices in Schedule A."),
          ("p", "The Supplier shall reserve production capacity equal to 120 percent of the rolling three-month "
                "forecast provided by the Buyer on the first Business Day of each month."),
          ("h1", "4. Prices and price adjustment"),
          ("p", "Prices are fixed in euro and stated in Schedule A. Prices are delivered prices under the agreed "
                "Incoterm and include packaging suitable for sea freight."),
          ("p", "Prices may be adjusted once per Contract Year, on the anniversary of the effective date, in line "
                "with the change in the Price Index over the previous twelve months. Any annual price increase "
                "is capped at 3.5 percent. Price decreases in the Price Index are passed on in full."),
          ("p", "Volume rebates are set out in Schedule C and are paid as a credit note within 60 days after the "
                "end of each Contract Year."),
          ("h1", "5. Ordering and forecasts"),
          ("p", "The Buyer issues Purchase Orders through its ERP system. The Supplier must confirm or reject each "
                "Purchase Order within 2 Business Days. A Purchase Order not rejected within that time is deemed "
                "confirmed. Each Purchase Order above EUR 250,000 must carry the approval of the Buyer's "
                "Department Head, and each Purchase Order above EUR 1,000,000 must carry CFO and Management "
                "Board approval, in line with the Aldermoor Procurement Policy."),
          ("h1", "6. Delivery, lead times and Incoterms"),
          ("p", "All deliveries are made DAP Hamburg (Incoterms 2020) unless a Purchase Order names another "
                "Aldermoor plant. Title and risk pass to the Buyer when the Components are made available at "
                "the named place of destination."),
          ("p", "The standard lead time is 8 weeks from Purchase Order confirmation. The Buyer may request "
                "expedited delivery with a lead time of 3 weeks, for which the Supplier may charge a surcharge "
                "of 12 percent of the order value."),
          ("h1", "7. Late delivery and liquidated damages"),
          ("p", "If Components are delivered after the Delivery Date for reasons attributable to the Supplier, "
                "the Supplier shall pay liquidated damages of 0.5 percent of the value of the late order for each "
                "full week of delay. Liquidated damages are capped at 10 percent of the value of the late order."),
          ("p", "If a delay exceeds six weeks, the Buyer may in addition cancel the late order without liability "
                "and source the Components elsewhere at the Supplier's cost for the price difference."),
          ("h1", "8. Invoicing and payment terms"),
          ("p", "The Supplier invoices each delivery separately, quoting the Purchase Order number and the "
                "agreement number MSA-2024-0117. Invoices without a valid Purchase Order number are returned."),
          ("p", "Payment terms are Net-45 days from receipt of a correct invoice. The Buyer may take an early "
                "payment discount of 1.5 percent if it pays within 10 days of invoice receipt."),
          ("p", "Invoices are paid only after a successful three-way match between Purchase Order, goods receipt "
                "and invoice. Price differences above 2 percent or EUR 500 per invoice line, whichever is lower, "
                "block the invoice for payment until resolved."),
          ("h1", "9. Quality requirements"),
          ("p", "The Supplier shall maintain ISO 9001 certification and an IATF-style quality management system. "
                "The target defect rate is 150 PPM. If the rolling defect rate exceeds 500 PPM, the Supplier must "
                "submit a corrective action plan (8D report) within 10 Business Days."),
          ("p", "The Buyer may audit the Supplier's production sites with 15 Business Days notice, up to twice "
                "per Contract Year, and at any time following a critical quality incident."),
          ("h1", "10. Warranty"),
          ("p", "The Supplier warrants that Components are free from Defects for 24 months from delivery. During "
                "the warranty period the Supplier shall repair or replace defective Components free of charge "
                "within 10 Business Days and reimburse reasonable removal and installation costs."),
          ("h1", "11. Liability and insurance"),
          ("p", "Each party's total liability under this agreement in any Contract Year is limited to 150 percent "
                "of the annual contract value, except for liability for death, personal injury, wilful misconduct, "
                "gross negligence or breach of confidentiality, which is unlimited."),
          ("p", "The Supplier shall maintain product liability insurance with cover of at least EUR 10 million per "
                "occurrence and provide a certificate of insurance each Contract Year."),
          ("h1", "12. Compliance, sanctions and ethics"),
          ("p", "The Supplier shall comply with the Aldermoor Supplier Code of Conduct, applicable anti-bribery "
                "laws and export-control rules. The Supplier must notify the Buyer within 2 Business Days if it, "
                "or any of its owners, becomes subject to sanctions. A sanctions match entitles the Buyer to "
                "terminate the agreement immediately."),
          ("h1", "13. Confidentiality"),
          ("p", "Each party shall keep the other party's Confidential Information secret and use it only for this "
                "agreement. The confidentiality obligations survive for five years after the agreement ends."),
          ("h1", "14. Force majeure"),
          ("p", "A party affected by a Force Majeure Event must notify the other party within 5 Business Days. "
                "Obligations are suspended for the duration of the event. If a Force Majeure Event lasts more "
                "than 90 days, either party may terminate the affected Purchase Orders without liability."),
          ("h1", "15. Governing law and disputes"),
          ("p", "This agreement is governed by the laws of the Federal Republic of Germany, excluding the UN "
                "Convention on Contracts for the International Sale of Goods (CISG). Disputes are finally settled "
                "by arbitration under the rules of the German Arbitration Institute (DIS), seated in Hamburg, "
                "in the English language."),
          ("h1", "16. Signatures"),
          ("p", "Signed for Aldermoor Industries GmbH by Dr. Katrin Feldmann (Chief Procurement Officer) and "
                "Markus Oberle (Chief Financial Officer). Signed for Voltane Drive Systems Co., Ltd. by Hiroshi "
                "Tanabe (Managing Director, Europe)."),
          ("break",)]

    # Schedule A: long price list
    b += [("h1", "Schedule A - Component price list (valid from 1 March 2024)"),
          ("p", "Unit prices in euro, delivered DAP Hamburg. Minimum order quantity (MOQ) per Purchase Order line.")]
    rows = []
    families = [("VDS-SM", "AC servo motor", 380, 1900), ("VDS-SD", "Servo drive", 450, 2400),
                ("VDS-PLC", "PLC control unit", 900, 5200), ("VDS-IO", "PLC I/O module", 120, 640),
                ("VDS-CB", "Encoder cable set", 35, 180), ("VDS-SP", "Spare parts kit", 60, 420)]
    for prefix, name, low, high in families:
        for i in range(1, 13):
            power = rng.choice(["0.4 kW", "0.75 kW", "1.5 kW", "2.0 kW", "3.5 kW", "5.0 kW", "-"])
            rows.append([f"{prefix}-{100 + i * 7}", f"{name} {power if power != '-' else 'standard'}",
                         f"{rng.uniform(low, high):,.2f}", rng.choice([5, 10, 20, 25, 50]),
                         rng.choice(["8 weeks", "8 weeks", "6 weeks", "10 weeks"])])
    rows[0] = ["VDS-SM-107", "AC servo motor 1.5 kW (flagship model)", "1,240.00", 10, "8 weeks"]
    rows[24] = ["VDS-PLC-107", "PLC control unit, 64 I/O (tariff heading 8537 10)", "3,180.00", 5, "8 weeks"]
    b.append(("table", ["Part number", "Description", "Unit price (EUR)", "MOQ", "Lead time"], rows,
              [3 * cm, 7 * cm, 3 * cm, 1.5 * cm, 2.5 * cm]))

    b += [("break",), ("h1", "Schedule B - Supplier performance KPIs"),
          ("p", "Performance is reviewed in a quarterly business review (QBR). Two consecutive quarters below the "
                "minimum level on any KPI place the Supplier on a formal improvement plan.")]
    b.append(("table", ["KPI", "Target", "Minimum acceptable", "Measurement"], [
        ["On-time in-full delivery (OTIF)", "97 percent", "92 percent", "Monthly, per Purchase Order line"],
        ["Quality defect rate", "150 PPM", "500 PPM", "Rolling 12 months"],
        ["Purchase Order confirmation time", "1 Business Day", "2 Business Days", "Monthly average"],
        ["Invoice accuracy (first-time match)", "98 percent", "95 percent", "Quarterly"],
        ["8D report closure", "30 days", "45 days", "Per incident"],
        ["Forecast capacity reservation", "120 percent", "100 percent", "Monthly"],
    ], [5 * cm, 3 * cm, 3.5 * cm, 5.5 * cm]))

    b += [("h1", "Schedule C - Volume rebates"),
          ("p", "Rebates are calculated on net invoiced value per Contract Year, excluding expedite surcharges.")]
    b.append(("table", ["Annual net purchases", "Rebate"], [
        ["Up to EUR 5 million", "0 percent"],
        ["Above EUR 5 million up to EUR 8 million", "2 percent on the full amount"],
        ["Above EUR 8 million", "3.5 percent on the full amount"],
    ], [9 * cm, 8 * cm]))

    b += [("h1", "Schedule D - Plant delivery addresses and contacts"),
          ("table", ["Plant", "Address", "Receiving hours", "Contact"], [
              ["Hamburg (DE)", "Billstrasse 210, 20539 Hamburg", "06:00-18:00 Mon-Fri", "Goods receipt team HH"],
              ["Wroclaw (PL)", "ul. Logistyczna 14, 55-040 Wroclaw", "06:00-22:00 Mon-Sat", "Magazyn WRO"],
              ["Suzhou (CN)", "88 Xinghu Street, Suzhou Industrial Park", "08:00-17:00 Mon-Fri", "Warehouse SZ"],
          ], [3 * cm, 6.5 * cm, 3.5 * cm, 4 * cm])]

    render("aldermoor_master_supply_agreement_voltane.pdf",
           "Master Supply Agreement MSA-2024-0117",
           "Aldermoor Industries GmbH and Voltane Drive Systems Co., Ltd. - servo motors, drives and PLC units", b)


# ---------------------------------------------------------------------------
# 2. Internal audit report: procure-to-pay
# ---------------------------------------------------------------------------

def internal_audit_report() -> None:
    rng = random.Random(2024)
    b: list[tuple] = []
    b += [("h1", "1. Executive summary"),
          ("p", "Internal Audit report IA-2024-07 covers the procure-to-pay (P2P) process of Aldermoor Industries "
                "for the period 1 January 2024 to 30 September 2024. The report was issued on 15 November 2024 to "
                "the Audit Committee, the CFO Markus Oberle and the Chief Procurement Officer Dr. Katrin Feldmann."),
          ("p", "The overall audit rating is Needs Improvement. Internal Audit uses three ratings: Satisfactory, "
                "Needs Improvement and Unsatisfactory. Seven findings were raised: two rated High, three rated "
                "Medium and two rated Low."),
          ("p", "The audit covered three plants: Hamburg (Germany), Wroclaw (Poland) and Suzhou (China). Total "
                "third-party spend in scope was EUR 1.12 billion. Internal Audit tested a sample of 420 invoices, "
                "180 purchase orders and 95 vendor master data changes."),
          ("p", "The most significant issues are purchase orders split to stay below the EUR 250,000 approval "
                "threshold and duplicate invoice payments. Both indicate that preventive controls in the ERP "
                "system are not configured as the Procurement Policy requires."),
          ("h1", "2. Scope and approach"),
          ("p", "The audit assessed the design and operating effectiveness of controls over vendor onboarding, "
                "purchase requisitions, purchase order approval, goods receipt, invoice processing, three-way "
                "matching and payment runs. Data analytics were run on the full population of 61,350 invoices "
                "posted in the period, and detailed testing was performed on samples."),
          ("p", "Out of scope were capital expenditure projects above EUR 5 million, intercompany purchases and "
                "travel expenses, which are covered by separate audits in the 2025 audit plan."),
          ("h1", "3. Summary of findings"),
          ("table", ["No.", "Finding", "Rating", "Owner", "Due date"], [
              ["F1", "Purchase orders split to avoid approval thresholds", "High", "Chief Procurement Officer", "31 March 2025"],
              ["F2", "Duplicate invoices paid", "High", "Head of Accounts Payable", "28 February 2025"],
              ["F3", "Vendors onboarded without completed sanctions screening", "Medium", "Head of Procurement Suzhou", "31 January 2025"],
              ["F4", "High rate of three-way match exceptions", "Medium", "Head of Accounts Payable", "30 April 2025"],
              ["F5", "Maverick spend without purchase order", "Medium", "Chief Procurement Officer", "30 June 2025"],
              ["F6", "Inactive vendors not blocked in vendor master", "Low", "Master Data Manager", "31 March 2025"],
              ["F7", "Payment terms not aligned with Procurement Policy", "Low", "Head of Treasury", "31 May 2025"],
          ], [1.2 * cm, 6.8 * cm, 1.8 * cm, 4.2 * cm, 3 * cm]),
          ("break",),
          ("h1", "4. Detailed findings"),
          ("h2", "F1 - Purchase orders split to avoid approval thresholds (High)"),
          ("p", "Data analytics identified 37 cases where two or more purchase orders were raised to the same vendor "
                "within five days, each below EUR 250,000 but together above it. The combined value of these split "
                "purchase orders was EUR 11.2 million. 29 of the 37 cases were at the Wroclaw plant."),
          ("p", "Risk: Purchases bypass Department Head approval, which weakens spend control and may hide "
                "conflicts of interest."),
          ("p", "Recommendation: Configure an ERP check that aggregates purchase orders per vendor over a rolling "
                "30-day window and routes them to the correct approver. Report split-order alerts monthly to the CFO."),
          ("p", "Management response: Agreed. The Chief Procurement Officer will implement the aggregation check "
                "by 31 March 2025."),
          ("h2", "F2 - Duplicate invoices paid (High)"),
          ("p", "Internal Audit found 14 duplicate invoices that were paid twice, with a total value of EUR 486,300. "
                "Most duplicates had a changed invoice number format (for example an added suffix or leading zero). "
                "As of the report date, EUR 312,000 had been recovered from vendors, leaving EUR 174,300 outstanding."),
          ("p", "Recommendation: Activate fuzzy duplicate-invoice checks (same vendor, amount and date within "
                "7 days) before payment, and review the payment run proposal for duplicates."),
          ("p", "Management response: Agreed. The Head of Accounts Payable will activate the check by 28 February 2025 "
                "and pursue recovery of the outstanding amount."),
          ("h2", "F3 - Vendors onboarded without completed sanctions screening (Medium)"),
          ("p", "At the Suzhou plant, 9 new vendors received purchase orders before sanctions screening was "
                "completed. No sanctions matches were found when screening was completed retrospectively. The "
                "Procurement Policy requires screening against EU, US OFAC, UN and German export-control lists "
                "before any purchase order is released."),
          ("p", "Recommendation: Block purchase order creation for vendors without a screening flag in the vendor "
                "master."),
          ("h2", "F4 - High rate of three-way match exceptions (Medium)"),
          ("p", "The three-way match exception rate was 6.8 percent of invoices against a target of 2 percent. "
                "Price variances caused 58 percent of exceptions and quantity variances caused 31 percent. "
                "Exceptions took an average of 19 days to resolve, which caused late payments and lost early "
                "payment discounts estimated at EUR 0.9 million."),
          ("h2", "F5 - Maverick spend without purchase order (Medium)"),
          ("p", "Spend without a purchase order (maverick spend) was 18 percent of indirect spend, against a target "
                "of 10 percent. The largest categories were facility maintenance, marketing services and IT "
                "subscriptions."),
          ("h2", "F6 - Inactive vendors not blocked in vendor master (Low)"),
          ("p", "212 vendors with no transactions in the past 24 months were not blocked for posting. Inactive "
                "vendor accounts increase the risk of fraudulent payments."),
          ("h2", "F7 - Payment terms not aligned with Procurement Policy (Low)"),
          ("p", "23 low-risk vendors (credit score of 75 or higher) were paid on Net-30 terms instead of the "
                "standard Net-45 terms required by the Procurement Policy. Internal Audit estimates the working "
                "capital impact at EUR 4.1 million of cash paid earlier than necessary."),
          ("break",),
          ("h1", "5. Key metrics by plant"),
          ("table", ["Metric", "Hamburg", "Wroclaw", "Suzhou", "Group"], [
              ["Spend in scope (EUR million)", "612", "301", "207", "1,120"],
              ["Invoices posted", "29,840", "18,220", "13,290", "61,350"],
              ["Three-way match exceptions", "5.1%", "8.9%", "7.6%", "6.8%"],
              ["Split purchase order cases", "5", "29", "3", "37"],
              ["Duplicate invoices paid", "6", "3", "5", "14"],
              ["Maverick spend (share of indirect)", "15%", "21%", "22%", "18%"],
              ["Average invoice cycle time (days)", "11", "16", "14", "13"],
          ], [5.5 * cm, 2.8 * cm, 2.8 * cm, 2.8 * cm, 3 * cm]),
          ("h1", "6. Follow-up of prior audit actions"),
          ("p", "Of the 11 actions from the 2023 P2P audit (IA-2023-04), 8 are closed, 2 are in progress and 1 is "
                "overdue. The overdue action concerns segregation of duties between vendor master maintenance and "
                "payment release at the Suzhou plant.")]

    # Appendix: sample of tested exceptions (long table)
    b += [("break",), ("h1", "Appendix A - Sample of tested invoice exceptions"),
          ("p", "The table lists invoices from the detailed test sample that showed an exception. Amounts in euro.")]
    rows = []
    types = ["Price variance", "Quantity variance", "Missing goods receipt", "Duplicate", "No PO", "Late approval"]
    start = date(2024, 1, 3)
    for i in range(1, 121):
        vendor = rng.choice(VENDORS)
        plant = rng.choice(["Hamburg", "Wroclaw", "Suzhou"])
        rows.append([f"EX-{i:03d}", (start + timedelta(days=rng.randint(0, 270))).isoformat(), plant,
                     vendor[1], rng.choice(types), f"{rng.uniform(800, 95000):,.2f}",
                     rng.choice(["Resolved", "Resolved", "Open", "Recovered"])])
    b.append(("table", ["Ref", "Date", "Plant", "Vendor", "Exception type", "Amount", "Status"], rows,
              [1.3 * cm, 2 * cm, 1.8 * cm, 4.6 * cm, 3 * cm, 2.2 * cm, 2 * cm]))

    b += [("break",), ("h1", "Appendix B - Rating definitions"),
          ("table", ["Rating", "Meaning"], [
              ["High", "A significant control weakness that could cause material loss or a compliance breach. "
                       "Must be fixed within 6 months."],
              ["Medium", "A control weakness that could cause loss or inefficiency. Must be fixed within 9 months."],
              ["Low", "A minor weakness or improvement opportunity. Must be fixed within 12 months."],
          ], [3 * cm, 14 * cm]),
          ("h1", "Appendix C - Distribution list"),
          ("p", "Audit Committee; Management Board; Markus Oberle, CFO; Dr. Katrin Feldmann, Chief Procurement "
                "Officer; Plant Managers Hamburg, Wroclaw and Suzhou; Head of Accounts Payable; Head of Treasury; "
                "External auditor (for information). Lead auditor: Sofia Brandt, Head of Internal Audit.")]

    render("aldermoor_internal_audit_p2p_2024.pdf",
           "Internal Audit Report IA-2024-07: Procure-to-Pay Review",
           "Aldermoor Industries - audit period 1 January to 30 September 2024", b)


# ---------------------------------------------------------------------------
# 3. Vendor invoice register Q3 2024
# ---------------------------------------------------------------------------

def invoice_register() -> None:
    rng = random.Random(3)
    b: list[tuple] = []
    b += [("h1", "1. Summary for Q3 2024"),
          ("p", "This register summarises vendor invoices received by Aldermoor Industries in the third quarter "
                "of 2024 (1 July to 30 September 2024). It is prepared by Accounts Payable for the monthly "
                "finance review and the Treasury cash forecast."),
          ("p", "In Q3 2024 Accounts Payable received 3,184 vendor invoices with a total value of EUR 268.4 "
                "million. Days payable outstanding (DPO) at 30 September 2024 was 52 days, compared with 49 days "
                "at 30 June 2024."),
          ("table", ["Month", "Invoices received", "Invoice value (EUR million)", "Paid on time"], [
              ["July 2024", "1,041", "86.9", "91%"],
              ["August 2024", "968", "79.2", "89%"],
              ["September 2024", "1,175", "102.3", "93%"],
              ["Q3 2024 total", "3,184", "268.4", "91%"],
          ], [4 * cm, 4 * cm, 5 * cm, 4 * cm]),
          ("h1", "2. Top vendors by invoiced value"),
          ("table", ["Rank", "Vendor", "Country", "Invoiced Q3 (EUR)", "Invoices"], [
              ["1", "Nordhafen Steel AG", "Germany", "21,480,000", "212"],
              ["2", "Lyon Automation SAS", "France", "14,920,000", "41"],
              ["3", "Wisla Precision Castings Sp. z o.o.", "Poland", "11,350,000", "188"],
              ["4", "Carolina Conveyor Inc.", "United States", "8,760,000", "37"],
              ["5", "Rheinpack Folien GmbH", "Germany", "6,410,000", "264"],
              ["6", "Suzhou Brightline Electronics Ltd.", "China", "5,980,000", "143"],
              ["7", "Atlas Pneumatics S.r.l.", "Italy", "4,270,000", "96"],
              ["8", "Helvetia Bearings AG", "Switzerland", "3,050,000", "71"],
              ["9", "Gdansk Marine Freight Sp. z o.o.", "Poland", "2,640,000", "118"],
              ["10", "Voltane Drive Systems Co., Ltd.", "Japan", "1,740,000", "22"],
          ], [1.3 * cm, 6.5 * cm, 3 * cm, 3.7 * cm, 2.5 * cm]),
          ("h1", "3. Invoice aging at 30 September 2024"),
          ("p", "Open (unpaid) invoices at quarter end totalled EUR 58.7 million. The aging profile is shown below. "
                "Invoices more than 90 days past due are reviewed weekly by the Head of Accounts Payable."),
          ("table", ["Aging bucket", "Share of open value", "Open value (EUR million)"], [
              ["Not yet due", "71%", "41.7"], ["1-30 days past due", "18%", "10.6"],
              ["31-60 days past due", "6%", "3.5"], ["61-90 days past due", "3%", "1.8"],
              ["More than 90 days past due", "2%", "1.1"],
          ], [6 * cm, 5 * cm, 6 * cm]),
          ("h1", "4. Disputed invoices"),
          ("p", "At 30 September 2024, 41 invoices with a total value of EUR 2.9 million were in dispute. The largest "
                "dispute is invoice NS-88213 from Nordhafen Steel AG for EUR 412,500, where the invoiced price for "
                "stainless steel sheet was 6.4 percent above the purchase order price because the vendor applied an "
                "alloy surcharge that is not in the framework contract."),
          ("p", "The second largest dispute is invoice CC-55102 from Carolina Conveyor Inc. for EUR 268,900, relating "
                "to conveyor modules delivered to Hamburg with missing safety guards (quantity and quality dispute)."),
          ("h1", "5. Early payment discounts"),
          ("p", "Accounts Payable captured EUR 1.26 million of early payment discounts in Q3 2024 and missed "
                "discounts worth EUR 0.31 million, mainly because of blocked invoices from three-way match "
                "exceptions. Voltane Drive Systems offers 1.5 percent for payment within 10 days under agreement "
                "MSA-2024-0117."),
          ("h1", "6. Currency mix"),
          ("table", ["Invoice currency", "Share of Q3 value"], [
              ["EUR", "68%"], ["USD", "14%"], ["CNY", "9%"], ["PLN", "6%"], ["JPY", "2%"], ["Other", "1%"],
          ], [8 * cm, 9 * cm]),
          ("break",),
          ("h1", "Appendix - Invoice register extract (invoices above EUR 25,000)"),
          ("p", "Extract of the AP sub-ledger. Status codes: PAID = paid, OPEN = approved and awaiting payment run, "
                "BLOCK = blocked for payment (three-way match exception), DISP = in dispute.")]
    rows = []
    start = date(2024, 7, 1)
    for i in range(1, 261):
        vid, vname, _country, _cat, score = rng.choice(VENDORS)
        inv_date = start + timedelta(days=rng.randint(0, 91))
        terms = 45 if score >= 75 else 30
        amount = rng.uniform(25000, 640000)
        status = rng.choices(["PAID", "OPEN", "BLOCK", "DISP"], [70, 18, 9, 3])[0]
        rows.append([f"AP-24Q3-{i:04d}", vid, vname, inv_date.isoformat(),
                     (inv_date + timedelta(days=terms)).isoformat(), f"{amount:,.2f}", f"PO-45{rng.randint(10000, 99999)}",
                     status])
    rows[56] = ["AP-24Q3-0057", "V-10022", "Nordhafen Steel AG", "2024-08-14", "2024-09-28", "412,500.00",
                "PO-4581734", "DISP"]
    rows[132] = ["AP-24Q3-0133", "V-10017", "Voltane Drive Systems Co., Ltd.", "2024-09-02", "2024-10-17",
                 "186,240.00", "PO-4590215", "OPEN"]
    b.append(("table", ["AP doc", "Vendor ID", "Vendor", "Invoice date", "Due date", "Amount (EUR)", "PO", "Status"],
              rows, [2.4 * cm, 1.6 * cm, 3.6 * cm, 1.9 * cm, 1.9 * cm, 2.1 * cm, 2.2 * cm, 1.3 * cm]))

    render("aldermoor_vendor_invoice_register_q3_2024.pdf",
           "Vendor Invoice Register - Q3 2024",
           "Aldermoor Industries - Accounts Payable quarterly summary", b)


# ---------------------------------------------------------------------------
# 4. Treasury and FX risk policy
# ---------------------------------------------------------------------------

def treasury_policy() -> None:
    b: list[tuple] = []
    b += [("h1", "1. Purpose and status"),
          ("p", "This Treasury and Foreign Exchange (FX) Risk Policy, version 3.2, sets the rules for managing "
                "liquidity, currency risk, interest rate risk and bank counterparty risk at Aldermoor Industries. "
                "It was approved by the Management Board on 9 December 2024 and is effective from 1 January 2025. "
                "It replaces version 3.1 dated March 2022."),
          ("p", "The policy applies to Aldermoor Industries GmbH and all 40 subsidiaries. Subsidiaries may not "
                "enter into derivative contracts with banks directly; all hedging is executed by Group Treasury "
                "in Hamburg."),
          ("h1", "2. Roles and responsibilities"),
          ("bullets", [
              "Management Board: approves this policy and any exception to the hedging limits.",
              "CFO (Markus Oberle): owns the policy and approves hedges with tenors above 12 months.",
              "Head of Treasury (Jonas Wieland): executes hedges, manages bank relationships and reports monthly.",
              "Subsidiary finance managers: provide 12-month rolling currency exposure forecasts every month.",
              "Internal Audit: reviews compliance with this policy at least every two years."]),
          ("h1", "3. Liquidity management"),
          ("p", "The Group must keep minimum liquidity of EUR 300 million at all times, consisting of cash and "
                "undrawn committed credit facilities. Cash in the euro area is concentrated daily in a zero-balancing "
                "cash pool with the header account in Hamburg. Subsidiaries in China and Brazil, where cash pooling "
                "is restricted, repatriate surplus cash through dividends or intercompany loans."),
          ("p", "The Group revolving credit facility of EUR 500 million matures in June 2029. The net debt to EBITDA "
                "ratio must stay below 2.5x; the covenant in the facility agreement is 3.0x."),
          ("h1", "4. Currency risk"),
          ("p", "Aldermoor reports in euro. Its main foreign currency exposures are USD, CNY, PLN, JPY and BRL. "
                "Transaction exposures arise from sales invoiced in foreign currency and from purchases of "
                "components, for example JPY purchases of servo motors and PLC units from Japanese suppliers."),
          ("h2", "4.1 Hedge ratios"),
          ("p", "Highly probable forecast exposures are hedged within the following ranges. Treasury may choose a "
                "ratio within the range based on market conditions."),
          ("table", ["Exposure horizon", "Hedge ratio range", "Approval"], [
              ["Booked exposures (invoices issued or received)", "90 to 100 percent", "Head of Treasury"],
              ["Forecast exposures 0 to 6 months", "60 to 80 percent", "Head of Treasury"],
              ["Forecast exposures 7 to 12 months", "30 to 50 percent", "Head of Treasury"],
              ["Forecast exposures beyond 12 months", "0 percent unless approved", "CFO"],
          ], [7 * cm, 5 * cm, 5 * cm]),
          ("h2", "4.2 Permitted and prohibited instruments"),
          ("p", "Permitted instruments are FX forwards, FX swaps and plain-vanilla purchased FX options. Written "
                "(sold) options, exotic options, leveraged products and any transaction for speculative purposes "
                "are prohibited. Every hedge must be linked to an identified underlying exposure."),
          ("h2", "4.3 Hedge accounting"),
          ("p", "Where possible, hedges of forecast purchases and sales are designated as cash flow hedges under "
                "IFRS 9. Hedge documentation must be completed on the trade date."),
          ("h1", "5. Interest rate risk"),
          ("p", "At least 50 percent and at most 80 percent of gross financial debt must carry a fixed interest "
                "rate, either directly or through interest rate swaps."),
          ("h1", "6. Counterparty risk"),
          ("p", "Derivatives and deposits are placed only with banks rated at least A- by S&P (or A3 by Moody's). "
                "The maximum exposure to any single bank, including deposits and positive derivative market values, "
                "is EUR 150 million. If a bank is downgraded below A-, Treasury must reduce exposure to it within "
                "30 days."),
          ("h1", "7. Payments and fraud prevention"),
          ("p", "All payments require two authorised signatures in the payment system (four-eyes principle). "
                "Changes to vendor bank details must be confirmed by a call-back to a known vendor contact before "
                "the next payment run. Urgent manual payments above EUR 100,000 require approval by the Head of "
                "Treasury and the CFO."),
          ("h1", "8. Reporting"),
          ("p", "Treasury reports monthly to the CFO on liquidity headroom, hedge ratios by currency, bank "
                "exposures and policy breaches. A summary is presented quarterly to the Audit Committee. Any policy "
                "breach must be reported to the CFO within 1 Business Day."),
          ("break",),
          ("h1", "Appendix A - FX sensitivity (illustrative)"),
          ("p", "Impact on EBITDA of a 10 percent appreciation of the euro against each currency, before hedging, "
                "based on the FY2024 net exposure.")]
    b.append(("table", ["Currency", "Net exposure FY2024 (EUR million)", "EBITDA impact of 10% EUR appreciation"], [
        ["USD", "+214", "-21.4"], ["CNY", "+96", "-9.6"], ["PLN", "-71", "+7.1"],
        ["JPY", "-38", "+3.8"], ["BRL", "+29", "-2.9"],
    ], [4 * cm, 6 * cm, 7 * cm]))
    b += [("h1", "Appendix B - Approved bank counterparties (January 2025)"),
          ("table", ["Bank", "S&P rating", "Limit (EUR million)", "Main use"], [
              ["Hanseatic Commerzbank (fictional)", "A", "150", "Cash pool, FX forwards"],
              ["Nordic Union Bank (fictional)", "AA-", "150", "FX forwards, deposits"],
              ["Banco Atlantico do Sul (fictional)", "A-", "60", "BRL accounts"],
              ["Yangtze Commercial Bank (fictional)", "A", "80", "CNY accounts"],
              ["Vistula Bank Polska (fictional)", "A-", "50", "PLN accounts"],
          ], [6 * cm, 2.5 * cm, 3.5 * cm, 5 * cm]),
          ("h1", "Appendix C - Delegation of authority for treasury transactions"),
          ("table", ["Transaction", "Head of Treasury", "CFO", "Management Board"], [
              ["FX hedge up to 12 months", "Up to EUR 50 million per trade", "Up to EUR 150 million", "Above EUR 150 million"],
              ["FX hedge above 12 months", "Not allowed", "Up to EUR 50 million", "Above EUR 50 million"],
              ["Interest rate swap", "Not allowed", "Up to EUR 100 million", "Above EUR 100 million"],
              ["New bank account", "Approves", "Informed", "-"],
              ["New credit facility", "Prepares", "Recommends", "Approves"],
          ], [4.5 * cm, 4.5 * cm, 4 * cm, 4 * cm]),
          ("h1", "Appendix D - Glossary"),
          ("table", ["Term", "Meaning"], [
              ["Booked exposure", "A foreign currency amount from an issued or received invoice."],
              ["Forecast exposure", "A highly probable future foreign currency cash flow from the business plan."],
              ["Hedge ratio", "Hedged amount divided by exposure amount for a currency and time bucket."],
              ["Liquidity headroom", "Cash plus undrawn committed facilities minus the EUR 300 million minimum."],
              ["Four-eyes principle", "Two independent authorised people must approve a payment."],
          ], [4 * cm, 13 * cm])]

    # Appendix E: hedge book (long table, makes the document realistic in size)
    rng = random.Random(32)
    b += [("break",), ("h1", "Appendix E - FX hedge book at 31 December 2024"),
          ("p", "Outstanding FX forwards and options executed by Group Treasury. Notional in millions of the "
                "foreign currency; rate is foreign currency per 1 EUR.")]
    hedges = []
    ccy_rate = {"USD": 1.04, "CNY": 7.6, "PLN": 4.27, "JPY": 162.0, "BRL": 6.4}
    banks = ["Hanseatic Commerzbank", "Nordic Union Bank", "Banco Atlantico do Sul", "Yangtze Commercial Bank",
             "Vistula Bank Polska"]
    for i in range(1, 91):
        ccy = rng.choice(list(ccy_rate))
        maturity = date(2025, 1, 31) + timedelta(days=30 * rng.randint(0, 11))
        hedges.append([f"FXH-{i:04d}", rng.choice(["Forward", "Forward", "Forward", "Purchased option", "Swap"]),
                       ccy, rng.choice(["Buy", "Sell"]), f"{rng.uniform(0.5, 25):.2f}",
                       f"{ccy_rate[ccy] * rng.uniform(0.97, 1.03):.4f}", maturity.isoformat(), rng.choice(banks)])
    b.append(("table", ["Deal", "Instrument", "Ccy", "Side", "Notional (m)", "Rate", "Maturity", "Bank"], hedges,
              [1.9 * cm, 2.6 * cm, 1.2 * cm, 1.2 * cm, 2 * cm, 1.8 * cm, 2.2 * cm, 4.1 * cm]))

    render("aldermoor_treasury_fx_risk_policy.pdf",
           "Treasury and FX Risk Policy (version 3.2)",
           "Aldermoor Industries - effective 1 January 2025", b)


# ---------------------------------------------------------------------------
# 5. Supply chain performance report H1 2025
# ---------------------------------------------------------------------------

def supply_chain_report() -> None:
    rng = random.Random(25)
    b: list[tuple] = []
    b += [("h1", "1. Highlights"),
          ("p", "This report covers supply chain performance for the first half of 2025 (1 January to 30 June 2025). "
                "It was prepared by the Global Supply Chain team under the Chief Supply Chain Officer, Elena Marquardt."),
          ("bullets", [
              "Customer on-time in-full delivery (OTIF) was 91.4 percent against a target of 95 percent.",
              "Inventory turns improved to 4.6 from 4.2 in H1 2024; days inventory outstanding (DIO) fell to 79 days.",
              "Total inventory at 30 June 2025 was EUR 418 million, of which EUR 61 million was slow-moving "
              "(no movement in 180 days).",
              "Freight cost was 3.1 percent of revenue, up from 2.7 percent, mainly because of Red Sea rerouting.",
              "Supplier OTIF across the top 15 suppliers averaged 90.2 percent."]),
          ("h1", "2. Customer delivery performance"),
          ("p", "OTIF fell short of target mainly at the Suzhou plant, where a shortage of control boards from "
                "Suzhou Brightline Electronics delayed 46 customer orders in February and March 2025."),
          ("table", ["Plant", "OTIF H1 2025", "OTIF H1 2024", "Orders shipped", "Main issue"], [
              ["Hamburg", "94.8%", "95.6%", "1,214", "Late castings from Poland in April"],
              ["Wroclaw", "93.1%", "92.4%", "988", "Improved after new warehouse layout"],
              ["Suzhou", "84.7%", "90.3%", "742", "Control board shortage (Feb-Mar)"],
              ["Curitiba (BR)", "90.6%", "89.9%", "311", "Customs clearance delays"],
              ["Charlotte (US)", "92.2%", "93.0%", "405", "Carrier capacity in June"],
              ["Group", "91.4%", "92.8%", "3,660", "-"],
          ], [2.8 * cm, 2.4 * cm, 2.4 * cm, 2.6 * cm, 6.8 * cm]),
          ("h1", "3. Logistics and the Red Sea disruption"),
          ("p", "Sea freight from Asia to Europe continued to be rerouted around the Cape of Good Hope. This added "
                "on average 12 days to Asia-Europe transit times and raised container rates. To protect supply, "
                "safety stock for Asian-sourced A-items was temporarily raised by two weeks."),
          ("p", "Air freight was used for 38 urgent shipments costing EUR 1.9 million in total, of which EUR 0.7 "
                "million related to servo motors and PLC units from Voltane Drive Systems after a production "
                "outage at its Osaka plant in March 2025."),
          ("h1", "4. Inventory policy"),
          ("p", "Materials are classified by annual consumption value. Safety stock targets are: A-items 4 weeks of "
                "demand, B-items 3 weeks and C-items 2 weeks. A-items are about 10 percent of part numbers and 70 "
                "percent of consumption value."),
          ("table", ["Inventory category", "30 June 2025 (EUR million)", "31 Dec 2024 (EUR million)"], [
              ["Raw materials and components", "176", "189"], ["Work in progress", "102", "97"],
              ["Finished goods", "84", "91"], ["Spare parts for service", "56", "54"],
              ["Total", "418", "431"],
          ], [7 * cm, 5 * cm, 5 * cm]),
          ("h1", "5. Supplier risk and dual sourcing"),
          ("p", "The Group currently relies on a single source for 19 critical components. The target is to reduce "
                "single-source critical components to fewer than 10 by the end of 2026. A second servo motor "
                "supplier in Europe is being qualified to reduce dependence on Voltane Drive Systems, with first "
                "series deliveries planned for Q1 2026."),
          ("p", "Shenzhen Ironleaf Hardware was moved to the high-risk category after its credit score fell to 47; "
                "under the Procurement Policy it now requires full prepayment plus a bank guarantee, and fasteners "
                "are being moved to Wisla Precision Castings and other European suppliers."),
          ("h1", "6. Nearshoring programme"),
          ("p", "The nearshoring programme moves sourcing of castings, machined parts and cable harnesses from Asia "
                "to Poland and other EU countries. In H1 2025 EUR 38 million of annual spend was moved, against a "
                "full-year 2025 target of EUR 70 million. Landed cost savings are estimated at 4 percent after "
                "including the avoided import duty and shorter transit times."),
          ("h1", "7. Sustainability in logistics"),
          ("p", "Scope 3 transport emissions were 41,200 tonnes CO2e in H1 2025, 9 percent higher than H1 2024 "
                "because of longer sea routes and extra air freight. The 2030 target is a 30 percent reduction "
                "against the 2022 baseline."),
          ("break",),
          ("h1", "Appendix A - Supplier scorecard H1 2025"),
          ("p", "Supplier OTIF and quality (PPM) for the top suppliers. Minimum acceptable OTIF is 92 percent unless "
                "a contract says otherwise.")]
    rows = []
    for vid, name, country, category, score in VENDORS:
        rows.append([vid, name, country, category, f"{rng.uniform(86, 98.5):.1f}%", rng.randint(40, 900), score])
    rows[0] = ["V-10017", "Voltane Drive Systems Co., Ltd.", "Japan", "Servo motors and PLC units", "88.2%", 310, 82]
    rows[3] = ["V-10045", "Suzhou Brightline Electronics Ltd.", "China", "Sensors and control boards", "81.5%", 870, 64]
    b.append(("table", ["ID", "Supplier", "Country", "Category", "OTIF", "PPM", "Credit score"], rows,
              [1.6 * cm, 4.4 * cm, 2.2 * cm, 3.8 * cm, 1.6 * cm, 1.4 * cm, 2 * cm]))

    b += [("break",), ("h1", "Appendix B - Weekly OTIF by plant (H1 2025)")]
    weekly = []
    for week in range(1, 27):
        weekly.append([f"2025-W{week:02d}"] + [f"{rng.uniform(80, 99):.1f}%" for _ in range(5)])
    b.append(("table", ["Week", "Hamburg", "Wroclaw", "Suzhou", "Curitiba", "Charlotte"], weekly))

    b += [("break",), ("h1", "Appendix C - Critical component inventory positions (30 June 2025)")]
    parts = []
    for i in range(1, 61):
        cls = rng.choices(["A", "B", "C"], [3, 3, 4])[0]
        weeks_target = {"A": 4, "B": 3, "C": 2}[cls]
        parts.append([f"MAT-{700000 + i * 37}", rng.choice(["Servo motor", "Control board", "Bearing", "Casting",
                                                             "Valve block", "Sensor", "Film roll", "Fastener set"]),
                      cls, weeks_target, f"{rng.uniform(0.5, 9):.1f}", rng.choice(VENDORS)[1]])
    b.append(("table", ["Material", "Description", "ABC class", "Target weeks", "Actual weeks", "Main supplier"],
              parts, [2.4 * cm, 2.8 * cm, 1.8 * cm, 2 * cm, 2 * cm, 6 * cm]))

    render("aldermoor_supply_chain_performance_h1_2025.pdf",
           "Supply Chain Performance Report H1 2025",
           "Aldermoor Industries - Global Supply Chain", b)


if __name__ == "__main__":
    master_supply_agreement()
    internal_audit_report()
    invoice_register()
    treasury_policy()
    supply_chain_report()
