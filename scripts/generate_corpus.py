"""Generate the demo corpus (120 fictional business documents) and its labelled questions.

Ten companies share twelve document types, so every document has nine near-duplicates that
differ only in company and values. That is what makes retrieval hard: finding "a leave policy"
is easy, finding the right company's leave policy is not. Everything is seeded and fictional.

    python scripts/generate_corpus.py
"""
import json
import random
import shutil
from pathlib import Path

from docx import Document
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

ROOT = Path(__file__).resolve().parent.parent
R = random.Random(42)
COMPANIES = ["Harbor Freightways", "Northwind Analytics", "Crestline Foods", "Bluepeak Energy", "Meridian Health",
             "Oakfield Retail", "Silverbrook Finance", "Tandem Robotics", "Verdant Textiles", "Quillstone Media"]
# Two wordings of every question. "dev" (written here) was used to choose models and settings.
# "test" was written separately, by an author who had not seen the system or any result.
BLIND = json.loads((ROOT / "eval" / "test_templates.json").read_text())


def pick(*options):
    return lambda: R.choice(options)


def num(lo, hi, step=1, fmt="{:,}"):
    return lambda: fmt.format(R.randrange(lo, hi + 1, step))


money = lambda lo, hi, step: num(lo, hi, step, "${:,}")
people = pick("Priya Raman", "Lucas Ferreira", "Hannah Osei", "Tomasz Zielinski", "Mei Nakamura", "Omar Haddad",
              "Ingrid Solberg", "Carlos Vega", "Aisha Bello", "Daniel Whitcombe")
cities = pick("Rotterdam", "Austin", "Pune", "Gdansk", "Leeds", "Osaka", "Lisbon", "Denver", "Nairobi", "Toronto")

# type -> sections -> (statement with {v}, question or None, value generator). {c} is the company.
TYPES = {
    "Leave Policy": {
        "Annual entitlement": ("Full-time staff accrue {v} days of paid annual leave per calendar year, credited monthly.",
                               "How much vacation time does a full-time employee at {c} get each year?", num(16, 34)),
        "Carry-over": ("Unused days up to a maximum of {v} may be rolled into the next year and lapse on 31 March.",
                       "What is the most holiday someone at {c} can move over to the following year?", num(3, 14)),
        "Parental leave": ("Primary caregivers are entitled to {v} weeks at full salary following birth or adoption.",
                           "How long can a new parent at {c} stay home on full pay?", num(10, 30)),
        "Sickness absence": ("A medical certificate is required once an absence exceeds {v} consecutive working days.",
                             None, num(2, 9)),
    },
    "Information Security Policy": {
        "Authentication": ("Passphrases must contain at least {v} characters and be combined with a hardware or app-based second factor.",
                           "What is the minimum password length at {c}?", num(10, 24)),
        "Incident reporting": ("Suspected breaches must be escalated to the security desk within {v} minutes of discovery.",
                               "How quickly must staff at {c} report a possible data breach?", num(15, 115, 5)),
        "Log retention": ("Audit logs are retained for {v} months in write-once storage before being destroyed.",
                          "How long does {c} keep its audit trail before deleting it?", num(9, 48)),
        "Device standards": ("Laptops lock automatically after {v} minutes of inactivity and use full-disk encryption.",
                             None, num(3, 15)),
    },
    "Master Services Agreement": {
        "Payment terms": ("Undisputed invoices fall due {v} days from the date of receipt.",
                          "How long does {c} have to pay a supplier's bill under the services contract?", num(20, 95, 5)),
        "Limitation of liability": ("Aggregate liability of either party is capped at {v} in any contract year.",
                                    "What is the maximum amount of damages payable under the {c} services agreement?", money(250000, 5000000, 50000)),
        "Termination": ("Either party may terminate for convenience by giving {v} days written notice.",
                        "How much warning is needed to walk away from the {c} services contract without cause?", num(30, 180, 5)),
        "Governing law": ("Disputes are referred to arbitration seated in {v}.", None, cities),
    },
    "Quarterly Financial Report": {
        "Revenue": ("Consolidated net sales for the quarter reached {v}, ahead of the internal forecast.",
                    "How much money did {c} bring in during the quarter?", num(120, 980, 1, "${} million")),
        "Margins": ("Operating margin closed at {v} after restructuring charges and freight inflation.",
                    "What share of sales did {c} keep as operating profit?", lambda: f"{R.randrange(61, 289) / 10}%"),
        "Cash position": ("The group ended the period holding {v} in cash and short-term deposits.",
                          "How much liquid cash did {c} have at the end of the quarter?", num(15, 118, 1, "${} million")),
        "Capital expenditure": ("Investment in plant and software totalled {v} in the period.", None, num(5, 60, 1, "${} million")),
    },
    "Travel and Expense Policy": {
        "Accommodation": ("Hotel bookings are reimbursed up to {v} per night, including taxes.",
                          "What is the nightly lodging limit for {c} business trips?", money(120, 390, 5)),
        "Meals": ("Subsistence on the road is covered to a ceiling of {v} per person per day.",
                  "How much can a travelling {c} employee spend on food daily?", money(35, 115, 1)),
        "Claim deadlines": ("Receipts must be submitted within {v} days of returning, otherwise the claim is void.",
                            "By when does {c} need expense claims filed after a trip?", num(10, 60)),
        "Air travel": ("Premium cabins are permitted only on flights longer than {v} hours.", None, num(5, 12)),
    },
    "Data Processing Addendum": {
        "Hosting location": ("Customer records are stored exclusively in data centres located in {v}.",
                             "Where does {c} physically keep client data?", cities),
        "Erasure": ("Personal data is permanently erased no later than {v} days after the contract ends.",
                    "Once a customer leaves {c}, how soon is their personal information wiped?", num(20, 120)),
        "Privacy contact": ("The appointed data protection officer is {v}, who handles all access requests.",
                            "Who is responsible for privacy requests at {c}?", people),
        "Sub-processors": ("Customers receive {v} days notice before a new sub-processor is engaged.", None, num(10, 45)),
    },
    "Service Level Agreement": {
        "Availability": ("The platform is committed to monthly uptime of {v}, measured at the network edge.",
                         "How reliable does {c} promise its platform will be each month?",
                         pick("99.5%", "99.7%", "99.8%", "99.9%", "99.93%", "99.95%", "99.97%", "99.99%")),
        "Critical incidents": ("Severity-one tickets receive an engineer response inside {v} minutes, day or night.",
                               "How fast will {c} support react to an outage of the highest priority?", num(10, 58)),
        "Service credits": ("Each breach entitles the customer to a credit worth {v} of monthly fees.",
                            "What compensation do {c} customers get when service targets are missed?", num(5, 32, 1, "{}%")),
        "Maintenance": ("Planned maintenance never exceeds {v} hours in any month.", None, num(2, 9)),
    },
    "Procurement Guidelines": {
        "Competitive quotes": ("Purchases above {v} require three independent written quotations.",
                               "Above what spend must {c} buyers collect several bids?", money(5000, 60000, 500)),
        "Executive approval": ("Commitments exceeding {v} need the signature of the chief financial officer.",
                               "At what amount does the CFO at {c} have to sign off a purchase?", money(100000, 900000, 5000)),
        "Supplier audits": ("Strategic vendors undergo an on-site audit every {v} months.",
                            "How often does {c} inspect its key suppliers in person?", num(6, 36)),
        "Local sourcing": ("At least {v} of annual spend is directed to local suppliers.", None, num(10, 45, 1, "{}%")),
    },
    "Board Meeting Minutes": {
        "Acquisition": ("Directors approved the purchase of a competitor for {v}, subject to due diligence.",
                        "What price did the {c} board agree to pay for the takeover?", num(12, 240, 1, "${} million")),
        "Appointments": ("{v} was confirmed as chief operating officer with immediate effect.",
                         "Who did the {c} board name as the new COO?", people),
        "Dividend": ("An interim dividend of {v} per share was declared, payable next quarter.",
                     "How much will {c} shareholders receive for each share they own?", lambda: f"${R.randrange(11, 98) / 100:.2f}"),
        "Next meeting": ("The next session will be held in {v}.", None, cities),
    },
    "Product Requirements Document": {
        "Launch market": ("General availability begins in {v}, followed by a phased regional rollout.",
                          "In which city will {c} release the new product first?", cities),
        "Performance targets": ("Pages must render within {v} milliseconds at the 95th percentile.",
                                "How fast do screens have to load in the new {c} product?", num(180, 950, 10)),
        "Budget": ("Engineering has been allocated {v} for delivery of the first release.",
                   "How much funding was set aside to build version one of the {c} product?", money(300000, 4000000, 50000)),
        "Research": ("Findings draw on interviews with {v} prospective users.", None, num(12, 80)),
    },
    "Employee Benefits Guide": {
        "Retirement plan": ("Pension contributions are matched up to {v} of base salary after probation.",
                            "What percentage does {c} put towards an employee's pension?", num(3, 14, 1, "{}%")),
        "Learning allowance": ("Each colleague may claim {v} annually for courses, books and certifications.",
                               "What is the yearly training budget per person at {c}?", money(400, 4800, 50)),
        "Remote working": ("Teams may work from home up to {v} days per month with manager agreement.",
                           "How often can people at {c} work remotely?", num(4, 18)),
        "Wellbeing": ("Gym membership is subsidised by {v} per month.", None, money(15, 80, 5)),
    },
    "Business Continuity Plan": {
        "Recovery objectives": ("Core systems must be restored within {v} hours of a declared disaster.",
                                "After a disaster, how long until essential systems at {c} are back?", num(2, 47)),
        "Alternate site": ("Operations relocate to the standby facility in {v} if headquarters is unusable.",
                           "Where would {c} staff go if the main office could not be used?", cities),
        "Exercises": ("Failover rehearsals take place every {v} weeks and are independently observed.",
                      "How frequently does {c} practise its disaster recovery drills?", num(5, 51)),
        "Crisis lead": ("{v} chairs the crisis team.", None, people),
    },
}
UNANSWERABLE = ["What is the {c} policy on bringing pets to the office?", "How many patents does {c} own?",
                "What colour is the {c} company logo?", "Which law firm represented {c} in its patent lawsuit?"]
OPENERS = ["This section sets out how the topic is handled and applies to every business unit.",
           "The rules below replace all earlier guidance on this subject.",
           "Local management is accountable for applying this section consistently.",
           "This section was reviewed with stakeholders from finance, legal and operations."]
FILLER = ["Exceptions must be documented and kept on file for later review.",
          "Questions should be directed to the document owner in the first instance.",
          "Managers are expected to explain these arrangements to their teams during onboarding.",
          "Compliance is checked through routine sampling, and results are shared with leadership.",
          "Where local law sets a stricter requirement, the stricter requirement applies.",
          "Any change to this arrangement is communicated in writing before it takes effect.",
          "Records supporting this section are stored in the central document repository.",
          "Repeated failure to follow this section may lead to a formal review.",
          "The figures quoted here are reassessed once a year against market practice.",
          "Third parties acting on behalf of the company are held to the same standard.",
          "Guidance notes and templates are available on the internal portal.",
          "Feedback gathered in the last review cycle has been incorporated into this version."]
COMMON = {
    "Purpose and scope": ["This document describes the arrangements that apply across the organisation.",
                          "It covers permanent staff, contractors and partners unless stated otherwise."],
    "Roles and responsibilities": ["The document owner keeps the content accurate and arranges periodic review.",
                                   "Department heads confirm each year that their teams have read it."],
    "Revision history": ["The current version supersedes all previous versions.",
                         "Minor wording changes do not require renewed approval."],
}


def write_pdf(path, title, company, sections):
    s = getSampleStyleSheet()
    flow = [Paragraph(f"{company}: {title}", s["Title"]), Spacer(1, 12)]
    for heading, text in sections:
        flow += [Paragraph(heading, s["Heading2"]), Paragraph(text, s["BodyText"]), Spacer(1, 8)]
    SimpleDocTemplate(str(path), pagesize=A4, title=f"{company}: {title}", invariant=1).build(flow)


def write_docx(path, title, company, sections):
    doc = Document()
    doc.add_heading(f"{company}: {title}", 0)
    for heading, text in sections:
        doc.add_heading(heading, 1)
        doc.add_paragraph(text)
    doc.save(path)


def main():
    out = ROOT / "data" / "sample_docs"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    questions = []
    for ci, company in enumerate(COMPANIES):
        for ti, (title, facts) in enumerate(TYPES.items()):
            ext = "pdf" if (ci + ti) % 2 == 0 else "docx"
            name = f"{company} {title}.{ext}".replace(" ", "_")
            body = []
            for heading, (statement, question, value) in facts.items():
                v = value()
                sentences = [R.choice(OPENERS), *R.sample(FILLER, 6)]
                sentences.insert(R.randrange(1, 7), statement.format(v=v))
                body.append((heading, " ".join(sentences)))
                if question:
                    for split, template in (("dev", question), ("test", BLIND["answerable"][title][heading])):
                        questions.append({"question": template.format(c=company), "answer": v, "document": name,
                                          "evidence": statement.format(v=v), "split": split})
            R.shuffle(body)
            common = [(h, " ".join(t + R.sample(FILLER, 5))) for h, t in COMMON.items()]
            sections = common[:2] + body + common[2:]
            (write_pdf if ext == "pdf" else write_docx)(out / name, title, company, sections)
        questions += [{"question": q.format(c=company), "answer": None, "document": None, "split": split}
                      for split, group in (("dev", UNANSWERABLE), ("test", BLIND["unanswerable"])) for q in group]
    (ROOT / "eval" / "questions.json").write_text(json.dumps(questions, indent=1))
    print(f"{len(list(out.iterdir()))} documents, {len(questions)} questions")


if __name__ == "__main__":
    main()
