"""Synthetic corpus + questions for the RAG chatbot demo.

Documents are short fictional policy / handbook texts.  Each question
has an expected document and an expected answer keyword, which makes
retrieval hit@k and answer-support measurable.  Everything here is
synthetic; no real organisation's documents are used.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Document:
    doc_id: str
    title: str
    text: str


@dataclass
class QAItem:
    question: str
    expected_doc: str
    expected_keyword: str


_DOCS = [
    ("remote-work", "Remote Work Policy",
     "Employees may work remotely up to three days per week. Remote work "
     "requires manager approval and a reliable internet connection. Staff "
     "must attend the office for quarterly planning meetings. Equipment "
     "for remote work, including a laptop and monitor, is provided by IT."),
    ("expenses", "Expense Policy",
     "Business expenses must be submitted within thirty days of purchase. "
     "Receipts are required for any expense over twenty five dollars. "
     "Travel expenses include flights, hotels, and meals during approved "
     "trips. The finance team reimburses approved expenses within two weeks."),
    ("security", "Information Security",
     "All staff must enable two factor authentication on company accounts. "
     "Passwords must be at least fourteen characters long and unique. "
     "Suspected phishing emails should be reported to the security team "
     "immediately. Company laptops must use disk encryption at all times."),
    ("leave", "Leave Policy",
     "Full time employees receive twenty five days of annual leave. Sick "
     "leave is available from the first day of employment. Parental leave "
     "provides sixteen weeks at full pay for new parents. Leave requests "
     "should be submitted at least two weeks in advance where possible."),
    ("onboarding", "Onboarding Guide",
     "New hires receive a laptop and accounts on their first day. Each new "
     "employee is assigned a buddy from their team for the first month. "
     "Onboarding includes training on company tools and security practices. "
     "Managers schedule a thirty day check in with every new hire."),
    ("meetings", "Meeting Guidelines",
     "Meetings should have a clear agenda shared in advance. Default "
     "meeting length is twenty five minutes to allow breaks. Decisions "
     "made in meetings must be recorded in shared notes. Recurring "
     "meetings should be reviewed quarterly and cancelled if unneeded."),
    ("data-retention", "Data Retention",
     "Customer records are retained for seven years after account closure. "
     "Backups are kept for ninety days and tested monthly. Deleted files "
     "can be recovered from trash for thirty days. Legal holds override "
     "normal retention schedules until released by counsel."),
    ("support", "Customer Support",
     "Support tickets are answered within one business day. Urgent outages "
     "are escalated to the on call engineer immediately. Customers can "
     "reach support by email, chat, or phone during business hours. "
     "Support quality is reviewed through customer satisfaction surveys."),
    ("travel", "Travel Policy",
     "Flights over six hours may be booked in premium economy. Hotel "
     "bookings should not exceed two hundred dollars per night. Employees "
     "must book travel through the approved travel portal. Personal travel "
     "combined with business trips requires manager approval."),
    ("code-review", "Code Review Standards",
     "Every code change requires at least one approving review. Reviewers "
     "should respond to review requests within one business day. Large "
     "changes should be split into smaller pull requests. Automated tests "
     "must pass before code can be merged to the main branch."),
    ("hiring", "Hiring Process",
     "Candidates complete a recruiter screen, a technical interview, and a "
     "team interview. Interview feedback must be submitted within two days. "
     "Offers require approval from the hiring manager and finance. "
     "Referral bonuses are paid after the new hire completes probation."),
    ("office", "Office Facilities",
     "The office is open from seven in the morning to eight in the evening. "
     "Visitors must sign in at reception and wear a badge. Meeting rooms "
     "can be booked through the calendar system. Bicycles can be stored in "
     "the secure basement rack."),
]

_QUESTIONS = [
    ("How many days per week can employees work remotely?", "remote-work", "three"),
    ("Who provides equipment for remote work?", "remote-work", "laptop"),
    ("Within how many days must business expenses be submitted?", "expenses", "thirty"),
    ("When are receipts required for an expense?", "expenses", "twenty five"),
    ("What must staff enable on company accounts?", "security", "two factor"),
    ("How long must passwords be?", "security", "fourteen"),
    ("How many days of annual leave do full time employees receive?", "leave", "twenty five"),
    ("How much parental leave is provided at full pay?", "leave", "sixteen"),
    ("Who is assigned to each new employee for the first month?", "onboarding", "buddy"),
    ("What is the default meeting length?", "meetings", "twenty five minutes"),
    ("How long are customer records retained after account closure?", "data-retention", "seven years"),
    ("How long are backups kept?", "data-retention", "ninety"),
    ("How quickly are support tickets answered?", "support", "one business day"),
    ("Who handles urgent outages?", "support", "on call engineer"),
    ("What is the maximum hotel cost per night?", "travel", "two hundred"),
    ("When may flights be booked in premium economy?", "travel", "six hours"),
    ("How many approving reviews does a code change require?", "code-review", "one approving"),
    ("What must pass before code is merged?", "code-review", "tests"),
    ("What interviews do candidates complete?", "hiring", "technical interview"),
    ("When are referral bonuses paid?", "hiring", "probation"),
    ("What are the office opening hours?", "office", "seven"),
    ("Where can bicycles be stored?", "office", "basement"),
    ("How should suspected phishing emails be handled?", "security", "reported"),
    ("Where must decisions made in meetings be recorded?", "meetings", "shared notes"),
]


def load_corpus() -> list[Document]:
    return [Document(*row) for row in _DOCS]


def load_questions() -> list[QAItem]:
    return [QAItem(*row) for row in _QUESTIONS]
