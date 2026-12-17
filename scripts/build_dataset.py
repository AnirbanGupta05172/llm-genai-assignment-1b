"""Part B1: build and validate the instruction dataset from the cleaned domain corpus.

Every pair was written from a passage of domain_corpus/*.txt (see PROMPT below for the
exact generation instruction). For each pair we also store `evidence`, a short verbatim
phrase from the corpus that supports the answer, and the script checks that:

  * the evidence phrase really occurs in the named source file   (grounding check)
  * the answer has at least MIN_WORDS words                      (length rule)
  * the answer has at most MAX_SENTENCES sentences               (1-3 sentence rule)
  * no run of COPY_RUN consecutive answer words is copied verbatim (paraphrase rule)
  * no instruction opening (first three words) is used by more than MAX_TEMPLATE_SHARE
    of the rows                                                  (template repetition rule)

Outputs:
  instruction_dataset.jsonl   all rows, fields: instruction, response
  data_splits/train.jsonl     80% (seed 42)
  data_splits/eval.jsonl      20% (seed 42)
  docs/dataset_audit.jsonl    instruction, response, source, type, evidence (for spot checks)
  docs/dataset_stats.md       counts and checks

Usage:  python scripts/build_dataset.py
"""
from __future__ import annotations

import collections
import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "domain_corpus"
SEED = 42
TRAIN_FRACTION = 0.8
MIN_WORDS = 30
MAX_SENTENCES = 3
COPY_RUN = 10
MAX_TEMPLATE_SHARE = 0.20

PROMPT = """Read the passage below, taken from a banking, securities or insurance regulation, and write
instruction-response pairs based ONLY on this passage.
- Each instruction is a question a compliance analyst could ask.
- Each response is 1 to 3 sentences, at least 30 words, written in your own words (do not copy
  sentences from the passage) and contains no fact that is not in the passage.
- Mix question types: factual (what/who/how much), procedural (what steps or conditions), and
  comparative (how X differs from Y).
- Return JSON objects with the keys instruction and response, plus a short verbatim evidence phrase
  from the passage that supports the response."""

KYC = "RBICommercialBanks-KYC"
CF = "RBI-CommercialBanks_CreditFacilities"
BC = "RBICommercialBanks-BusinessConduct"
MF = "SEBIMutualFunds2026"
FPI = "SEBIFPI"
IR = "IRDAIInsuranceAndFraud"

# (source file, type, instruction, response, evidence phrase from the source)
PAIRS = [
    # ---------------------------------------------------------------- RBI KYC
    (KYC, "factual",
     "Under the RBI KYC Directions, who counts as the beneficial owner of a company customer?",
     "The beneficial owner is the natural person who, alone or together with others, holds a controlling ownership interest in the company or controls it through other means. Controlling ownership interest means more than 10 percent of the company's shares, capital or profits.",
     "more than 10 percent of the shares or capital or profits of the company"),
    (KYC, "comparative",
     "How does the ownership threshold for identifying a beneficial owner differ between a partnership firm and an unincorporated association?",
     "For a partnership firm the threshold is more than 10 percent of capital or profits, while for an unincorporated association or body of individuals it is more than 15 percent of property, capital or profits. If no natural person meets the test, the senior managing official is treated as the beneficial owner.",
     "more than 15 percent of the property or capital or profits"),
    (KYC, "factual",
     "Who must be identified as beneficial owners when the customer is a trust?",
     "The bank must identify the author of the trust, the trustees, any beneficiaries holding a 10 percent or larger interest, and any other natural person who ultimately controls the trust through a chain of control or ownership.",
     "the author of the trust, the trustee, the beneficiaries with 10 percent or"),
    (KYC, "factual",
     "How often must a bank refresh KYC for customers in each risk category?",
     "Periodic updation is required at least every two years for high-risk customers, every eight years for medium-risk customers and every ten years for low-risk customers, counted from account opening or the last KYC update. The bank must record this schedule in a Board-approved KYC policy.",
     "once in every two years for high-risk customers"),
    (KYC, "procedural",
     "What does a bank need from an individual customer whose KYC details have not changed at the time of updation?",
     "The bank only needs a self-declaration from the customer that nothing has changed. The customer can give it through the registered email or mobile number, an ATM, a digital channel such as internet or mobile banking, or a letter.",
     "In case of no change in the KYC information, the"),
    (KYC, "procedural",
     "What steps follow when a customer reports only a change of address during KYC updation?",
     "The customer gives a self-declaration of the new address through the usual channels, and the bank then confirms that address positively within two months, for example by an address verification letter or contact point verification. The bank may also ask for an officially valid document if its KYC policy says so.",
     "verify the declared address through positive confirmation within two months"),
    (KYC, "factual",
     "What limits apply to a small account opened with relaxed KYC?",
     "Total credits in a financial year cannot exceed one lakh rupees, and total withdrawals and transfers in a month cannot exceed 10,000 rupees. The balance cannot exceed 50,000 rupees at any point, except for deposits of government grants, welfare benefits and procurement payments. The customer must also provide a self-attested photograph.",
     "does not exceed ₹10,000"),
    (KYC, "procedural",
     "For how long can a small account stay operational, and what must the holder do to extend it?",
     "A small account is operational for an initial 12 months. The bank can extend it for another 12 months if the holder applies and shows evidence of having applied for an officially valid document within the first year, and the relaxation is reviewed after 24 months.",
     "remain operational initially for a period of 12 months"),
    (KYC, "factual",
     "Can a small account receive money from abroad?",
     "Not unless the bank first fully establishes the customer's identity under the normal customer due diligence requirements. Until then foreign remittances must not be credited, and small accounts are opened only at branches able to monitor this.",
     "shall not allow foreign remittance to be credited into the account"),
    (KYC, "procedural",
     "What must a bank obtain to open an account for a sole proprietary firm?",
     "Besides carrying out due diligence on the proprietor as an individual, the bank must collect any two documents proving the business exists, such as a Udyam registration certificate, a shop and establishment licence, sales or income tax returns, or a GST certificate.",
     "obtain any two of the following"),
    (KYC, "factual",
     "How long must a bank keep transaction and identification records under the KYC Directions?",
     "Transaction records must be kept for at least five years from the date of the transaction. Identity and address records collected from the customer must be retained for a minimum of five years once the relationship with the bank is over.",
     "for at least five years after the business relationship has ended"),
    (KYC, "procedural",
     "How should a bank file cash and suspicious transaction reports with FIU-India if it has no automated tool for this?",
     "A bank without suitable automated tools must use the editable electronic utilities that FIU-IND publishes on its website to prepare the CTR and STR files. The Principal Officer must also collect transaction details from branches that are not yet computerised and feed them into the electronic file.",
     "editable electronic utilities to file electronic Cash Transaction Reports"),
    (KYC, "factual",
     "Can a bank use a Business Correspondent to update a customer's KYC, and who stays responsible?",
     "Yes, but only for customers with no change in their KYC details or only an address change. The Business Correspondent can take the self-declaration after biometric e-KYC authentication and forward it to the branch, but the bank keeps the ultimate responsibility for the periodic updation.",
     "retains the ultimate responsibility for periodic updation"),
    # ---------------------------------------------------------------- RBI Credit Facilities
    (CF, "factual",
     "What right does a borrower have during the cooling-off period of a digital loan?",
     "The borrower can exit the loan by repaying the principal and the proportionate APR without any penalty. The bank sets the length of the period in its credit policy, but it cannot be shorter than one day.",
     "not being less than one day"),
    (CF, "factual",
     "Can a bank keep any fee if a customer leaves a digital loan during the cooling-off period?",
     "Yes, it may keep a reasonable one-time processing fee, but only if this was disclosed upfront in the Key Facts Statement. Apart from that fee, the exit during the cooling-off period is penalty free.",
     "retain a reasonable one-time processing fee"),
    (CF, "factual",
     "What happens to prepayment once the cooling-off period of a digital loan has ended?",
     "The borrower can still prepay the loan, but prepayment is then governed by the Reserve Bank's Responsible Business Conduct Directions, 2025, rather than by the penalty-free exit terms that apply only during the cooling-off period.",
     "pre-payment shall continue to be allowed"),
    (CF, "factual",
     "What is the maximum default loss guarantee a bank can accept on a loan portfolio?",
     "The total DLG cover specified upfront cannot exceed five per cent of the amount disbursed from that loan portfolio at any time. The portfolio covered must be a fixed set of identifiable, measurable loans that were already sanctioned.",
     "shall not exceed five per cent of the total"),
    (CF, "comparative",
     "How does the five per cent DLG cap apply to an upfront cover compared with an implicit guarantee arrangement?",
     "For cover specified upfront, the total cannot exceed five per cent of the amount disbursed from the portfolio. For implicit guarantees, the provider may not bear performance risk above the equivalent of five per cent of the underlying portfolio, so the same ceiling applies in both cases.",
     "shall not bear performance risk of"),
    (CF, "factual",
     "In what forms can a bank accept a default loss guarantee?",
     "Only three forms are allowed: cash deposited with the bank, a fixed deposit held at a scheduled commercial bank and lien-marked to the lending bank, or a bank guarantee issued to the lending bank.",
     "Fixed Deposit maintained with a Scheduled Commercial Bank with a lien"),
    (CF, "factual",
     "Which loans are banks barred from covering with a DLG arrangement?",
     "Banks cannot rely on DLG arrangements for revolving credit lines extended via digital lending channels, nor for credit cards. They also cannot use them for loans that are already covered by credit guarantee schemes run by trust funds.",
     "shall not enter into DLG arrangements for revolving credit facilities"),
    (CF, "procedural",
     "What must the contract between a bank and a DLG provider specify?",
     "The contract must be explicit and legally enforceable, and it has to state the extent of the DLG cover, the form in which the cover is maintained with the bank, the timeline for invoking it, and the disclosure requirements under paragraph 28.",
     "explicit and legally enforceable contract"),
    (CF, "comparative",
     "How does the maximum loan-to-value ratio for gold and silver consumption loans change with the loan size?",
     "The ceiling falls as the loan grows: 85 per cent for loans up to 2.5 lakh rupees, 80 per cent for loans above 2.5 lakh up to 5 lakh, and 75 per cent for loans above 5 lakh rupees.",
     "> ₹2.5 lakh & ≤ ₹5 lakh 80 per cent"),
    (CF, "procedural",
     "For how long must the LTV limit on a gold loan be maintained, and how is LTV counted for bullet repayment loans?",
     "The prescribed ratio must be maintained on an ongoing basis throughout the loan tenor. For bullet repayment loans, the LTV calculation and the loan amount include the total amount that is repayable at maturity.",
     "shall be maintained on an ongoing basis throughout the"),
    (CF, "factual",
     "How do the Directions define a microfinance loan?",
     "A microfinance loan is a collateral-free loan to a household with annual income up to ₹3,00,000, where a household means a family unit of husband, wife and unmarried children. To stay collateral-free, it must not be linked to a lien on the borrower's deposit or backed by hypothecation.",
     "collateral-free loan given to a household having"),
    (CF, "factual",
     "What is the cap on a household's loan repayments in microfinance lending, and what does it include?",
     "Monthly repayment outflows are capped at 50 per cent of monthly household income. The calculation counts principal and interest on all outstanding loans, collateralised or not, plus the new loan, and it ignores expected income from the asset being financed.",
     "maximum 50 per cent of the monthly household income"),
    (CF, "factual",
     "What must a bank publish on its website about its digital lending activity?",
     "It must list its digital lending products and apps, the lending service providers it uses with their apps and the activities they handle, its customer care and grievance contacts, a link to the RBI complaint portals, and its privacy policies.",
     "Complaint Management System (CMS) and Sachet Portal"),
    (CF, "procedural",
     "What happens to existing microfinance loans if a household's repayment outflow already exceeds the 50 per cent limit?",
     "Those existing loans are allowed to run to maturity, but the household cannot receive any new loans until its monthly repayment burden falls back within the prescribed 50 per cent limit of its household income.",
     "shall be allowed to mature"),
    # ---------------------------------------------------------------- RBI Business Conduct
    (BC, "factual",
     "When does a savings or current account become an inoperative account?",
     "An account is classed as inoperative when it has had no customer-induced transactions for more than two years. Transactions initiated by the bank itself are not counted for this purpose.",
     "Inoperative Account means a savings / current account where there are"),
    (BC, "procedural",
     "What must a bank do for accounts that show no customer activity for a year?",
     "It must review such accounts at least annually and tell the holders in writing, by letter, email or SMS, that the account will become inoperative if nothing happens in the next year. The notice must also say that fresh KYC will be needed to reactivate it.",
     "no customer-induced transaction for more than a year"),
    (BC, "procedural",
     "What happens if an account holder replies with reasons for not operating the account?",
     "The bank keeps the account operative for one more year as an extended period and advises the holder to operate it. If the holder still does not transact during that extended period, the account is classified as inoperative.",
     "continue to classify the account as operative for one more year"),
    (BC, "factual",
     "Which transactions count when deciding whether an account is inoperative?",
     "Only transactions initiated by the customer count, not those initiated by the bank. A standing instruction or auto-renewal mandate that the customer gave is still treated as customer-induced for this test.",
     "only customer-induced transactions and not bank-induced transactions"),
    (BC, "procedural",
     "What notice must a bank give before charging a penalty for a low minimum balance in a savings account?",
     "It must tell the customer by SMS, email or letter that penal charges will apply if the minimum balance is not restored within a month of the notice. Charges can be recovered only after a reasonable period of at least one month and with intimation to the holder.",
     "shall not be less than one month from the date of notice of shortfall"),
    (BC, "procedural",
     "On what basis must penal charges for a minimum balance shortfall be set?",
     "They must be proportionate to the shortfall, for example a fixed percentage of the difference between the agreed minimum and the actual balance, under a policy approved by the Board. They must also be reasonable, meaning not out of line with the bank's average cost of providing the service.",
     "directly proportionate to the extent of shortfall"),
    (BC, "factual",
     "Within what time must a bank settle a claim on the deposit account of a deceased customer?",
     "Within 15 calendar days of receiving all the required documents. For safe deposit lockers or articles in safe custody, the bank must process the claim within the same 15 days and contact the claimants to fix a date for the inventory.",
     "within a period not exceeding 15 calendar days from the date of receipt of all the"),
    (BC, "factual",
     "What compensation must a bank pay when it delays settling a deposit claim?",
     "If the delay is the bank's fault, it must pay interest on the settlement amount for the delay period at a rate not below the Bank Rate plus 4 per cent a year. It must also tell the claimants why the claim was delayed.",
     "at a rate not less than the prevailing Bank Rate + 4 per cent per annum"),
    (BC, "factual",
     "What must a loan application form disclose to the borrower?",
     "It must disclose processing fees, the amount refundable if the loan is not sanctioned, prepayment options and charges, penalty for late repayment, conversion charges between fixed and floating rates, and any interest reset clause. Charging fees that were not disclosed at the start is an unfair practice.",
     "Levying such charges subsequently without disclosing the same to the borrower is an unfair practice"),
    (BC, "factual",
     "What is a Key Facts Statement in a loan agreement?",
     "A Key Facts Statement is a statement of the key facts of a loan agreement, written in simple language and given to the borrower in a standardised format. The facts it contains must be legally significant and deterministic, giving the borrower the basic information needed for an informed financial decision.",
     "a statement of key facts of a loan agreement"),
    (BC, "procedural",
     "What must a bank give a customer after receiving a loan application, and what cost figure must it tell them?",
     "It must give an acknowledgement for every loan application it receives, and it must tell the customer the all-in-cost of the loan so the customer can weigh its rates and charges against alternative sources of funding.",
     "devise a system of giving acknowledgement for receipt of all loan"),
    # ---------------------------------------------------------------- SEBI Mutual Funds
    (MF, "factual",
     "When is a mutual fund allowed to borrow, and what are the limits?",
     "A mutual fund may borrow only to meet temporary liquidity needs, such as meeting redemptions, paying interest or income distribution payouts, or settling trades by equity index funds and ETFs when sell trades are under-executed. The borrowing cannot exceed twenty per cent of the scheme's net assets or last longer than six months.",
     "such borrowing not exceeding twenty per cent of the net assets of the scheme"),
    (MF, "comparative",
     "How is intraday borrowing treated differently from the general borrowing limit for mutual funds?",
     "The general rule allows borrowing only for temporary liquidity needs, up to twenty per cent of net assets and for at most six months. Intraday borrowing to cover timing mismatches between outflows and inflows is not restricted by that rule, though it is subject to conditions set by the Board.",
     "from intraday borrowing for addressing timing mismatch between outflows and inflows of a scheme"),
    (MF, "factual",
     "Can a mutual fund lend money?",
     "No. Unless the regulations expressly provide otherwise, a mutual fund may not advance loans to anyone for any purpose, and its own borrowing is also restricted to temporary liquidity needs under a twenty per cent cap.",
     "shall not advance any loans for any purpose"),
    (MF, "factual",
     "How is the net asset value of a mutual fund scheme calculated?",
     "The asset management company computes it every day by dividing the scheme's net assets, valued under the Board's valuation norms, by the number of units outstanding on the valuation date.",
     "by dividing the net assets of the scheme"),
    (MF, "factual",
     "What is the ceiling on exit load for an open-ended mutual fund scheme?",
     "The exit load of an open-ended scheme cannot exceed three per cent of the scheme's net asset value. Any exit load collected must be credited to the respective scheme and not kept by the asset management company.",
     "shall not exceed three per cent of the"),
    (MF, "factual",
     "What must an asset management company pay if it is late transferring redemption proceeds?",
     "If redemption proceeds, income distribution payments or refunded application money are not transferred within the specified period, the company must pay the unitholder interest at fifteen per cent a year for the period of delay. The Board may also take further action.",
     "at the rate of fifteen per cent per annum for the period of"),
    (MF, "procedural",
     "How are units allotted when a new fund offer is oversubscribed, and when must application money be refunded?",
     "Allotment is made on a pro-rata basis. The fund must refund application money if the minimum subscription is not received, if the maximum subscription is exceeded, or if the application is rejected for any other reason.",
     "allotment of units to unitholders shall be made on a"),
    (MF, "factual",
     "In what forms can an investor receive mutual fund units?",
     "An applicant whose application has been accepted under a scheme can choose to receive the units in one of two ways, as a statement of accounts or in dematerialised form, and the units are credited to the investor's account immediately upon allotment.",
     "statement of accounts mode or in the dematerialized mode"),
    (MF, "procedural",
     "What must the trustees review about the asset management company each quarter?",
     "The trustees must review the asset management company's net worth every quarter to confirm it meets the required minimum, and make sure there is no conflict of interest between how it deploys that net worth and the interests of unitholders.",
     "net worth quarterly to ensure compliance with clause (e) of sub-regulation (1) of regulation 5"),
    (MF, "procedural",
     "What does a scheme have to do with the money raised in a new fund offer?",
     "The scheme has to deploy the funds received in the new fund offer within the time period that the Board specifies from time to time, and that period can be revised by the Board whenever it considers necessary.",
     "deploy the funds received under the new fund offer within such time"),
    # ---------------------------------------------------------------- SEBI FPI
    (FPI, "factual",
     "Which kinds of investors fall in Category I of foreign portfolio investors?",
     "Category I covers government and government-related investors, including central banks, sovereign wealth funds and multilateral agencies, plus pension and university funds. It also covers appropriately regulated entities such as insurers, banks and asset managers, and regulated funds or university endowments from FATF member countries.",
     "Pension funds and university funds"),
    (FPI, "factual",
     "Who is placed in Category II of foreign portfolio investors?",
     "Category II takes all investors who are not eligible for Category I, such as endowments, foundations, charitable organisations, corporate bodies, family offices, individuals and unregulated funds set up as limited partnerships or trusts.",
     "endowments and foundations"),
    (FPI, "comparative",
     "How do Category I and Category II foreign portfolio investors differ in who they include?",
     "Category I is for government-related bodies, pension and university funds and appropriately regulated entities, while Category II is the residual group of everyone else, including individuals, corporate bodies, family offices and unregulated limited partnerships or trusts.",
     "all the investors not eligible under"),
    (FPI, "factual",
     "How long does a foreign portfolio investor's registration last?",
     "A registration issued by the designated depository participant for the Board stays valid indefinitely, unless the Board suspends or cancels it or the investor surrenders it. The investor must still pay registration fees for every block of three years.",
     "shall be permanent unless suspended or"),
    (FPI, "factual",
     "What is the limit on a single foreign portfolio investor's holding in one company?",
     "A single investor together with its investor group must stay below ten per cent of the company's total paid-up equity capital on a fully diluted basis. If the limit is breached, the excess must be sold within five trading days of settlement of the trades that caused it.",
     "below ten per cent of the total paid-up equity capital on a"),
    (FPI, "procedural",
     "What happens if an FPI does not sell the excess holding after breaching the ten per cent limit?",
     "The whole investment in that company by the investor and its group is then treated as foreign direct investment under the procedure set by the Board, and they cannot make further portfolio investments in that company under these regulations.",
     "shall be considered as investment under the Foreign Direct Investment"),
    (FPI, "procedural",
     "What happens if a foreign portfolio investor misses its registration fee payment?",
     "It can still pay the fee together with a late fee within thirty days of the block's expiry. If it pays neither and still holds securities, it may sell them or close its derivatives positions within 360 days after those thirty days.",
     "within three hundred and sixty days from the date of expiry of thirty days"),
    (FPI, "factual",
     "In whose name are an FPI's securities registered?",
     "Unless the Board approves otherwise, securities held by a foreign portfolio investor must be registered in the investor's own name as beneficial owner, with beneficial owner understood as defined in the Depositories Act, 1996.",
     "securities shall be registered in the name of the"),
    # ---------------------------------------------------------------- IRDAI fraud monitoring
    (IR, "factual",
     "How do the IRDAI guidelines define insurance fraud?",
     "Insurance fraud is any act or omission meant to gain an advantage by dishonest or unlawful means, for the person committing it or for related parties. Examples include misappropriating funds, deliberately misrepresenting or hiding material facts, and abusing a position of trust.",
     "dishonest or unlawful means"),
    (IR, "factual",
     "What is a red flag indicator in the insurance fraud framework?",
     "A red flag indicator is a possible warning sign pointing to potential fraud, which may need closer investigation of an event, statement or claim, whether on its own or alongside other indicators.",
     "possible warning sign, that points to a potential fraud"),
    (IR, "factual",
     "Into which categories must insurers classify frauds for reporting?",
     "Insurers use five categories: internal fraud involving staff, distribution channel fraud, policyholder or claims fraud, external fraud by outside parties and vendors, and affinity or complex fraud involving collusion across these groups.",
     "Affinity Fraud or Complex Fraud"),
    (IR, "procedural",
     "Who oversees fraud risk management in an insurer, and how often is the anti-fraud policy reviewed?",
     "The Risk Management Committee is responsible for implementing and overseeing the framework, which must target zero tolerance for fraud. The Board-approved Anti-Fraud Policy must be reviewed regularly, at least once a year.",
     "review such policy regularly, at least annually"),
    (IR, "procedural",
     "How is the Fraud Monitoring Committee structured?",
     "It is headed by a key management person and includes senior staff from areas such as underwriting, claims and legal, and it must avoid conflicts of interest in its composition. A separate Fraud Monitoring Unit, independent of internal audit, supports it.",
     "independent from internal audit"),
    (IR, "procedural",
     "What reports must the Fraud Monitoring Committee submit, and to whom?",
     "It sends quarterly reports to the Risk Management Committee covering its activities, findings and the financial impact of fraud, and the annual fraud risk assessment goes to the Board through that committee. Internal frauds must also be reported to the Audit Committee.",
     "submit quarterly reports to the RMC"),
    (IR, "procedural",
     "What monitoring measures should insurers use to track fraud risk?",
     "They should keep an incident database of people convicted of or attempting fraud, run fraud-sensitive audits, track business trends from distribution channels, monitor vendors against fraud prevention and contract obligations, and analyse customer grievances and complaints.",
     "Incident Database of persons convicted of"),
    (IR, "comparative",
     "How do the fraud obligations of intermediaries differ from those of other distribution channels?",
     "Intermediaries other than individuals must build their own fraud risk framework, with policies, training and reporting to law enforcement, unless insurance is not their primary business, in which case they follow their own regulator's framework plus insurance-specific controls. Other distribution channels simply comply with the insurer's anti-fraud policies and inform it of suspected frauds.",
     "Distribution Channels (those not covered under 10.1) shall comply with the"),
]


# ---------------------------------------------------------------- checks
def squash(text: str) -> str:
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", text).strip()


def load_corpus() -> dict[str, str]:
    return {p.stem: squash(p.read_text(encoding="utf-8")) for p in CORPUS.glob("*.txt")}


def sentences(text: str) -> int:
    return len([s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s])


def longest_copied_run(answer: str, corpus_text: str) -> int:
    toks = re.findall(r"[A-Za-z0-9'₹%.-]+", answer.lower())
    corp = " " + " ".join(re.findall(r"[A-Za-z0-9'₹%.-]+", corpus_text.lower())) + " "
    best = 0
    for i in range(len(toks)):
        n = max(best + 1, 1)
        while i + n <= len(toks) and (" " + " ".join(toks[i:i + n]) + " ") in corp:
            best = n
            n += 1
    return best


def main() -> None:
    corpus = load_corpus()
    problems, rows, audit = [], [], []
    for i, (src, qtype, q, a, ev) in enumerate(PAIRS, 1):
        if src not in corpus:
            problems.append(f"#{i}: unknown source {src}")
            continue
        if squash(ev) not in corpus[src]:
            problems.append(f"#{i}: evidence not found in {src}: {ev!r}")
        n = len(a.split())
        if n < MIN_WORDS:
            problems.append(f"#{i}: answer has {n} words (< {MIN_WORDS})")
        if sentences(a) > MAX_SENTENCES:
            problems.append(f"#{i}: answer has {sentences(a)} sentences (> {MAX_SENTENCES})")
        run = longest_copied_run(a, corpus[src])
        if run >= COPY_RUN:
            problems.append(f"#{i}: {run} consecutive words copied from {src}")
        rows.append({"instruction": q, "response": a})
        audit.append({"id": i, "source": src, "type": qtype, "instruction": q, "response": a,
                      "evidence": ev, "answer_words": n, "longest_copied_run": run})

    starts = collections.Counter(" ".join(r["instruction"].split()[:3]).lower() for r in rows)
    top_start, top_n = starts.most_common(1)[0]
    share = top_n / len(rows)
    if share > MAX_TEMPLATE_SHARE:
        problems.append(f"template '{top_start}' used in {share:.0%} of rows")
    dup_q = [q for q, c in collections.Counter(r["instruction"] for r in rows).items() if c > 1]
    if dup_q:
        problems.append(f"duplicate instructions: {dup_q}")

    if problems:
        print("PROBLEMS:")
        print("\n".join(" - " + p for p in problems))
        raise SystemExit(1)

    (ROOT / "instruction_dataset.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    shuffled = rows[:]
    random.Random(SEED).shuffle(shuffled)
    cut = round(len(shuffled) * TRAIN_FRACTION)
    train, ev = shuffled[:cut], shuffled[cut:]
    splits = ROOT / "data_splits"
    splits.mkdir(exist_ok=True)
    for name, part in (("train", train), ("eval", ev)):
        (splits / f"{name}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in part), encoding="utf-8")
    (ROOT / "docs").mkdir(exist_ok=True)
    (ROOT / "docs" / "dataset_audit.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in audit), encoding="utf-8")

    by_src = collections.Counter(a["source"] for a in audit)
    by_type = collections.Counter(a["type"] for a in audit)
    words = [a["answer_words"] for a in audit]
    toks = sum(len(r["instruction"].split()) + len(r["response"].split()) for r in rows)
    md = ["# Instruction dataset statistics", "",
          f"- Pairs: {len(rows)}; train {len(train)}, eval {len(ev)} (random split, seed {SEED})",
          f"- Answer length: min {min(words)}, mean {sum(words)/len(words):.1f}, max {max(words)} words",
          f"- Approx. words per example (question + answer): {toks/len(rows):.0f}",
          f"- Most common instruction opening: '{top_start}' ({share:.0%} of rows; limit {MAX_TEMPLATE_SHARE:.0%})",
          f"- Longest verbatim copied run in any answer: {max(a['longest_copied_run'] for a in audit)} words (limit < {COPY_RUN})",
          "", "| Source | Pairs |", "|---|---|"]
    md += [f"| {k} | {v} |" for k, v in sorted(by_src.items())]
    md += ["", "| Question type | Pairs |", "|---|---|"]
    md += [f"| {k} | {v} |" for k, v in sorted(by_type.items())]
    (ROOT / "docs" / "dataset_stats.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
