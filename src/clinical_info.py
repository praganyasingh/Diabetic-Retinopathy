"""
Clinical reference data for the two outcomes this model predicts.

This project uses a BINARY "referable DR" framing rather than the full
5-grade ICDR scale, because that's what the underlying training dataset
provides (0 = not referable, 1 = referable). This isn't just a workaround —
it matches how a number of real, deployed DR screening tools work: the
practical decision a health worker or rural screening program needs is
"does this patient need to see an ophthalmologist", not the finer-grained
stage. See README.md for the reasoning.

Important honesty note: because the model only outputs "referable" or "not",
it cannot tell you WHERE in the moderate-to-proliferative range a referable
patient falls, or how urgently. The "Referable DR" guidance below is
necessarily broad — it covers everything from moderate NPDR to proliferative
DR — and says clearly that an ophthalmologist visit is what determines the
actual stage and urgency. Don't present this as if it distinguishes those
stages; it doesn't.

This is educational / triage-support content only — it does not replace an
ophthalmologist's diagnosis.
"""

DR_INFO = {
    "Not Referable": {
        "grade": 0,
        "summary": (
            "No signs of diabetic retinopathy, or only mild non-proliferative changes "
            "(a few microaneurysms) — not at a stage that needs specialist referral."
        ),
        "symptoms": [
            "Usually none — this stage typically has no visual symptoms.",
        ],
        "treatment": [
            "No eye treatment needed at this stage.",
            "Keep blood sugar (HbA1c), blood pressure, and cholesterol in the target range your doctor has set.",
            "Repeat eye screening every 12 months (or 9–12 months if any DR signs were seen), since DR develops silently.",
        ],
        "complications_if_untreated": [
            "Diabetes can still damage the retina over years without symptoms, so skipping annual "
            "screening — not this result — is the real risk here.",
        ],
        "referral_urgency": "Routine",
        "recommended_follow_up": "Annual screening (9–12 months if mild changes were noted)",
    },
    "Referable DR": {
        "grade": 1,
        "summary": (
            "Signs consistent with referable diabetic retinopathy — moderate NPDR or worse. "
            "This model flags referable vs. not; it does NOT distinguish how severe within that "
            "range. An ophthalmologist's exam is what determines the exact stage and urgency."
        ),
        "symptoms": [
            "Vision may still be normal, especially at the milder end of this range.",
            "Possible symptoms across this range include blurred or fluctuating vision, new "
            "floaters, flashes of light, or (in advanced cases) sudden vision loss.",
        ],
        "treatment": [
            "Refer to an ophthalmologist for a full dilated eye exam — this is the next step "
            "regardless of exactly how severe it turns out to be.",
            "The ophthalmologist's exam determines the actual stage and what's needed next: "
            "monitoring, laser treatment (panretinal photocoagulation), anti-VEGF injections, "
            "or in advanced cases vitrectomy surgery.",
            "Tight control of blood sugar, blood pressure, and cholesterol matters a lot from "
            "this point on, regardless of stage.",
        ],
        "complications_if_untreated": [
            "Can progress to more sight-threatening stages, including vitreous haemorrhage "
            "(bleeding inside the eye), tractional retinal detachment, and neovascular glaucoma.",
            "Permanent, irreversible vision loss is possible if this is at the more advanced end "
            "of the referable range and is left unmanaged.",
        ],
        "referral_urgency": "Refer promptly",
        "recommended_follow_up": "Ophthalmologist review — timing depends on what they find",
    },
}


def get_clinical_info(prediction: str) -> dict:
    info = DR_INFO.get(prediction)
    if info is None:
        return {
            "summary": "Unknown class returned by the model.",
            "symptoms": [],
            "treatment": [],
            "complications_if_untreated": [],
            "referral_urgency": "Unknown",
            "recommended_follow_up": "Manual review needed",
        }
    return info


def is_referable(prediction: str) -> bool:
    info = DR_INFO.get(prediction)
    return bool(info) and info["grade"] == 1
