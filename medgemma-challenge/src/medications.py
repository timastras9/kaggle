"""
Medication Database with Fuzzy Matching
Corrects medication name spelling from voice transcription.
"""
import re
from difflib import SequenceMatcher, get_close_matches

# Common medications database - top 300+ prescribed drugs
MEDICATIONS = [
    # Cardiovascular
    "lisinopril", "amlodipine", "atorvastatin", "metoprolol", "losartan",
    "hydrochlorothiazide", "furosemide", "carvedilol", "diltiazem", "verapamil",
    "simvastatin", "pravastatin", "rosuvastatin", "lovastatin", "ezetimibe",
    "warfarin", "clopidogrel", "aspirin", "rivaroxaban", "apixaban",
    "dabigatran", "enoxaparin", "heparin", "digoxin", "amiodarone",
    "spironolactone", "hydralazine", "isosorbide", "nitroglycerin", "nifedipine",
    "propranolol", "atenolol", "bisoprolol", "nebivolol", "labetalol",
    "valsartan", "irbesartan", "olmesartan", "telmisartan", "candesartan",
    "benazepril", "enalapril", "ramipril", "quinapril", "fosinopril",

    # Diabetes
    "metformin", "glipizide", "glyburide", "glimepiride", "pioglitazone",
    "sitagliptin", "saxagliptin", "linagliptin", "alogliptin", "empagliflozin",
    "dapagliflozin", "canagliflozin", "liraglutide", "semaglutide", "dulaglutide",
    "exenatide", "insulin", "lantus", "humalog", "novolog", "levemir", "tresiba",
    "ozempic", "trulicity", "victoza", "jardiance", "farxiga", "invokana",

    # Pain / Anti-inflammatory
    "ibuprofen", "naproxen", "acetaminophen", "tylenol", "advil", "motrin",
    "meloxicam", "celecoxib", "diclofenac", "indomethacin", "ketorolac",
    "tramadol", "hydrocodone", "oxycodone", "morphine", "fentanyl",
    "codeine", "hydromorphone", "methadone", "buprenorphine", "naloxone",
    "gabapentin", "pregabalin", "duloxetine", "amitriptyline", "nortriptyline",
    "lidocaine", "capsaicin", "cyclobenzaprine", "methocarbamol", "baclofen",
    "tizanidine", "carisoprodol", "suboxone", "narcan", "percocet", "vicodin",

    # Mental Health
    "sertraline", "fluoxetine", "escitalopram", "citalopram", "paroxetine",
    "venlafaxine", "desvenlafaxine", "bupropion", "mirtazapine", "trazodone",
    "buspirone", "hydroxyzine", "alprazolam", "lorazepam", "clonazepam",
    "diazepam", "temazepam", "zolpidem", "eszopiclone", "ramelteon",
    "quetiapine", "risperidone", "olanzapine", "aripiprazole", "ziprasidone",
    "haloperidol", "lithium", "lamotrigine", "valproic acid", "carbamazepine",
    "clozapine", "lurasidone", "paliperidone", "abilify", "seroquel", "zyprexa",
    "lexapro", "zoloft", "prozac", "effexor", "cymbalta", "wellbutrin", "xanax",
    "ativan", "klonopin", "valium", "ambien", "lunesta",

    # Respiratory
    "albuterol", "fluticasone", "budesonide", "montelukast", "tiotropium",
    "ipratropium", "formoterol", "salmeterol", "beclomethasone", "mometasone",
    "theophylline", "prednisone", "prednisolone", "methylprednisolone",
    "dexamethasone", "benzonatate", "guaifenesin", "dextromethorphan",
    "cetirizine", "loratadine", "fexofenadine", "diphenhydramine", "promethazine",
    "fluticasone-salmeterol", "budesonide-formoterol", "advair", "symbicort",
    "proair", "ventolin", "flovent", "singulair", "spiriva", "breo",
    "zyrtec", "claritin", "allegra", "benadryl", "flonase", "nasacort",

    # Gastrointestinal
    "omeprazole", "pantoprazole", "esomeprazole", "lansoprazole", "rabeprazole",
    "famotidine", "ranitidine", "sucralfate", "misoprostol", "metoclopramide",
    "ondansetron", "promethazine", "prochlorperazine", "dicyclomine", "hyoscyamine",
    "loperamide", "bismuth", "polyethylene glycol", "lactulose", "docusate",
    "senna", "bisacodyl", "psyllium", "mesalamine", "sulfasalazine",
    "prilosec", "nexium", "prevacid", "protonix", "pepcid", "zofran", "reglan",
    "imodium", "miralax", "colace", "dulcolax", "metamucil",

    # Antibiotics
    "amoxicillin", "azithromycin", "ciprofloxacin", "levofloxacin", "doxycycline",
    "metronidazole", "clindamycin", "sulfamethoxazole", "trimethoprim", "nitrofurantoin",
    "cephalexin", "cefdinir", "ceftriaxone", "cefuroxime", "cefpodoxime",
    "penicillin", "ampicillin", "piperacillin", "vancomycin", "linezolid",
    "gentamicin", "tobramycin", "erythromycin", "clarithromycin", "rifampin",
    "augmentin", "bactrim", "septra", "keflex", "zithromax", "z-pack", "cipro",
    "levaquin", "flagyl", "macrobid",

    # Thyroid
    "levothyroxine", "liothyronine", "methimazole", "propylthiouracil",
    "synthroid", "armour thyroid", "cytomel", "tirosint",

    # Hormones / Reproductive
    "estradiol", "progesterone", "testosterone", "medroxyprogesterone",
    "norethindrone", "ethinyl estradiol", "conjugated estrogens",
    "finasteride", "tamsulosin", "sildenafil", "tadalafil", "vardenafil",
    "premarin", "provera", "depo-provera", "nuvaring", "mirena",
    "viagra", "cialis", "flomax", "proscar", "propecia",

    # Bone Health
    "alendronate", "risedronate", "ibandronate", "zoledronic acid",
    "calcium", "vitamin d", "calcitonin", "denosumab", "teriparatide",
    "fosamax", "boniva", "prolia", "forteo",

    # Immunosuppressants / Rheumatology
    "methotrexate", "hydroxychloroquine", "sulfasalazine", "leflunomide",
    "azathioprine", "mycophenolate", "tacrolimus", "cyclosporine",
    "adalimumab", "etanercept", "infliximab", "rituximab", "tocilizumab",
    "humira", "enbrel", "remicade", "plaquenil", "cellcept", "prograf",

    # Neurology
    "levodopa", "carbidopa", "ropinirole", "pramipexole", "selegiline",
    "entacapone", "amantadine", "benztropine", "trihexyphenidyl",
    "donepezil", "memantine", "rivastigmine", "galantamine",
    "sumatriptan", "rizatriptan", "topiramate", "propranolol",
    "phenytoin", "levetiracetam", "oxcarbazepine", "lacosamide",
    "sinemet", "mirapex", "requip", "aricept", "namenda", "exelon",
    "imitrex", "maxalt", "topamax", "dilantin", "keppra", "trileptal",

    # Ophthalmology
    "latanoprost", "timolol", "brimonidine", "dorzolamide", "travoprost",
    "bimatoprost", "prednisolone acetate", "ketorolac", "olopatadine",
    "lumigan", "xalatan", "combigan", "restasis", "pataday",

    # Dermatology
    "triamcinolone", "hydrocortisone", "clobetasol", "betamethasone",
    "mupirocin", "clotrimazole", "ketoconazole", "terbinafine", "nystatin",
    "tretinoin", "adapalene", "benzoyl peroxide", "isotretinoin",
    "kenalog", "lotrisone", "lamisil", "diflucan", "retin-a", "accutane",

    # Supplements / Vitamins
    "vitamin b12", "vitamin d", "vitamin c", "folic acid", "iron",
    "potassium", "magnesium", "zinc", "calcium", "multivitamin",
    "fish oil", "omega-3", "coq10", "melatonin", "probiotics",

    # Emergency / Critical Care
    "epinephrine", "atropine", "adenosine", "amiodarone", "lidocaine",
    "dopamine", "norepinephrine", "vasopressin", "dobutamine",
    "naloxone", "flumazenil", "activated charcoal", "n-acetylcysteine",
    "epipen", "narcan", "mucomyst",

    # Anticoagulants brand names
    "xarelto", "eliquis", "pradaxa", "lovenox", "coumadin", "jantoven",

    # Other common
    "allopurinol", "colchicine", "probenecid", "febuxostat",
    "tamoxifen", "anastrozole", "letrozole",
    "modafinil", "methylphenidate", "amphetamine", "lisdexamfetamine",
    "provigil", "ritalin", "adderall", "vyvanse", "concerta",
    "naltrexone", "disulfiram", "acamprosate", "vivitrol", "antabuse",
]

# Common phonetic/transcription errors and their corrections
COMMON_ERRORS = {
    "lipitor": "atorvastatin",
    "norvasc": "amlodipine",
    "zestril": "lisinopril",
    "prinivil": "lisinopril",
    "cozaar": "losartan",
    "toprol": "metoprolol",
    "lopressor": "metoprolol",
    "lasix": "furosemide",
    "coreg": "carvedilol",
    "cardizem": "diltiazem",
    "calan": "verapamil",
    "glucophage": "metformin",
    "neurontin": "gabapentin",
    "lyrica": "pregabalin",
    "ultram": "tramadol",
    "norco": "hydrocodone",
    "oxycontin": "oxycodone",
    "percocet": "oxycodone",
    "vicodin": "hydrocodone",
    "tylenol 3": "codeine",
    "dilaudid": "hydromorphone",
    "ms contin": "morphine",
    "duragesic": "fentanyl",
    "motrin": "ibuprofen",
    "aleve": "naproxen",
    "celebrex": "celecoxib",
    "mobic": "meloxicam",
    "flexeril": "cyclobenzaprine",
    "robaxin": "methocarbamol",
    "zanaflex": "tizanidine",
    "soma": "carisoprodol",
}

# Drug classes for context
DRUG_CLASSES = {
    "blood pressure": ["lisinopril", "amlodipine", "metoprolol", "losartan", "hydrochlorothiazide"],
    "cholesterol": ["atorvastatin", "simvastatin", "rosuvastatin", "pravastatin"],
    "diabetes": ["metformin", "glipizide", "insulin", "ozempic", "jardiance"],
    "pain": ["ibuprofen", "acetaminophen", "tramadol", "gabapentin", "hydrocodone"],
    "depression": ["sertraline", "fluoxetine", "escitalopram", "bupropion", "venlafaxine"],
    "anxiety": ["alprazolam", "lorazepam", "buspirone", "hydroxyzine"],
    "sleep": ["zolpidem", "trazodone", "melatonin", "eszopiclone"],
    "acid reflux": ["omeprazole", "pantoprazole", "famotidine", "esomeprazole"],
    "asthma": ["albuterol", "fluticasone", "montelukast", "budesonide"],
    "thyroid": ["levothyroxine", "synthroid", "methimazole"],
    "blood thinner": ["warfarin", "apixaban", "rivaroxaban", "clopidogrel", "aspirin"],
    "antibiotic": ["amoxicillin", "azithromycin", "ciprofloxacin", "doxycycline"],
}


def normalize_medication(text: str) -> str:
    """Normalize medication text for matching."""
    text = text.lower().strip()
    # Remove common filler words
    text = re.sub(r'\b(mg|milligrams?|tablets?|pills?|capsules?|daily|twice|once)\b', '', text)
    # Remove dosages
    text = re.sub(r'\b\d+\s*(mg|mcg|ml|units?)?\b', '', text)
    return text.strip()


def find_medication(spoken_text: str, threshold: float = 0.6) -> dict:
    """
    Find the closest matching medication from spoken text.

    Returns dict with:
    - original: what was spoken
    - match: best matching medication name
    - confidence: match confidence (0-1)
    - alternatives: other possible matches
    """
    normalized = normalize_medication(spoken_text)

    # Check exact match first
    if normalized in MEDICATIONS:
        return {
            "original": spoken_text,
            "match": normalized,
            "confidence": 1.0,
            "alternatives": []
        }

    # Check common error corrections
    if normalized in COMMON_ERRORS:
        return {
            "original": spoken_text,
            "match": COMMON_ERRORS[normalized],
            "confidence": 0.95,
            "alternatives": []
        }

    # Fuzzy matching
    matches = get_close_matches(normalized, MEDICATIONS, n=5, cutoff=threshold)

    if matches:
        # Calculate confidence for best match
        confidence = SequenceMatcher(None, normalized, matches[0]).ratio()
        return {
            "original": spoken_text,
            "match": matches[0],
            "confidence": confidence,
            "alternatives": matches[1:4] if len(matches) > 1 else []
        }

    # No good match found
    return {
        "original": spoken_text,
        "match": None,
        "confidence": 0.0,
        "alternatives": []
    }


def extract_medications(text: str) -> list:
    """
    Extract and correct all medication names from a text string.

    Returns list of dicts with medication info.
    """
    # Common words to ignore (not medications)
    IGNORE_WORDS = {
        "i", "a", "an", "the", "and", "or", "for", "to", "of", "on", "in", "is", "it",
        "take", "taking", "takes", "took", "taken", "my", "me", "am", "are", "was",
        "have", "has", "had", "been", "being", "be", "do", "does", "did", "done",
        "with", "from", "at", "by", "as", "that", "this", "these", "those",
        "pain", "nerve", "blood", "pressure", "medicine", "medication", "medications",
        "pill", "pills", "tablet", "tablets", "capsule", "capsules", "drug", "drugs",
        "daily", "twice", "once", "morning", "night", "evening", "every", "day",
        "called", "named", "generic", "brand", "prescription", "over", "counter",
        "she", "he", "they", "we", "you", "her", "him", "them", "us", "your",
        "diabetes", "cholesterol", "heart", "high", "low", "acid", "reflux",
        "anxiety", "depression", "sleep", "asthma", "thyroid", "yes", "no",
        "mg", "milligrams", "mcg", "ml", "units", "dose", "dosage",
    }

    results = []
    # Clean and tokenize
    clean_text = re.sub(r'[^\w\s]', ' ', text.lower())
    words = clean_text.split()

    # Filter out short words and common words
    candidate_words = [w for w in words if len(w) >= 4 and w not in IGNORE_WORDS]

    i = 0
    matched_indices = set()
    while i < len(candidate_words):
        # Try two-word combinations first (e.g., "vitamin d", "fish oil")
        if i < len(candidate_words) - 1:
            two_word = f"{candidate_words[i]} {candidate_words[i+1]}"
            match = find_medication(two_word, threshold=0.75)
            if match["match"] and match["confidence"] > 0.75:
                results.append(match)
                matched_indices.add(i)
                matched_indices.add(i + 1)
                i += 2
                continue

        # Try single word with higher threshold
        if i not in matched_indices:
            match = find_medication(candidate_words[i], threshold=0.7)
            if match["match"] and match["confidence"] > 0.7:
                results.append(match)

        i += 1

    # Remove duplicates
    seen = set()
    unique_results = []
    for r in results:
        if r["match"] and r["match"] not in seen:
            seen.add(r["match"])
            unique_results.append(r)

    return unique_results


def correct_medications_in_text(text: str) -> str:
    """
    Replace medication mentions in text with correct spellings.
    """
    medications = extract_medications(text)

    corrected = text
    for med in medications:
        if med["original"] != med["match"] and med["confidence"] > 0.6:
            # Case-insensitive replacement
            pattern = re.compile(re.escape(med["original"]), re.IGNORECASE)
            corrected = pattern.sub(med["match"].title(), corrected)

    return corrected


def get_drug_class(medication: str) -> str:
    """Get the drug class for a medication."""
    med_lower = medication.lower()
    for drug_class, meds in DRUG_CLASSES.items():
        if med_lower in meds:
            return drug_class
    return "other"


# Quick test
if __name__ == "__main__":
    # Test cases
    test_phrases = [
        "I take metformin for diabetes",
        "lisinopril and a statin",
        "I'm on the purple pill for acid reflux",
        "tylenol and advil for pain",
        "blood pressure medicine called lisinipril",  # misspelled
        "atorvastatin 40 milligrams daily",
        "I take klonopin and zoloft",
        "metoprolol and amlodipine",
        "she takes lipitor for cholesterol",  # brand name
        "gabapenton for nerve pain",  # misspelled
    ]

    print("Medication Extraction Test")
    print("=" * 50)

    for phrase in test_phrases:
        print(f"\nInput: {phrase}")
        meds = extract_medications(phrase)
        if meds:
            for m in meds:
                print(f"  → {m['match']} (confidence: {m['confidence']:.0%})")
        else:
            print("  → No medications found")

        corrected = correct_medications_in_text(phrase)
        if corrected != phrase:
            print(f"  Corrected: {corrected}")
