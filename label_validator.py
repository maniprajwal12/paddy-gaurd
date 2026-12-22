"""
PaddyGuard AI - Multilingual Fuzzy Autocorrect & Canonical Paddy Label Validator
================================================================================
Validates free-text infection / nutrient deficiency / toxicity names entered by users
in English, Telugu, Kannada, scientific names, or common farmer aliases/abbreviations.
- Auto-corrects typos safely (e.g. 'rice blst' -> 'rice_blast', 'zink dificency' -> 'zinc_deficiency')
- Supports multi-issue inputs (e.g. 'rice blast, nitrogen deficiency')
- Distinguishes toxicity vs deficiency carefully (e.g. 'iron toxicity' != 'iron deficiency')
- Strictly REJECTS unknown / fake / nonsense names so invalid data NEVER enters model training!
"""
import re
import json
import difflib
import urllib.request
import urllib.error

# Common spelling fixes applied before fuzzy comparison
SPELLING_FIXES = {
    "blst": "blast",
    "blastt": "blast",
    "bactrial": "bacterial",
    "bakterial": "bacterial",
    "bactria": "bacterial",
    "blite": "blight",
    "bligth": "blight",
    "sheth": "sheath",
    "shet": "sheath",
    "broun": "brown",
    "brwon": "brown",
    "spt": "spot",
    "sopt": "spot",
    "dificency": "deficiency",
    "deficency": "deficiency",
    "defeciency": "deficiency",
    "dificiency": "deficiency",
    "deficincy": "deficiency",
    "defic": "deficiency",
    "def": "deficiency",
    "deficent": "deficiency",
    "deficient": "deficiency",
    "low": "deficiency",
    "lack": "deficiency",
    "shortage": "deficiency",
    "toxicty": "toxicity",
    "toxity": "toxicity",
    "toxcity": "toxicity",
    "toxicit": "toxicity",
    "tox": "toxicity",
    "excess": "toxicity",
    "poison": "toxicity",
    "poisoning": "toxicity",
    "nitrogn": "nitrogen",
    "nitrgen": "nitrogen",
    "nitogen": "nitrogen",
    "phosporus": "phosphorus",
    "phosphorous": "phosphorus",
    "phos": "phosphorus",
    "potasium": "potassium",
    "pottasium": "potassium",
    "potass": "potassium",
    "sulphur": "sulfur",
    "sulfer": "sulfur",
    "calicum": "calcium",
    "calcum": "calcium",
    "magnesum": "magnesium",
    "magnisium": "magnesium",
    "magnesim": "magnesium",
    "zink": "zinc",
    "zinck": "zinc",
    "kyra": "khaira",
    "kaira": "khaira",
    "khyra": "khaira",
    "boran": "boron",
    "manganse": "manganese",
    "mangnese": "manganese",
    "coper": "copper",
    "coppr": "copper",
    "molibdenum": "molybdenum",
    "molybden": "molybdenum",
    "chlorin": "chlorine",
    "chlorid": "chlorine",
    "chloride": "chlorine",
    "nikel": "nickel",
    "nickle": "nickel",
    "silcon": "silicon",
    "silica": "silicon",
    "aluminium": "aluminum",
    "aluminm": "aluminum",
    "alumin": "aluminum",
    "bronzin": "bronzing",
    "bronz": "bronzing",
    "tungr": "tungro",
    "tungroo": "tungro",
    "baken": "bakanae",
    "bakane": "bakanae",
    "bakhanae": "bakanae",
    "nematod": "nematode",
    "nematodes": "nematode",
    "milidu": "mildew",
    "mildw": "mildew",
    "scold": "scald",
    "scaldng": "scald",
    "smutt": "smut",
    "salty": "salinity",
    "salin": "salinity",
    "helthy": "healthy",
    "healty": "healthy",
    "halthy": "healthy",
    "disese": "disease",
    "desease": "disease",
    "infction": "infection",
    "insection": "infection",
    "teglu": "tegulu",
    "rogg": "roga",
    "lopm": "lopam",
    "korthe": "korathe",
    "korate": "korathe",
}

# Rich canonical alias table for all 54 classes (EN + Scientific + Telugu + Kannada + translit + farmer slang)
CANONICAL_ALIASES = {
    "healthy": [
        "healthy", "healthy plant", "healthy paddy", "healthy rice", "healthy leaf",
        "no disease", "no infection", "good plant", "clean leaf", "normal", "normal leaf",
        "ఆరోగ్యకరమైన పంట", "తెగులు లేదు", "aarogyam", "aarogyakaramaina panta",
        "ಆರೋಗ್ಯಕರ ಬೆಳೆ", "ರೋಗವಿಲ್ಲ", "aarogyakara bele",
    ],
    "invalid_specimen": [
        "invalid", "not paddy", "not rice", "not a plant", "non plant", "not a leaf",
        "human", "face", "hand", "object", "room", "wall", "desk", "wrong object",
        "వరి ఆకు కాదు", "ఆకు కాదు", "ಭತ್ತದ ಎಲೆ ಅಲ್ಲ", "ಎಲೆ ಅಲ್ಲ",
    ],
    "rice_blast": [
        "rice blast", "blast", "leaf blast", "neck blast", "panicle blast", "node blast",
        "magnaporthe oryzae", "pyricularia oryzae", "pyricularia", "rotten neck",
        "aggi tegulu", "అగ్గి తెగులు", "benki roga", "ಬೆಂಕಿ ರೋಗ", "blast disease",
    ],
    "brown_spot": [
        "brown spot", "brown leaf spot", "bipolaris oryzae", "cochliobolus miyabeanus",
        "helminthosporium", "aaku macha tegulu", "ఆకు మచ్చ తెగులు", "tavudu tegulu",
        "kandu chukke roga", "ಕಂದು ಚುಕ್ಕೆ ರೋಗ", "kandu machche roga",
    ],
    "sheath_blight": [
        "sheath blight", "rhizoctonia solani", "banded blight",
        "paamu poda tegulu", "పాముపొడ తెగులు", "haavu machche roga", "ಹಾವು ಮಚ್ಚೆ ರೋಗ",
    ],
    "sheath_rot": [
        "sheath rot", "sarocladium oryzae", "potta kullu tegulu", "పొట్ట కుళ్ళు తెగులు",
        "tene kole roga", "ತೆನೆ ಕೊಳೆ ರೋಗ", "haale koleyuvike",
    ],
    "false_smut": [
        "false smut", "ustilaginoidea virens", "green smut", "lakshmi disease",
        "kaatika tegulu", "కాటిక తెగులు", "kaadige roga", "ಕಾಡಿಗೆ ರೋಗ",
    ],
    "bakanae": [
        "bakanae", "bakanae disease", "foolish seedling", "fusarium fujikuroi",
        "gibberella fujikuroi", "verri kanki", "వెర్రి కంకి తెగులు", "huchchu sasi roga", "ಹುಚ್ಚು ಸಸಿ ರೋಗ",
    ],
    "stem_rot": [
        "stem rot", "sclerotium oryzae", "magnaporthe salvinii",
        "kaandam kullu", "కాండం కుళ్ళు తెగులు", "kaanda kole roga", "ಕಾಂಡ ಕೊಳೆ ರೋಗ",
    ],
    "narrow_brown_spot": [
        "narrow brown spot", "narrow brown leaf spot", "cercospora janseana", "cercospora",
        "sannapati godhuma macha", "సన్నపాటి గోధుమ మచ్చ తెగులు", "kiridada kandu chukke",
    ],
    "leaf_smut": [
        "leaf smut", "entyloma oryzae", "aaku kaatika tegulu", "ఆకు కాటిక తెగులు", "ele kaadige roga",
    ],
    "stackburn": [
        "stackburn", "stackburn disease", "alternaria padwickii", "pink mold", "ginja macha",
        "గింజ మచ్చ తెగులు", "beejada melina chukke",
    ],
    "crown_sheath_rot": [
        "crown sheath rot", "gaeumannomyces graminis", "black sheath rot", "modalu kullu",
        "మొదలు కుళ్ళు తెగులు", "budada kavacha kole roga",
    ],
    "bacterial_leaf_blight": [
        "bacterial leaf blight", "bacterial blight", "blb", "xanthomonas oryzae", "kresek",
        "leaf blight", "బ్యాక్టీరియా ఆకు ఎండు తెగులు", "aaku endu tegulu",
        "ದುಂಡಾಣು ಎಲೆ ಕಮರುವ ರೋಗ", "dundanu ele kamaruva roga",
    ],
    "bacterial_leaf_streak": [
        "bacterial leaf streak", "bacterial streak", "bls", "xanthomonas oryzicola",
        "బ్యాక్టీరియా ఆకు చారల తెగులు", "aaku chaarala tegulu", "dundanu ele gere roga",
    ],
    "bacterial_panicle_blight": [
        "bacterial panicle blight", "panicle blight", "bpb", "burkholderia glumae",
        "బ్యాక్టీరియా కంకి కుళ్ళు తెగులు", "kanki kullu", "bacteria tene kole",
    ],
    "bacterial_foot_rot": [
        "bacterial foot rot", "foot rot", "erwinia chrysanthemi", "dickeya chrysanthemi",
        "బ్యాక్టీరియా మొదలు కుళ్ళు తెగులు", "dundanu kaandada buda kole",
    ],
    "rice_tungro": [
        "rice tungro", "tungro", "tungro virus", "rtbv", "rtsv", "tungro disease",
        "తుంగ్రో వైరస్ తెగులు", "ತುಂಗ್ರೊ ರೋಗ",
    ],
    "grassy_stunt": [
        "grassy stunt", "rice grassy stunt", "rice grassy stunt virus", "rgsv",
        "gaddi guburu virus", "గడ్డి గుబురు వైరస్", "hullinantaguva roga",
    ],
    "ragged_stunt": [
        "ragged stunt", "rice ragged stunt", "rice ragged stunt virus", "rrsv",
        "ఆకులు ముడత పడే తెగులు", "mududida gidda roga",
    ],
    "stripe_virus": [
        "rice stripe virus", "stripe virus", "rsv", "rice stripe",
        "aaku chaarala virus", "ఆకు చారల వైరస్", "ele gere virus",
    ],
    "yellow_mottle": [
        "rice yellow mottle virus", "yellow mottle", "yellow mottle virus", "rymv",
        "పసుపు మచ్చల వైరస్", "haladi machche virus",
    ],
    "rice_dwarf": [
        "rice dwarf", "rice dwarf virus", "rdv", "potti virus", "పొట్టి వైరస్ తెగులు", "gidda virus",
    ],
    "hoja_blanca": [
        "hoja blanca", "white leaf virus", "rice hoja blanca", "తెల్ల ఆకు వైరస్", "bili ele virus",
    ],
    "yellow_dwarf": [
        "rice yellow dwarf", "yellow dwarf", "yellow dwarf phytoplasma", "phytoplasma",
        "పసుపు మరుగుజ్జు తెగులు", "haladi kubja roga",
    ],
    "ufra_nematode": [
        "ufra", "ufra disease", "ufra nematode", "stem nematode", "ditylenchus angustus",
        "కాండం నులిపురుగు తెగులు", "kaandada jantuhulu",
    ],
    "white_tip_nematode": [
        "white tip nematode", "white tip disease", "aphelenchoides besseyi",
        "తెల్ల కొన నులిపురుగు తెగులు", "bili tudhiya jantuhulu",
    ],
    "root_knot_nematode": [
        "root knot", "root knot nematode", "meloidogyne graminicola", "meloidogyne",
        "వేరు ముడి నులిపురుగు", "veru mudi", "beru gantu jantuhulu",
    ],
    "rice_root_nematode": [
        "rice root nematode", "root nematode", "hirschmanniella oryzae", "hirschmanniella",
        "వరి వేరు నులిపురుగు", "bhattada beru jantuhulu",
    ],
    "nitrogen_deficiency": [
        "nitrogen deficiency", "nitrogen", "n deficiency", "urea deficiency", "general chlorosis",
        "low nitrogen", "nitrogen stress", "yellow older leaves",
        "నత్రజని లోపం", "natrajani lopam", "ಸಾರಜನಕ ಕೊರತೆ", "sarajanaka korathe",
    ],
    "phosphorus_deficiency": [
        "phosphorus deficiency", "phosphorus", "p deficiency", "purple leaf", "purpling",
        "low phosphorus", "phosphorus stress", "dap deficiency",
        "భాస్వరం లోపం", "bhasvaram lopam", "ರಂಜಕ ಕೊರತೆ", "ranjaka korathe",
    ],
    "potassium_deficiency": [
        "potassium deficiency", "potassium", "k deficiency", "potash deficiency", "potash",
        "marginal scorching", "leaf edge burn", "mop deficiency",
        "పొటాషియం లోపం", "potassium lopam", "ಪೊಟ್ಯಾಷಿಯಂ ಕೊರತೆ", "potash korathe",
    ],
    "sulfur_deficiency": [
        "sulfur deficiency", "sulfur", "s deficiency", "upper leaf chlorosis",
        "low sulfur", "sulfur stress", "సల్ఫర్ లోపం", "gandhakam lopam", "ಗಂಧಕ ಕೊರತೆ",
    ],
    "calcium_deficiency": [
        "calcium deficiency", "calcium", "ca deficiency", "tip hook", "white tip hook",
        "కాల్షియం లోపం", "ಕ್ಯಾಲ್ಸಿಯಂ ಕೊರತೆ",
    ],
    "magnesium_deficiency": [
        "magnesium deficiency", "magnesium", "mg deficiency", "interveinal chlorosis",
        "tiger stripe", "మెగ్నీషియం లోపం", "ಮೆಗ್ನೀಷಿಯಂ ಕೊರತೆ",
    ],
    "zinc_deficiency": [
        "zinc deficiency", "zinc", "zn deficiency", "khaira", "khaira disease", "khaira tegulu",
        "జింక్ లోపం", "ఖైరా తెగులు", "ಸತು ಕೊರತೆ", "ಖೈರಾ ರೋಗ",
    ],
    "iron_deficiency": [
        "iron deficiency", "iron chlorosis", "fe deficiency", "bleached white young leaves",
        "low iron", "ఇనుము లోపం", "inumu lopam", "ಕಬ್ಬಿಣದ ಕೊರತೆ", "kabbinada korathe",
    ],
    "boron_deficiency": [
        "boron deficiency", "boron", "b deficiency", "white rolled tips", "panicle sterility",
        "బోరాన్ లోపం", "boron lopam", "ಬೋರಾನ್ ಕೊರತೆ",
    ],
    "manganese_deficiency": [
        "manganese deficiency", "manganese", "mn deficiency", "interveinal necrotic streaks",
        "మాంగనీస్ లోపం", "ಮ್ಯಾಂಗನೀಸ್ ಕೊರತೆ",
    ],
    "copper_deficiency": [
        "copper deficiency", "copper", "cu deficiency", "needle leaves", "bluish green needle",
        "రాగి లోపం", "raagi lopam", "ತಾಮ್ರದ ಕೊರತೆ",
    ],
    "molybdenum_deficiency": [
        "molybdenum deficiency", "molybdenum", "mo deficiency",
        "మాలిబ్డినం లోపం", "ಮಾಲಿಬ್ಡಿನಮ್ ಕೊರತೆ",
    ],
    "chlorine_deficiency": [
        "chlorine deficiency", "chlorine", "cl deficiency", "chloride deficiency",
        "క్లోరిన్ లోపం", "ಕ್ಲೋರಿನ್ ಕೊರತೆ",
    ],
    "nickel_deficiency": [
        "nickel deficiency", "nickel", "ni deficiency", "urea toxicity", "mouse ear",
        "నికెల్ లోపం", "ನಿಕೆಲ್ ಕೊರತೆ",
    ],
    "silicon_deficiency": [
        "silicon deficiency", "silicon", "si deficiency", "soft droopy leaves", "lodging",
        "సిలికాన్ లోపం", "ಸಿಲಿಕಾನ್ ಕೊರತೆ",
    ],
    "iron_toxicity": [
        "iron toxicity", "fe toxicity", "bronzing", "iron bronzing", "excess iron",
        "ఇనుము విషతుల్యత", "కాంస్య వర్ణం", "ಕಬ್ಬಿಣದ ವಿಷತ್ವ", "bronzing roga",
    ],
    "sulfide_toxicity": [
        "hydrogen sulfide toxicity", "sulfide toxicity", "h2s toxicity", "h2s", "akiochi",
        "akiochi disease", "rotten black roots", "హైడ్రోజన్ సల్ఫైడ్ విషతుల్యత", "అకియోచి",
    ],
    "aluminum_toxicity": [
        "aluminum toxicity", "al toxicity", "acid soil stunting", "excess aluminum",
        "అల్యూమినియం విషతుల్యత", "ಅಲ್ಯೂಮಿನಿಯಂ ವಿಷತ್ವ",
    ],
    "manganese_toxicity": [
        "manganese toxicity", "mn toxicity", "excess manganese",
        "మాంగనీస్ విషతుల్యత", "ಮ್ಯಾಂಗನೀಸ್ ವಿಷತ್ವ",
    ],
    "boron_toxicity": [
        "boron toxicity", "b toxicity", "excess boron", "boron burn",
        "బోరాన్ విషతుల్యత", "ಬೋರಾನ್ ವಿಷತ್ವ",
    ],
    "salinity_toxicity": [
        "salinity", "salinity toxicity", "salt stress", "salt toxicity", "sodium toxicity",
        "na toxicity", "alkali soil", "saline soil", "salt injury", "uppu nela",
        "ఉప్పు నేల సమస్య", "ಕ್ಷಾರ ಮಣ್ಣಿನ ವಿಷತ್ವ", "ಉಪ್ಪು ವಿಷತ್ವ",
    ],
    "leaf_scald": [
        "leaf scald", "microdochium oryzae", "monographella albescens", "scald",
        "లీఫ్ స్కాల్డ్", "ఆకు కాలిపోయే తెగులు", "ಲೀಫ್ ಸ್ಕಾಲ್ಡ್", "ಎಲೆ ಕಮರುವ ರೋಗ",
    ],
    "dead_heart": [
        "dead heart", "yellow stem borer", "stem borer", "scirpophaga incertulas", "whitehead",
        "white ear", "chilo", "కాండం తొలుచు పురుగు", "చనిపోయిన మొవ్వ", "ಕಾಂಡ ಕೊರೆಯುವ ಹುಳು",
    ],
    "downy_mildew": [
        "downy mildew", "crazy top", "sclerophthora macrospora",
        "డౌనీ మిల్డ్యూ", "బూజు తెగులు", "ಡೌನಿ ಮಿಲ್ಡ್ಯೂ", "ಬೂಜು ರೋಗ",
    ],
    "rice_hispa": [
        "rice hispa", "hispa", "dicladispa armigera", "hispa beetle", "taataaku tegulu",
        "వరి తాటాకు తెగులు", "హిస్పా పురుగు", "ಹಿಸ್ಪಾ", "ಭತ್ತದ ಹಿಸ್ಪಾ",
    ],
}

# Genuine paddy pests/issues NOT yet in our 54 offline classes (acknowledged politely, NOT trained into wrong class!)
OUTSIDE_VOCAB_REAL_PADDY = [
    "brown plant hopper", "bph", "white backed plant hopper", "wbph", "green leaf hopper", "glh",
    "rice leaf folder", "leaf folder", "leaffolder", "rice thrips", "thrips", "gall midge",
    "earhead bug", "gundhi bug", "rice bug", "rice skipper", "caseworm", "armyworm", "cutworm",
    "whorl maggot", "mealybug", "swarming caterpillar", "panicle mite", "rice root aphid",
    "grain discoloration", "kernel smut", "sheath blotch", "root rot", "flooding stress", "drought",
    "herbicide injury", "cold injury", "heat stress", "rat damage", "zinc toxicity",
]


def _normalize_text(text: str) -> str:
    t = (text or "").strip().lower()
    # Keep unicode letters/marks (Telugu/Kannada!), ASCII letters, digits, spaces
    t = re.sub(r"[^\w\s\u0c00-\u0c7f\u0c80-\u0cff]", " ", t)
    # Collapse 3+ repeated letters (e.g. 'blaaast' -> 'blast')
    t = re.sub(r"([a-z])\1{2,}", r"\1", t)
    t = re.sub(r"\s+", " ", t).strip()
    # Apply word-level spelling corrections
    words = [SPELLING_FIXES.get(w, w) for w in t.split()]
    return " ".join(words)


def _split_multi_input(raw_text: str) -> list[str]:
    """Splits user text like 'rice blst, nitrogen def + khaira' or 'n and k deficiency' cleanly."""
    parts = [p.strip() for p in re.split(r"[,;+&/\n]+|\band\b", raw_text or "", flags=re.IGNORECASE) if p.strip()]
    if len(parts) <= 1:
        return parts
    # Propagate trailing 'deficiency'/'toxicity' to preceding bare element symbols like "n and k deficiency"
    elem_tokens = {"n", "p", "k", "s", "ca", "mg", "zn", "fe", "b", "mn", "cu", "mo", "cl", "ni", "si",
                   "nitrogen", "phosphorus", "potassium", "sulfur", "calcium", "magnesium", "zinc",
                   "iron", "boron", "manganese", "copper", "molybdenum", "chlorine", "nickel", "silicon"}
    last_norm = _normalize_text(parts[-1])
    shared_suffix = None
    if "deficiency" in last_norm.split():
        shared_suffix = "deficiency"
    elif "toxicity" in last_norm.split():
        shared_suffix = "toxicity"
    if shared_suffix:
        expanded = []
        for p in parts:
            pn = _normalize_text(p)
            if pn in elem_tokens:
                expanded.append(f"{pn} {shared_suffix}")
            else:
                expanded.append(p)
        return expanded
    return parts


def _has_toxicity_polarity(norm: str) -> bool:
    return any(w in norm.split() for w in ("toxicity", "bronzing", "akiochi", "salinity", "saline", "salt"))


def _has_deficiency_polarity(norm: str) -> bool:
    return any(w in norm.split() for w in ("deficiency", "chlorosis", "khaira", "purpling"))


def _build_search_index(kb: dict):
    index = []  # (alias_norm, key)
    seen = set()
    for key, aliases in CANONICAL_ALIASES.items():
        if key not in kb:
            continue
        for a in aliases:
            an = _normalize_text(a)
            if an and (an, key) not in seen:
                seen.add((an, key))
                index.append((an, key))
    # Also include titles from KB itself
    for key, entry in kb.items():
        if key == "uncertain":
            continue
        for field in ("english", "scientific_name"):
            val = entry.get(field, "")
            if val:
                an = _normalize_text(val)
                if an and (an, key) not in seen:
                    seen.add((an, key))
                    index.append((an, key))
    return index


def _match_single_term(raw_term: str, kb: dict, index: list) -> dict:
    norm = _normalize_text(raw_term)
    if not norm or len(norm) < 2 or norm.isdigit():
        return {"raw": raw_term, "status": "rejected_unknown", "key": None, "score": 0.0, "suggestions": []}

    # Check exact alias match first
    for an, key in index:
        if norm == an:
            exact_display = (raw_term.strip().lower() == an)
            return {
                "raw": raw_term,
                "status": "exact" if exact_display else "autocorrected",
                "key": key,
                "score": 1.0,
                "matched_alias": an,
                "suggestions": [],
            }

    # Fuzzy + polarity-aware scoring (so 'iron toxicity' NEVER matches 'iron deficiency'!)
    is_tox = _has_toxicity_polarity(norm)
    is_def = _has_deficiency_polarity(norm)
    norm_tokens = set(norm.split())

    # Reject single generic meaningless words (e.g. 'disease', 'deficiency', 'leaf', 'infection')
    generic_only = {"disease", "infection", "deficiency", "toxicity", "leaf", "rice", "paddy", "crop", "plant", "spot", "rot", "virus", "fungal", "bacterial", "stress", "damage", "problem", "issue", "yellow", "brown", "white", "black", "red", "green"}
    if norm_tokens.issubset(generic_only):
        return {"raw": raw_term, "status": "rejected_unknown", "key": None, "score": 0.0, "suggestions": []}

    # Check fuzzy match against outside-vocabulary REAL paddy issues
    for ov in OUTSIDE_VOCAB_REAL_PADDY:
        ovn = _normalize_text(ov)
        if norm == ovn or difflib.SequenceMatcher(None, norm, ovn).ratio() >= 0.84:
            return {
                "raw": raw_term,
                "status": "outside_model_vocab",
                "key": None,
                "matched_alias": ov,
                "score": 0.90,
                "suggestions": [],
            }

    best_per_key = {}
    for an, key in index:
        key_is_tox = ("toxicity" in key)
        key_is_def = ("deficiency" in key)
        # Hard polarity guard: don't swap deficiency <-> toxicity
        if is_tox and key_is_def:
            continue
        if is_def and key_is_tox:
            continue

        an_tokens = set(an.split())
        seq_ratio = difflib.SequenceMatcher(None, norm, an).ratio()
        overlap = len(norm_tokens & an_tokens) / max(len(norm_tokens | an_tokens), 1)
        # Token-level max fuzzy match helps multi-word typos like "bactrial leaf blite"
        token_fuzzy = 0.0
        if len(norm_tokens) > 0 and len(an_tokens) > 0:
            hits = []
            for nt in norm_tokens:
                if len(nt) >= 3:
                    hits.append(max(difflib.SequenceMatcher(None, nt, at).ratio() for at in an_tokens))
            if hits:
                token_fuzzy = sum(hits) / len(hits)

        score = max(seq_ratio, 0.55 * seq_ratio + 0.45 * overlap, 0.50 * token_fuzzy + 0.50 * seq_ratio)
        # Extra boost when a specific element/pathogen word matches exactly (e.g. 'zinc', 'khaira', 'tungro', 'hispa')
        specific_norm = norm_tokens - generic_only
        specific_an = an_tokens - generic_only
        if specific_norm and specific_an and specific_norm.issubset(specific_an):
            # Penalize short ambiguous 1-letter collisions unless it's N/P/K/S/B/Fe/Zn/Mg/Ca/Mn/Cu/Mo/Cl/Ni/Si with deficiency/toxicity
            if all(len(t) >= 3 for t in specific_norm) or is_def or is_tox:
                score = max(score, 0.86)

        if score > best_per_key.get(key, (0.0, ""))[0]:
            best_per_key[key] = (score, an)

    ranked = sorted(best_per_key.items(), key=lambda x: x[1][0], reverse=True)
    if not ranked:
        return {"raw": raw_term, "status": "rejected_unknown", "key": None, "score": 0.0, "suggestions": []}

    top_key, (top_score, top_alias) = ranked[0]
    suggestions = [
        {"key": k, "score": round(sc, 2), "english": kb.get(k, {}).get("english", k)}
        for k, (sc, _) in ranked[:3]
        if sc >= 0.48
    ]

    if top_score >= 0.72:
        return {
            "raw": raw_term,
            "status": "autocorrected",
            "key": top_key,
            "score": round(top_score, 3),
            "matched_alias": top_alias,
            "suggestions": suggestions,
        }
    return {
        "raw": raw_term,
        "status": "rejected_unknown",
        "key": None,
        "score": round(top_score, 3),
        "suggestions": suggestions,
    }


def _gemini_verify_alias(raw_term: str, kb: dict, api_key: str) -> dict | None:
    """Optional online fallback to map obscure regional terms/spellings while rejecting nonsense."""
    if not api_key or len(raw_term.strip()) < 2:
        return None
    try:
        valid_keys = [k for k in kb.keys() if k != "uncertain"]
        prompt = (
            f"A farmer entered this paddy/rice crop condition name: '{raw_term}'. "
            f"Match it ONLY if it genuinely refers to one of these canonical keys: {', '.join(valid_keys)}. "
            "Fix typos/Telugu/Kannada/scientific/common names if valid. "
            "If it is NOT a real paddy disease/pest/nutrient deficiency/toxicity (e.g. random text, food, fever, animal, fake word), "
            "reply with status='UNKNOWN'. "
            "Respond strictly in JSON: {\"status\": \"MATCH\" | \"UNKNOWN\", \"key\": \"canonical_key_or_empty\"}."
        )
        body = json.dumps({
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"response_mime_type": "application/json", "temperature": 0.0},
        }).encode("utf-8")
        for model_id in ("gemini-3.5-flash-lite", "gemini-flash-lite-latest", "gemini-3.5-flash"):
            try:
                url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_id}:generateContent?key={api_key}"
                req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=12) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                    txt = data["candidates"][0]["content"]["parts"][0]["text"].strip()
                    txt = txt.replace("```json", "").replace("```", "").strip()
                    parsed = json.loads(txt)
                    if parsed.get("status") == "MATCH" and parsed.get("key") in kb and parsed.get("key") != "uncertain":
                        return {
                            "raw": raw_term,
                            "status": "autocorrected",
                            "key": parsed["key"],
                            "score": 0.85,
                            "matched_alias": "online_agronomy_verifier",
                            "suggestions": [],
                        }
                    return None
            except urllib.error.HTTPError:
                continue
            except Exception:
                continue
    except Exception:
        pass
    return None


def validate_and_autocorrect_input(
    raw_text: str,
    kb: dict,
    api_key: str = None,
    use_online_verifier: bool = False,
) -> dict:
    """
    Validates & auto-corrects single or multi-issue user text input.
    Returns:
      {
        "accepted": bool,                # True only if >=1 valid 54-class key resolved AND zero rejected garbage
        "matched_items": [...],          # [{raw, status, key, score, ...}]
        "rejected_terms": [...],         # [{raw, status, suggestions, ...}]
        "outside_vocab_terms": [...],    # genuine paddy issues outside our 54 offline classes
        "true_keys": [str, ...],         # deduplicated valid canonical keys
      }
    """
    parts = _split_multi_input(raw_text)
    if not parts:
        return {
            "accepted": False,
            "matched_items": [],
            "rejected_terms": [{"raw": raw_text, "status": "empty", "suggestions": []}],
            "outside_vocab_terms": [],
            "true_keys": [],
        }

    index = _build_search_index(kb)
    matched, rejected, outside = [], [], []
    seen_keys = set()

    for part in parts:
        res = _match_single_term(part, kb, index)
        if res["status"] == "rejected_unknown" and use_online_verifier and api_key:
            cloud_res = _gemini_verify_alias(part, kb, api_key)
            if cloud_res:
                res = cloud_res

        if res["status"] in ("exact", "autocorrected") and res["key"]:
            if res["key"] not in seen_keys:
                seen_keys.add(res["key"])
                matched.append(res)
        elif res["status"] == "outside_model_vocab":
            outside.append(res)
        else:
            rejected.append(res)

    return {
        "accepted": (len(matched) > 0 and len(rejected) == 0),
        "matched_items": matched,
        "rejected_terms": rejected,
        "outside_vocab_terms": outside,
        "true_keys": [m["key"] for m in matched],
    }
