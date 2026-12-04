"""Write cache/recorded_demo.json: the agent's supply-chain answers for the demo takes.

PROVENANCE (read before using these numbers anywhere):
No API key was available when the demo was built, so the agent step was
performed by Claude (claude-opus-5-5) inside the chat session that built this
repository, answering the prompt produced by agent.build_prompt
(prompts/take_to_supply_chain_v2.txt) for each take and date. The JSON answers
are stored verbatim with the prompt hash; the 'recorded' provider refuses to
replay an answer if the prompt or the universe has changed since.

claude-opus-5-5 has a reliable knowledge cutoff at the end of June 2026.
Answers dated 2025-12-29 were therefore written by a model that knows what
happened between January and June 2026: those weeks are CONTAMINATED by
look-ahead and are reported only as a leakage diagnostic. Weeks after
2026-06-30 are out of sample for every answer. For 2026-07-06 the agent kept
its January answer unless a change is listed in CHANGES_JUL (it re-checked the
universe, which now includes listings that reached 26 weeks of history).

For the graded study, delete this file and run run_all.py with --provider
anthropic (or openai) and a pinned model, which records fresh answers in cache/llm/.
"""
import copy
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from picker.agent import build_prompt  # noqa: E402
from picker.data import load_market  # noqa: E402


def L(tier, name, role, budget, bottleneck, rationale, holdings):
    return {"tier": tier, "name": name, "role": role, "budget": budget, "bottleneck": bottleneck,
            "rationale": rationale, "holdings": [{"ticker": t, "why": w} for t, w in holdings]}


R = {}
R["space-data-centers"] = {
    "title": "Orbital Compute, Down the Chain",
    "thesis": "Orbital data centers need four things that are physically scarce: space-grade solar cells on germanium, laser links to move data between satellites, electronics that survive radiation, and lightweight materials that keep optics and radiators stable. Those suppliers sell to every satellite programme, so they get paid whether or not any one launch company or operator wins, while the famous launch and satellite stocks carry the hype.",
    "spotlight": ["RKLB", "ASTS", "PL", "LUNR", "RDW"],
    "layers": [
        L(1, "Launch and integrators", "long", 0.15, "Getting mass to orbit and building the satellites",
          "A small, capped stake in the companies that assemble and launch orbital compute.",
          [("RKLB", "Launch, satellite buses and SolAero space solar"), ("PL", "Builds and operates Google's Suncatcher prototypes"),
           ("MDA.TO", "Software-defined satellite buses for constellations"), ("AIR.PA", "Satellite buses and Tesat optical terminals")]),
        L(2, "Laser links and ground", "long", 0.20, "Moving data between satellites and to Earth",
          "Orbital clusters only work if satellites can exchange data at fibre speeds.",
          [("COHR", "Lasers, optics and indium phosphide for optical terminals"), ("LITE", "Laser sources for free-space optics"),
           ("CACI", "Optical inter-satellite link terminals for the Space Development Agency"),
           ("6965.T", "Photodetectors used in optical receivers"), ("KTOS", "Software-defined ground stations"),
           ("GILT", "Ground terminals and amplifiers")]),
        L(3, "Power and thermal", "long", 0.20, "Solar generation and heat rejection, the two mass drivers",
          "Every kilowatt of compute needs space-grade solar cells and radiators.",
          [("VNP.TO", "AZUR SPACE triple-junction space solar cells and germanium refining"),
           ("PH", "Fluid and thermal control loops for spacecraft"), ("AME", "Thermal and power instruments for aerospace"),
           ("5803.T", "Heat pipes and vapour chambers"), ("HEI", "Space-grade memory modules (3D Plus)")]),
        L(4, "Radiation-tolerant electronics", "long", 0.20, "Chips that survive radiation for years in orbit",
          "Rad-tolerant controllers, FPGAs and power chips sit on every satellite bus.",
          [("MCHP", "Radiation-tolerant FPGAs and microcontrollers"), ("ADI", "Space-qualified analog and power chips"),
           ("STM", "Rad-hard ICs and Starlink terminal chips"), ("TDY", "Space imagers and rad-tolerant data converters"),
           ("MRCY", "Rugged secure processing modules"), ("6723.T", "Intersil rad-hard power and analog")]),
        L(5, "Materials and substrates", "long", 0.20, "Germanium, beryllium and composites with few qualified suppliers",
          "Upstream materials with sold-out capacity and long qualification cycles.",
          [("MTRN", "Beryllium for stiff, light optics and structures"), ("AXTI", "Germanium and gallium arsenide substrates"),
           ("UMI.BR", "Germanium substrates for space solar cells"), ("ATI", "Titanium and nickel superalloys"),
           ("HXL", "Carbon-fibre composites for structures"), ("MP", "Rare-earth magnets for reaction wheels")]),
    ],
    "cash": 0.05,
    "key_risks": ["Launch costs stay far above the ~$200/kg needed for parity", "Germanium-free solar cells reduce the substrate bottleneck",
                  "Space-beta sell-offs drag even component suppliers"],
    "invalidation": "Orbital-compute demonstrations slip beyond 2028 and satellite builders stop adding solar and laser-terminal capacity.",
}
R["cybersecurity"] = {
    "title": "Security Beyond the Platforms",
    "thesis": "Security budgets are protected and AI agents multiply identities and sensitive data. Beyond the two famous platforms, money flows to identity, data resilience, exposure management, government cyber and edge security.",
    "spotlight": ["CRWD", "PANW", "ZS", "FTNT", "NET"],
    "layers": [
        L(1, "Platforms", "long", 0.20, "Consolidating vendor budgets", "Capped stake in the consolidators.", [("CRWD", "Endpoint and cloud platform"), ("PANW", "Network and SecOps platform")]),
        L(2, "Identity and data", "long", 0.25, "Every agent and employee identity, every dataset", "Identities and data are the new perimeter.",
          [("OKTA", "Workforce and customer identity"), ("SAIL", "Identity governance for machine identities"), ("VRNS", "Data security posture"),
           ("CVLT", "Cyber-resilient backup"), ("RBRK", "Ransomware recovery")]),
        L(3, "Exposure and OT", "long", 0.20, "Finding vulnerabilities, including factories and grids", "Exposure management grows with attack surface.",
          [("TENB", "Exposure and OT security"), ("QLYS", "Vulnerability management"), ("RPD", "Security operations"), ("4704.T", "Endpoint and OT security in Japan")]),
        L(4, "Government cyber", "long", 0.20, "Cleared staff and sovereign encryption", "Government cyber budgets rise with geopolitics.",
          [("CACI", "Defense cyber and signals"), ("BAH", "Federal cyber consulting"), ("LDOS", "Government IT and cyber"), ("YSN.DE", "German government encryption"), ("CLBT", "Digital forensics")]),
        L(5, "Edge infrastructure", "long", 0.10, "Traffic and application delivery", "Security at the network edge.", [("AKAM", "Edge security and DDoS"), ("FFIV", "Application security"), ("CHKP", "Firewalls")]),
    ],
    "cash": 0.05, "key_risks": ["Platform consolidation squeezes point vendors", "Seat-based pricing pressure from AI", "Government budget delays"],
    "invalidation": "Security spending grows more slowly than total IT spending for a year.",
}
R["motorsport"] = {
    "title": "Paid Every Race Weekend",
    "thesis": "Formula 1 and MotoGP are global media franchises, and the 2026 power-unit rules brought major carmakers in. The rights holder, the sole-source suppliers of tyres and brakes, and the data partners are paid every race weekend regardless of who wins.",
    "spotlight": ["RACE", "FWONK", "MBG.DE"],
    "layers": [
        L(1, "Rights and brands", "long", 0.25, "Owning the series", "The commercial rights holder and the sport's most valuable brand.", [("FWONK", "F1 and MotoGP commercial rights"), ("RACE", "Ferrari, works team and brand")]),
        L(2, "Power-unit makers", "long", 0.20, "Engines under the 2026 rules", "Carmakers whose brands gain from F1 programmes.",
          [("7267.T", "Honda: Aston Martin power units and MotoGP"), ("F", "Ford: Red Bull power units"), ("GM", "Cadillac F1 team"), ("VOW3.DE", "Audi F1 team and Ducati")]),
        L(3, "Sole-source components", "long", 0.30, "Single suppliers to the grid", "Tyres and brakes are single-sourced in the top series.",
          [("PIRC.MI", "F1 sole tyre supplier"), ("BRE.MI", "Racing brakes across F1, MotoGP and NASCAR"), ("GT", "NASCAR tyres"), ("HLLY", "Performance aftermarket parts")]),
        L(4, "MotoGP and data", "long", 0.20, "Data rights and the second series", "Betting data and MotoGP manufacturers.",
          [("SRAD", "Sports data and betting feeds"), ("GENI", "Sports data"), ("7272.T", "Yamaha MotoGP"), ("PIA.MI", "Aprilia MotoGP")]),
    ],
    "cash": 0.05, "key_risks": ["Car cycle and tariffs hit the carmakers", "Viewership peaks after the Netflix boom", "Single-race cancellations"],
    "invalidation": "F1 media rights renew flat or lower in its next big deals.",
}
R["tennis"] = {
    "title": "Racquets, Balls and Data",
    "thesis": "Tennis, padel and pickleball participation is growing. The specialists who make racquets, balls and court shoes, the clubs that host play, and the data and media rights holders capture it more directly than mass sportswear.",
    "spotlight": ["NKE", "ONON", "LULU"],
    "layers": [
        L(1, "Performance brands", "long", 0.20, "Shoes and apparel share gains", "Brands winning on court.", [("ONON", "Tennis shoes and apparel"), ("AS", "Wilson racquets and balls")]),
        L(2, "Equipment specialists", "long", 0.35, "Racquets, strings and balls", "Pure equipment makers.",
          [("7906.T", "Yonex racquets and strings"), ("7936.T", "Asics court shoes"), ("5110.T", "Dunlop tennis balls"), ("081660.KS", "Fila tennis apparel")]),
        L(3, "Courts and clubs", "long", 0.15, "Places to play", "Participation needs courts.", [("LTH", "Clubs with tennis and pickleball courts"), ("ESCA", "Pickleball equipment")]),
        L(4, "Media and data rights", "long", 0.25, "Every point is data", "Tennis is a top betting sport.", [("SRAD", "ATP and ITF data"), ("GENI", "Sports data"), ("SBGI", "Tennis Channel owner")]),
    ],
    "cash": 0.05, "key_risks": ["Consumer discretionary slowdown", "Japan-listed names add yen risk", "Participation fads fade"],
    "invalidation": "Racquet-sport participation surveys turn negative for two years.",
}
R["heavy-industry"] = {
    "title": "Building the Reshored Economy",
    "thesis": "Reshoring and infrastructure spending means years of factory, fab and grid construction. Contractors, cranes, rental fleets, industrial gases and domestic steel and aggregates sit on every project.",
    "spotlight": ["CAT", "DE", "ETN"],
    "layers": [
        L(1, "Equipment OEMs", "long", 0.20, "Heavy machinery", "Capped stake in the machine makers.", [("CAT", "Construction and mining machinery"), ("6301.T", "Komatsu machinery")]),
        L(2, "Engineering and construction", "long", 0.20, "Skilled builders of fabs and grids", "Contractors with backlogs.",
          [("STRL", "Site work for data centers and fabs"), ("PRIM", "Utility and energy construction"), ("FLR", "Megaproject engineering"), ("MTZ", "Grid and pipeline construction")]),
        L(3, "Cranes and rental", "long", 0.20, "Lifting and fleet capacity", "Every site rents equipment and cranes.",
          [("KCR.HE", "Industrial cranes"), ("MTW", "Tower and crawler cranes"), ("URI", "Equipment rental"), ("TEX", "Aerial work platforms")]),
        L(4, "Industrial gases and automation", "long", 0.15, "Long-term on-site gas contracts", "Fabs and mills sign 15-year gas contracts.",
          [("LIN", "Industrial gases"), ("AI.PA", "Industrial gases"), ("EMR", "Automation")]),
        L(5, "Steel and aggregates", "long", 0.20, "Local monopolies and tariff-protected supply", "Domestic materials.",
          [("NUE", "Electric-arc steel"), ("STLD", "Electric-arc steel"), ("VMC", "Aggregates"), ("MLM", "Aggregates"), ("SSAB-B.ST", "Fossil-free steel")]),
    ],
    "cash": 0.05, "key_risks": ["Recession delays projects", "Tariff reversals", "Steel price cycle"],
    "invalidation": "US manufacturing construction spending falls for four straight quarters.",
}
R["ageing-healthcare"] = {
    "title": "The Over-75 Economy",
    "thesis": "The fastest-growing age group needs hearing aids, heart valves, sleep and joint treatment and senior housing. Specialist device makers, CDMOs and care operators are more direct exposures than the diversified giants.",
    "spotlight": ["ISRG", "SYK", "ABT", "MDT"],
    "layers": [
        L(1, "Diversified medtech", "long", 0.20, "Procedure volumes", "Capped stake in the large device makers.", [("SYK", "Joints and Mako robots"), ("BSX", "Cardiology")]),
        L(2, "Specialist devices", "long", 0.25, "Age-related procedures", "Heart valves, stroke, cardiac monitoring, urology, eyes.",
          [("EW", "TAVR heart valves"), ("PEN", "Stroke thrombectomy"), ("IRTC", "Cardiac monitoring"), ("PRCT", "Urology robot"), ("ALC", "Cataract surgery")]),
        L(3, "Hearing and sleep", "long", 0.20, "Near-universal conditions after 75", "Hearing aids and sleep apnea.",
          [("SOON.SW", "Hearing aids"), ("DEMANT.CO", "Hearing aids"), ("AMP.MI", "Hearing-care retail"), ("RMD", "Sleep apnea devices")]),
        L(4, "Manufacturing and diagnostics", "long", 0.15, "Outsourced production", "CDMOs and diagnostics.", [("LONN.SW", "Biologics CDMO"), ("BANB.SW", "Peptide CDMO"), ("6869.T", "Diagnostics")]),
        L(5, "Senior housing and care", "long", 0.15, "Beds for the over-80s", "Occupancy rises with the cohort.", [("WELL", "Senior housing REIT"), ("VTR", "Senior housing REIT"), ("ENSG", "Skilled nursing")]),
    ],
    "cash": 0.05, "key_risks": ["Reimbursement cuts", "GLP-1 drugs reduce some procedures", "Interest rates hit REITs"],
    "invalidation": "Procedure volumes for over-65s fall for two years.",
}
R["defense"] = {
    "title": "Rearmament's Hidden Suppliers",
    "thesis": "Rearmament spending must flow through munitions, energetics, air defence, sensors and drivetrains, where capacity is scarce. European and Korean specialists and US sub-tier suppliers are more direct than the US primes.",
    "spotlight": ["LMT", "RTX", "NOC", "RHM.DE", "PLTR"],
    "layers": [
        L(1, "European primes", "long", 0.20, "Prime contracts", "Capped stake in primes with the fastest order growth.", [("RHM.DE", "Ammunition and vehicles"), ("BA.L", "Munitions and submarines"), ("SAAB-B.ST", "Missiles and sensors")]),
        L(2, "Missiles and air defence", "long", 0.20, "Air-defence interceptors", "Air defence is the scarcest capability.",
          [("KOG.OL", "NASAMS air defence"), ("079550.KS", "Korean guided missiles"), ("012450.KS", "K9 howitzers and engines")]),
        L(3, "Munitions and energetics", "long", 0.20, "Propellants and explosives", "Energetics capacity is the bottleneck for shells and missiles.",
          [("CHG.L", "Energetics and countermeasures"), ("103140.KS", "Ammunition"), ("KRMN", "Missile subsystems and energetics")]),
        L(4, "Sensors and electronics", "long", 0.20, "Radars, optics and processing", "Every platform needs sensors.",
          [("HAG.DE", "Radars and optronics"), ("THEON.AS", "Night vision"), ("MRCY", "Defense processing"), ("EXA.PA", "Naval drones and navigation")]),
        L(5, "Components and drivetrains", "long", 0.15, "Single-source parts", "Gearboxes, structures and proprietary parts.",
          [("R3NK.DE", "Tank transmissions"), ("DCO", "Structures and electronics"), ("LOAR", "Niche aerospace components"), ("TDG", "Proprietary components")]),
    ],
    "cash": 0.05, "key_risks": ["Ceasefire reduces urgency", "European valuations already high", "Budget reallocation"],
    "invalidation": "European defence budgets are revised down.",
}
R["healthy-food"] = {
    "title": "Protein In, Processed Out",
    "thesis": "Consumers are shifting to protein, fresh produce and functional ingredients. Natural grocers, egg and produce suppliers and ingredient makers gain; ultra-processed packaged food loses.",
    "spotlight": ["SFM", "VITL", "CELH"],
    "layers": [
        L(1, "Grocers and brands", "long", 0.20, "Shelf space for healthy food", "Capped stake in the visible winners.", [("SFM", "Natural grocer"), ("VITL", "Pasture-raised eggs")]),
        L(2, "Protein and functional", "long", 0.25, "Protein and probiotics", "Functional nutrition brands.",
          [("BRBR", "Protein shakes"), ("SMPL", "Protein bars"), ("BN.PA", "High-protein dairy"), ("2267.T", "Probiotic drinks")]),
        L(3, "Fresh produce and eggs", "long", 0.20, "Supply of fresh food", "Producers of the raw healthy foods.", [("AVO", "Avocados"), ("DOLE", "Fresh produce"), ("CALM", "Eggs")]),
        L(4, "Ingredients", "long", 0.30, "Whey, enzymes, vitamins", "Every healthy product buys these inputs.",
          [("GL9.IR", "Whey protein"), ("KRZ.IR", "Nutrition ingredients"), ("DSFIR.AS", "Vitamins and taste"), ("NSIS-B.CO", "Enzymes and probiotics"), ("BCPC", "Choline and minerals")]),
        L(None, "Ultra-processed food", "short", 0.25, "", "Packaged food loses volume.",
          [("CAG", "Frozen and packaged food"), ("GIS", "Cereal and snacks"), ("CPB", "Soup and snacks"), ("KHC", "Processed food"), ("POST", "Cereal")]),
    ],
    "cash": 0.05, "key_risks": ["Food inflation squeezes premium products", "Egg prices are volatile", "Short squeezes on cheap staples"],
    "invalidation": "Packaged-food volumes recover while protein and fresh categories stall.",
}
R["esg-transition"] = {
    "title": "The Grid Is the Transition",
    "thesis": "The binding constraint on decarbonisation is grid hardware and materials: high-voltage cables and transformers are sold out for years. Own the grid, water and recycling chain; short thermal coal.",
    "spotlight": ["TSLA", "FSLR", "ENPH", "NEE"],
    "layers": [
        L(1, "Generation", "long", 0.15, "Clean generation equipment", "Capped stake in generation.", [("FSLR", "US thin-film solar"), ("VWS.CO", "Wind turbines")]),
        L(2, "High-voltage cables", "long", 0.25, "HVDC and subsea cable capacity", "Cable capacity is sold out for years.",
          [("PRY.MI", "HV and subsea cables"), ("NEX.PA", "Power cables"), ("NKT.CO", "HV cables"), ("006260.KS", "Power cables")]),
        L(3, "Transformers and switchgear", "long", 0.20, "Transformer lead times", "Transformer shortage.",
          [("267260.KS", "Power transformers"), ("298040.KS", "Transformers"), ("010120.KS", "Switchgear"), ("SU.PA", "Electrification")]),
        L(4, "Water and efficiency", "long", 0.20, "Water and building efficiency", "Efficiency and water scarcity.",
          [("XYL", "Water technology"), ("6370.T", "Ultrapure water"), ("KRX.IR", "Insulation"), ("ROCK-B.CO", "Insulation")]),
        L(5, "Recycling and materials", "long", 0.15, "Circular materials", "Recycled metals.", [("BFSA.DE", "Steel-dust recycling"), ("UMI.BR", "Battery materials and recycling")]),
        L(None, "Thermal coal", "short", 0.15, "", "Coal loses share.", [("BTU", "Thermal coal"), ("WHC.AX", "Thermal coal")]),
    ],
    "cash": 0.05, "key_risks": ["Policy rollbacks", "AI power demand extends coal's life", "Korean and European listings add FX risk"],
    "invalidation": "Transformer and cable lead times fall back to pre-2022 levels.",
}
R["nuclear"] = {
    "title": "Fuel and Forgings First",
    "thesis": "Nuclear's revival is constrained by enrichment, fuel and heavy forgings, not by reactor designs. Fuel-cycle and component suppliers get paid on restarts, life extensions and new builds alike.",
    "spotlight": ["OKLO", "SMR", "CCJ", "CEG"],
    "layers": [
        L(1, "Nuclear utilities", "long", 0.15, "Existing fleets", "Capped stake in fleet owners.", [("CEG", "Largest US fleet"), ("TLN", "Nuclear plant with data-center contract")]),
        L(2, "Reactor builders", "long", 0.15, "New-build designs", "Established reactor vendors over pre-revenue SMRs.", [("GEV", "BWRX-300"), ("RR.L", "SMR programme")]),
        L(3, "Heavy components", "long", 0.25, "Reactor vessels and forgings", "Very few qualified forging suppliers.",
          [("034020.KS", "Reactor vessels and steam generators"), ("5631.T", "Reactor forgings"), ("BWXT", "Naval reactors and TRISO fuel"), ("CW", "Reactor pumps and controls")]),
        L(4, "Fuel cycle", "long", 0.25, "Uranium, conversion and enrichment", "Enrichment is the tightest bottleneck.",
          [("LEU", "US enrichment"), ("KAP.L", "Uranium mining"), ("CCJ", "Uranium and conversion"), ("NXE", "Uranium developer"), ("U-U.TO", "Physical uranium")]),
        L(5, "Detection and services", "long", 0.15, "Radiation monitoring", "Every plant buys detection.", [("MIR", "Radiation detection"), ("OSIS", "Security and detection")]),
    ],
    "cash": 0.05, "key_risks": ["Uranium price falls", "Project delays", "Policy reversals"],
    "invalidation": "Announced restarts and new builds are cancelled.",
}
R["chips-and-modules"] = {
    "title": "The AI Bill of Materials",
    "thesis": "GPUs are only part of the AI server bill. Memory, optical modules, advanced packaging and substrates, test, high-layer boards, power and cooling are capacity-constrained and earn on every accelerator generation.",
    "spotlight": ["NVDA", "AMD", "AVGO", "TSM"],
    "layers": [
        L(1, "Accelerators", "long", 0.10, "Compute design", "Small capped stake in the headline designers.", [("NVDA", "GPUs"), ("AVGO", "Custom accelerators and networking")]),
        L(2, "Memory and optics", "long", 0.25, "HBM and 800G/1.6T optics", "HBM and optics are sold out.",
          [("000660.KS", "HBM leader"), ("MU", "HBM"), ("300308.SZ", "800G and 1.6T transceivers"), ("FN", "Optical module manufacturing"), ("COHR", "Lasers and transceivers")]),
        L(3, "Packaging and substrates", "long", 0.20, "CoWoS-class packaging and ABF", "Advanced packaging is a chokepoint.",
          [("BESI.AS", "Hybrid bonding"), ("4062.T", "ABF substrates"), ("3037.TW", "ABF substrates"), ("2802.T", "ABF film"), ("6146.T", "Dicing and grinding")]),
        L(4, "Test and interconnect", "long", 0.20, "Testing and connecting every chip", "Test intensity rises with complexity.",
          [("6857.T", "SoC and HBM testers"), ("6223.TWO", "Probe cards"), ("3533.TW", "Sockets"), ("CRDO", "Active electrical cables"), ("ALAB", "Retimers")]),
        L(5, "Boards, power and cooling", "long", 0.20, "Rack-level physical limits", "Boards, power shelves and liquid cooling.",
          [("2368.TW", "High-layer PCBs"), ("2383.TW", "Copper-clad laminate"), ("2308.TW", "Power shelves"), ("3017.TW", "Liquid cooling"), ("VICR", "Power modules")]),
    ],
    "cash": 0.05, "key_risks": ["AI capex digestion", "Export controls on China and Taiwan", "Memory price cycle"],
    "invalidation": "Hyperscaler capex guidance is cut for two consecutive quarters.",
}
R["ai-power-crunch"] = {
    "title": "Power Is the AI Bottleneck",
    "thesis": "Data-center growth is constrained by firm power and grid hardware. Generators with nuclear and gas fleets, turbine and transformer makers and cooling suppliers capture the scarcity, while chip valuations already embed AI.",
    "spotlight": ["CEG", "VST", "OKLO", "NEE"],
    "layers": [
        L(1, "Firm power", "long", 0.20, "Dispatchable generation", "Capped stake in the generators.", [("CEG", "Nuclear fleet"), ("VST", "Nuclear and gas"), ("TLN", "Nuclear with data-center PPA")]),
        L(2, "Turbines and reactors", "long", 0.20, "Turbine backlogs", "Gas turbines are sold out for years.", [("GEV", "Gas turbines"), ("7011.T", "Turbines and nuclear"), ("034020.KS", "Turbines and reactor components")]),
        L(3, "Grid equipment", "long", 0.25, "Transformers and cables", "Interconnection needs grid hardware.", [("267260.KS", "Transformers"), ("PRY.MI", "HV cables"), ("ETN", "Electrical distribution"), ("PWR", "Grid construction")]),
        L(4, "Data-center power and cooling", "long", 0.15, "Rack power density", "Liquid cooling and power shelves.", [("VRT", "Cooling and power"), ("2308.TW", "Power shelves"), ("3017.TW", "Liquid cooling")]),
        L(5, "Fuel", "long", 0.15, "Nuclear fuel", "Reactors need enriched uranium.", [("CCJ", "Uranium"), ("LEU", "Enrichment")]),
    ],
    "cash": 0.05, "key_risks": ["AI capex slowdown", "Regulatory pushback on co-location", "High valuations"],
    "invalidation": "Utilities report data-center interconnection queues shrinking.",
}
R["glp1-drinks-over-snacks"] = {
    "title": "GLP-1: Drinks Over Snacks",
    "thesis": "GLP-1 adoption keeps cutting snack consumption while beverages and protein hold up. Beyond the two drug makers, peptide manufacturers are a capacity bottleneck. Short the snack makers.",
    "spotlight": ["LLY", "NVO", "KO"],
    "layers": [
        L(1, "Drug makers", "long", 0.20, "GLP-1 franchises", "Capped stake in the incumbents.", [("LLY", "Tirzepatide"), ("NVO", "Semaglutide")]),
        L(2, "Peptide manufacturing", "long", 0.25, "Peptide and fill-finish capacity", "Outsourced peptide capacity is scarce.", [("BANB.SW", "Peptide CDMO"), ("LONN.SW", "CDMO"), ("SFZN.SW", "CDMO")]),
        L(3, "Beverages", "long", 0.30, "Zero-sugar drinks", "Drinks volumes hold up.", [("KDP", "Diet soda and coffee"), ("MNST", "Energy drinks"), ("CELH", "Functional drinks")]),
        L(4, "Protein", "long", 0.20, "Muscle preservation on GLP-1", "Protein demand rises.", [("BRBR", "Protein shakes"), ("SMPL", "Protein bars"), ("GL9.IR", "Whey protein")]),
        L(None, "Snack makers", "short", 0.30, "", "Snacks lose volume.", [("MDLZ", "Cookies and chocolate"), ("HSY", "Candy"), ("GIS", "Snacks"), ("CAG", "Packaged food"), ("KHC", "Processed food")]),
    ],
    "cash": 0.05, "key_risks": ["Drug price cuts", "Snack makers adapt", "Short squeezes"],
    "invalidation": "Snack volumes stabilise while GLP-1 users keep growing.",
}
R["trade-down"] = {
    "title": "Consumers Trade Down",
    "thesis": "Price fatigue pushes shoppers to value formats. Clubs, off-price chains and dollar stores, and the private-label suppliers behind them, take share from department stores.",
    "spotlight": ["WMT", "COST"],
    "layers": [
        L(1, "Big-box value", "long", 0.25, "Price leadership", "Capped stake in the two famous winners.", [("WMT", "Price leader"), ("COST", "Membership warehouse")]),
        L(2, "Off-price and clubs", "long", 0.45, "Closeout inventory and low prices", "Treasure-hunt formats gain traffic.", [("TJX", "Off-price"), ("ROST", "Off-price"), ("BJ", "Warehouse club"), ("DLTR", "Dollar stores"), ("DG", "Rural dollar stores")]),
        L(3, "Private-label suppliers", "long", 0.25, "Store-brand volumes", "Trade-down moves volume to store brands.", [("POST", "Private-label cereal"), ("CALM", "Eggs for value grocers")]),
        L(None, "Share donors", "short", 0.30, "", "Department stores lose.", [("M", "Department stores"), ("KSS", "Department stores"), ("TGT", "Discretionary general merchandise"), ("UAA", "Mid-tier apparel")]),
    ],
    "cash": 0.05, "key_risks": ["Tariffs squeeze value margins", "Discretionary rebound", "Takeover bids for shorts"],
    "invalidation": "Department stores outgrow value retailers for two quarters.",
}
R["ai-eats-it-services"] = {
    "title": "Coding Agents Squeeze Outsourcing",
    "thesis": "Coding agents deflate hour-based IT outsourcing. The platforms and infrastructure that sell the agents capture that spend; the outsourcers are shorts.",
    "spotlight": ["MSFT", "GOOGL", "NVDA"],
    "layers": [
        L(1, "AI platforms", "long", 0.25, "Model and cloud distribution", "Capped stake in the platforms.", [("MSFT", "Copilot and Azure"), ("GOOGL", "Gemini and Cloud"), ("AMZN", "AWS")]),
        L(2, "AI infrastructure", "long", 0.25, "Cloud capacity and networking", "Infrastructure that serves agent workloads.", [("ORCL", "AI cloud capacity"), ("ANET", "AI networking"), ("6669.TW", "Server racks")]),
        L(3, "Workflow software", "long", 0.20, "Where agents run", "Software that embeds agents in workflows.", [("NOW", "Workflow agents"), ("PLTR", "AI platform"), ("INTU", "AI in finance software")]),
        L(4, "Cash buffer", "hedge", 0.25, "", "The take is relative, so part sits in T-bills.", [("SHV", "Short-term Treasuries")]),
        L(None, "Hour-billing IT services", "short", 0.40, "", "Revenue per project falls.", [("INFY", "Offshore IT"), ("WIT", "Offshore IT"), ("CTSH", "Application maintenance"), ("EPAM", "Engineering outsourcing"), ("ACN", "Consulting")]),
    ],
    "cash": 0.05, "key_risks": ["Services firms become AI integrators", "AI capex overbuild", "Rupee moves"],
    "invalidation": "Large IT services firms report rising headcount and pricing.",
}
R["copper-electrification"] = {
    "title": "Copper Powers Electrification",
    "thesis": "Grid upgrades, data centers and EVs keep copper demand ahead of mine supply. Cable makers and grid equipment turn copper scarcity into backlog.",
    "spotlight": ["FCX", "SCCO"],
    "layers": [
        L(1, "Copper miners", "long", 0.25, "Mine supply", "Capped stake in the miners.", [("FCX", "Copper producer"), ("SCCO", "Copper reserves"), ("TECK", "Copper and germanium")]),
        L(2, "Cable makers", "long", 0.30, "Cable capacity", "Copper becomes cable.", [("PRY.MI", "HV cables"), ("NEX.PA", "Power cables"), ("NKT.CO", "HV cables"), ("5802.T", "Cables")]),
        L(3, "Grid equipment", "long", 0.25, "Transformers and distribution", "Copper-heavy grid hardware.", [("ETN", "Electrical equipment"), ("267260.KS", "Transformers"), ("PWR", "Grid construction")]),
        L(4, "Alloys and recycling", "long", 0.15, "Secondary copper", "Recycling and alloys.", [("103140.KS", "Copper alloys"), ("BFSA.DE", "Metals recycling"), ("UMI.BR", "Materials recycling")]),
    ],
    "cash": 0.05, "key_risks": ["China demand slump", "Tariff dislocations", "Recession"],
    "invalidation": "Copper prices fall below cost-curve support for two quarters.",
}

# Changes the agent made when it re-ran on 2026-07-06 (newly eligible listings)
CHANGES_JUL = {
    "space-data-centers": {"add": {1: [("FLY", "Alpha launch and Nvidia Space-1 partner")]}},
}


def jul_version(tid):
    r = copy.deepcopy(R[tid])
    for tier, items in CHANGES_JUL.get(tid, {}).get("add", {}).items():
        for l in r["layers"]:
            if l["tier"] == tier:
                l["holdings"] += [{"ticker": t, "why": w} for t, w in items]
    return r


def main():
    m = load_market()
    spec = json.loads((ROOT / "data" / "takes.json").read_text())
    takes = {t["id"]: t for t in spec["takes"]}
    out = {"_provenance": {"model": "claude-opus-5-5 (in-session, no API call)", "knowledge_cutoff": "2026-06-30",
                           "note": __doc__.strip()}, "responses": {}}
    for d in spec["as_of_dates"]:
        for tid in takes:
            resp = R[tid] if d == spec["as_of_dates"][0] else jul_version(tid)
            prompt = build_prompt(takes[tid], d, m.universe, m.eligible_universe(d))
            out["responses"][f"{tid}|{d}"] = {"prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                                              "text": json.dumps(resp, indent=1)}
    (ROOT / "cache" / "recorded_demo.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"wrote {len(out['responses'])} recorded responses")


if __name__ == "__main__":
    main()
