"""Generate clean-room Round 2 SQLite SQL-v4 dataset & bundle.

Run:
    python3 data/generate_train_sql_v4_r2.py

Produces:
    data/sql_v4_r2_train.jsonl (1,600 rows: 1,280 new wide-schema + 320 v3 replay)
    data/sql_v4_r2_val.jsonl   (160 rows from 4 completely disjoint val domains)
    dist/knurl_sql_v4_r2_bundle.tar.gz (sql_v4_r2_train.jsonl & sql_v4_r2_val.jsonl at archive root)
"""

from __future__ import annotations

import json
import math
import random
import re
import sqlite3
import tarfile
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DIST_DIR = ROOT / "dist"
V3_BUNDLE = DIST_DIR / "knurl_sql_v3_bundle.tar.gz"
OUT_TRAIN = DATA_DIR / "sql_v4_r2_train.jsonl"
OUT_VAL = DATA_DIR / "sql_v4_r2_val.jsonl"
OUT_BUNDLE = DIST_DIR / "knurl_sql_v4_r2_bundle.tar.gz"

SEED = 42026
MAX_CHARS = 9000  # Comfortably under 3,200 tokens (fits 4096 context with 0 dropped rows)

# Static preapproved BIRD database exclusion list (never reads eval/benchmark files).
# Substring-checked across all serialized messages for distinctive / multi-word names:
FORBIDDEN_BIRD_SUBSTRINGS = frozenset({
    "california_schools",
    "card_games",
    "codebase_community",
    "debit_card_specializing",
    "european_football_1",
    "european_football_2",
    "financial",
    "formula_1",
    "student_club",
    "superhero",
    "thrombosis_prediction",
    "toxicology",
    "app_store",
    "beer_factory",
    "bike_share_1",
    "book_publishing_company",
    "car_retails",
    "chicago_crime",
    "citeseer",
    "coinmarketcap",
    "college_completion",
    "computer_student",
    "craftbeer",
    "cs_semester",
    "disney",
    "food_inspection",
    "food_inspection_2",
    "human_resources",
    "ice_hockey_draft",
    "image_and_language",
    "law_episode",
    "mental_health_survey",
    "mondial_geo",
    "movie_3",
    "movie_platform",
    "movies_4",
    "music_platform_2",
    "music_tracker",
    "olympics",
    "professional_basketball",
    "public_review_platform",
    "regional_sales",
    "retail_complains",
    "retail_world",
    "sales_in_weather",
    "shakespeare",
    "simpson_episodes",
    "soccer_2016",
    "social_media",
    "software_company",
    "student_loan",
    "superstore",
    "synthea",
    "talkingdata",
    "video_games",
    "works_cycles",
    "world_development_indicators",
})

# Complete static BIRD DB name list (including short English words checked against domains & tables)
FORBIDDEN_BIRD_EXACT_NAMES = FORBIDDEN_BIRD_SUBSTRINGS | frozenset({
    "address",
    "airline",
    "authors",
    "books",
    "cars",
    "cookbook",
    "donor",
    "genes",
    "hockey",
    "legislator",
    "menu",
    "movie",
    "restaurant",
    "retails",
    "sales",
    "shipping",
    "shooting",
    "trains",
    "university",
    "world",
})

# Static v3 wide domain names to ensure zero domain collision with v3 replay
V3_WIDE_DOMAINS = frozenset({
    "agricultural_sensors",
    "freight_logistics",
    "hotel_bookings",
    "library_circulation",
    "maritime_ports",
    "municipal_transit",
    "podcast_analytics",
    "semiconductor_fab",
    "ski_resorts",
    "solar_microgrid",
    "textile_weaving",
    "warehouse_robotics",
})

SYSTEM_PROMPTS = (
    (
        "You are an expert SQLite assistant. Answer the user's question with one executable "
        "SQLite query inside a single ```sql code block. Return only the requested columns in "
        "the exact order asked, qualify columns from joined tables, and quote identifiers with "
        "spaces, punctuation, or reserved keywords."
    ),
    (
        "Write a single valid SQLite query in one ```sql fenced block that answers the question. "
        "Match the requested column order exactly, use explicit table aliases for disambiguation, "
        "and properly quote special or reserved column names."
    ),
    (
        "Translate the question into one SQLite SELECT query wrapped in a single ```sql code block. "
        "Do not include commentary outside the code block. Always disambiguate shared column names "
        "with table aliases and quote non-standard identifiers."
    ),
    (
        "Return only one SQLite query inside a ```sql block. Ensure all column references across "
        "joins are table-qualified, special or reserved identifiers are quoted, and the SELECT list "
        "matches the requested columns and order."
    ),
    (
        "As a SQLite specialist, produce one read-only SQLite query in a single ```sql code block. "
        "Use SQLite date functions and floating-point arithmetic where needed, qualify joined columns, "
        "quote special identifiers, and output the exact columns requested."
    ),
    (
        "Provide the exact SQLite query that answers the user's request inside a single ```sql code "
        "block. Qualify ambiguous columns using table aliases, quote reserved or punctuated column "
        "names, and preserve the requested column order."
    ),
)

USER_TEMPLATES = (
    "-- SQLite schema:\n{ddl}\n\nQuestion: {question}",
    "### SQLite Database Schema\n```sql\n{ddl}\n```\n\nQuestion: {question}",
    "Schema (SQLite):\n{ddl}\n\nRequest: {question}",
)

MYSQL_FORBIDDEN_RE = re.compile(
    r"\b(?:YEAR|MONTH|DAY|DATE_FORMAT|DATEDIFF|CURDATE|NOW|ILIKE)\s*\(",
    re.IGNORECASE,
)

REGIONS = ("North", "South", "East", "West")
GROUPS = ("Tier-A", "Tier-B", "Tier-C")
TEAMS = ("Alpha", "Bravo", "Delta", "Gamma")
ORG_STATUSES = ("Active", "Paused")
SITE_STATUSES = ("Active", "Standby", "Maintenance")
ASSET_STATUSES = ("Active", "Idle", "Retired")
STAFF_STATUSES = ("Active", "On-Leave")
EVENT_STATUSES = ("Completed", "Flagged", "Pending")
ISSUE_STATUSES = ("Open", "Closed", "Escalated")

PLACE_WORDS = (
    "Alder", "Birch", "Cinder", "Dune", "Echo", "Fjord", "Granite", "Harbor",
    "Ivory", "Jasper", "Kestrel", "Linden", "Mesa", "Nimbus", "Opal", "Pebble",
    "Quartz", "Ridge", "Spruce", "Timber", "Umber", "Vale", "Willow", "Zephyr",
)
FIRST_NAMES = (
    "Amina", "Bram", "Celine", "Darius", "Elena", "Farid", "Greta", "Hugo",
    "Ines", "Jonah", "Keiko", "Lukas", "Maren", "Nadia", "Omar", "Priya",
    "Quinn", "Rafael", "Sora", "Tomas", "Uma", "Viktor", "Wren", "Yusuf",
)
LAST_NAMES = (
    "Alvarez", "Bauer", "Chandra", "Delgado", "Eriksson", "Farouk", "Gomez",
    "Haddad", "Ito", "Jansen", "Kowalski", "Lindholm", "Mendez", "Novak",
    "Okafor", "Patel", "Richter", "Sato", "Tavares", "Vargas", "Walsh", "Zhou",
)


@dataclass(frozen=True)
class Domain:
    name: str
    org: str
    site: str
    asset: str
    staff: str
    event: str
    issue: str
    decoys: tuple[str, str, str, str, str, str]
    good_col: str
    total_col: str
    asset_types: tuple[str, str, str]
    site_types: tuple[str, str, str]
    staff_types: tuple[str, str, str]
    issue_types: tuple[str, str, str]
    capacity: int
    base_tables: int  # 6..12 for standard queries; distractor_heavy always uses 8..12


# 36 Original Train Domains (disjoint from v3 wide domains, BIRD DBs, and VAL_DOMAINS)
TRAIN_DOMAINS: tuple[Domain, ...] = (
    Domain(
        "geothermal_plants", "basin", "plant", "turbine", "operator", "generation_log", "steam_fault",
        ("plant_budget", "turbine_audit", "rig_vendor", "generation_archive", "operator_roster", "pressure_rule"),
        "net mwh", "gross mwh", ("Flash", "Binary", "Dry-Steam"), ("Base", "Peaker", "Pilot"),
        ("Lead", "Field", "Control"), ("Scaling", "Valve", "Leak"), 420, 6,
    ),
    Domain(
        "aquaculture_farms", "coop", "hatchery", "tank", "biologist", "water_check", "quality_alert",
        ("hatchery_budget", "tank_audit", "feed_vendor", "water_archive", "biologist_roster", "salinity_rule"),
        "healthy stock", "sampled stock", ("Nursery", "Growout", "Brood"), ("Coastal", "Inland", "Recirc"),
        ("Senior", "Lab", "Tech"), ("Oxygen", "Salinity", "Biofilter"), 300, 7,
    ),
    Domain(
        "satellite_telemetry", "constellation", "ground_station", "dish", "controller", "pass_log", "link_drop",
        ("station_budget", "dish_audit", "rf_vendor", "pass_archive", "controller_roster", "signal_rule"),
        "valid frames", "total frames", ("S-Band", "X-Band", "Ka-Band"), ("Polar", "Equatorial", "Backup"),
        ("Flight", "Ground", "RF"), ("Attenuation", "Azimuth", "Sync"), 1200, 8,
    ),
    Domain(
        "cold_chain_pharma", "carrier", "depot", "freezer", "inspector", "transit_log", "temp_excursion",
        ("depot_budget", "freezer_audit", "gel_vendor", "transit_archive", "inspector_roster", "thermal_rule"),
        "intact vials", "shipped vials", ("Ultra-Low", "Cryo-Box", "Chiller"), ("Hub", "Spoke", "Customs"),
        ("QA", "Cold-Ops", "Audit"), ("Seal", "Compressor", "Door"), 800, 9,
    ),
    Domain(
        "wind_turbines", "grid_zone", "wind_farm", "nacelle", "rigger", "output_shift", "blade_alarm",
        ("farm_budget", "nacelle_audit", "blade_vendor", "output_archive", "rigger_roster", "gust_rule"),
        "exported kwh", "potential kwh", ("Direct", "Geared", "Offshore"), ("Ridge", "Plain", "Coast"),
        ("Climb", "SCADA", "Field"), ("Pitch", "Yaw", "Gearbox"), 950, 10,
    ),
    Domain(
        "bakery_production", "guild", "bakery", "oven", "baker", "bake_batch", "crumb_defect",
        ("bakery_budget", "oven_audit", "flour_vendor", "bake_archive", "baker_roster", "proof_rule"),
        "passed loaves", "baked loaves", ("Deck", "Rotary", "Tunnel"), ("Flagship", "Wholesale", "Artisan"),
        ("Head", "Shift", "Pastry"), ("Burn", "Underproof", "Crust"), 360, 11,
    ),
    Domain(
        "wastewater_treatment", "district", "facility", "clarifier", "chemist", "effluent_test", "permit_breach",
        ("facility_budget", "clarifier_audit", "reagent_vendor", "effluent_archive", "chemist_roster", "discharge_rule"),
        "compliant liters", "treated liters", ("Primary", "Secondary", "UV"), ("Metro", "River", "Industrial"),
        ("Lab", "Process", "Compliance"), ("Turbidity", "Nitrate", "pH"), 1500, 12,
    ),
    Domain(
        "museum_conservation", "trust", "gallery", "case_unit", "conservator", "climate_log", "humidity_flag",
        ("gallery_budget", "case_audit", "glass_vendor", "climate_archive", "conservator_roster", "lux_rule"),
        "stable hours", "monitored hours", ("Sealed", "Open-Air", "Vault"), ("Main", "Annex", "Archive"),
        ("Curator", "Textile", "Paper"), ("RH-Drift", "UV-Spike", "Dust"), 168, 6,
    ),
    Domain(
        "battery_gigafactory", "alliance", "gigaplant", "cell_line", "metallurgist", "formation_run", "cell_reject",
        ("plant_budget", "line_audit", "cathode_vendor", "formation_archive", "staff_roster", "voltage_rule"),
        "grade-a cells", "formed cells", ("LFP", "NMC", "Solid"), ("Phase-1", "Phase-2", "Pilot"),
        ("Cell", "Process", "QA"), ("Impedance", "Tab-Weld", "Leakage"), 2000, 7,
    ),
    Domain(
        "forest_firewatch", "sector", "lookout", "sensor_mast", "ranger", "smoke_scan", "beacon_fault",
        ("lookout_budget", "mast_audit", "optics_vendor", "scan_archive", "ranger_roster", "wind_rule"),
        "clear sweeps", "total sweeps", ("Thermal", "Optical", "Lidar"), ("Peak", "Valley", "Canyon"),
        ("Watch", "Aerial", "Trail"), ("Battery", "Lens", "Telemetry"), 240, 8,
    ),
    Domain(
        "botanical_greenhouses", "conservatory", "glasshouse", "bay", "botanist", "irrigation_run", "pest_notice",
        ("house_budget", "bay_audit", "soil_vendor", "irrigation_archive", "botanist_roster", "mist_rule"),
        "thriving trays", "planted trays", ("Tropical", "Arid", "Alpine"), ("North-Wing", "South-Wing", "Research"),
        ("Lead", "Hort", "Soil"), ("Aphid", "Mildew", "Nozzle"), 180, 9,
    ),
    Domain(
        "bridge_inspections", "authority", "corridor", "span", "surveyor", "load_check", "crack_report",
        ("corridor_budget", "span_audit", "steel_vendor", "load_archive", "surveyor_roster", "stress_rule"),
        "passing joints", "tested joints", ("Arch", "Cable", "Truss"), ("Highway", "Rail", "Pedestrian"),
        ("Structural", "NDT", "Field"), ("Spall", "Corrosion", "Bearing"), 220, 10,
    ),
    Domain(
        "coffee_roasteries", "collective", "roastery", "roaster", "roastmaster", "roast_batch", "scorch_flag",
        ("roastery_budget", "roaster_audit", "bean_vendor", "roast_archive", "roster_plan", "curve_rule"),
        "accepted bags", "roasted bags", ("Drum", "Fluid-Bed", "Hybrid"), ("Flagship", "Micro", "Export"),
        ("Master", "Cupping", "Pack"), ("Tipping", "Underdev", "Chaff"), 260, 11,
    ),
    Domain(
        "telescope_observatories", "consortium", "observatory", "mirror_rig", "astronomer", "night_run", "tracking_error",
        ("obs_budget", "rig_audit", "optics_supplier", "night_archive", "astro_roster", "seeing_rule"),
        "usable exposures", "planned exposures", ("Reflector", "Radio", "Solar"), ("Summit", "Desert", "Highland"),
        ("Observer", "Support", "Optics"), ("Guiding", "Dome", "Cryo"), 140, 12,
    ),
    Domain(
        "ferry_operations", "waterway", "pier", "vessel", "captain", "crossing_log", "dock_delay",
        ("pier_budget", "vessel_audit", "fuel_vendor", "crossing_archive", "crew_roster", "tide_rule"),
        "on-time legs", "scheduled legs", ("Catamaran", "Ro-Ro", "Electric"), ("Main", "Island", "Commuter"),
        ("Master", "Mate", "Deck"), ("Fog", "Ramp", "Engine"), 90, 6,
    ),
    Domain(
        "dairy_pasteurization", "creamery", "plant_bay", "vat", "technologist", "milk_run", "spoilage_flag",
        ("bay_budget", "vat_audit", "culture_vendor", "milk_archive", "tech_roster", "temp_rule"),
        "approved liters", "processed liters", ("HTST", "UHT", "Batch"), ("Fluid", "Cheese", "Yogurt"),
        ("Micro", "Dairy", "QA"), ("Coliform", "Temp-Drop", "Valve"), 1100, 7,
    ),
    Domain(
        "recycling_sorting", "council", "mrf_site", "sorter", "foreman", "bale_shift", "jam_ticket",
        ("mrf_budget", "sorter_audit", "belt_vendor", "bale_archive", "foreman_roster", "purity_rule"),
        "clean bales", "sorted bales", ("Optical", "Eddy", "Air-Jet"), ("Urban", "Regional", "Transfer"),
        ("Floor", "Maint", "Safety"), ("Wrap", "Belt-Slip", "Sensor"), 320, 8,
    ),
    Domain(
        "hydroelectric_dams", "watershed", "dam_site", "penstock", "hydrologist", "flow_log", "gate_fault",
        ("dam_budget", "penstock_audit", "turbine_vendor", "flow_archive", "hydro_roster", "head_rule"),
        "dispatched mwh", "available mwh", ("Francis", "Kaplan", "Pelton"), ("Storage", "Run-River", "Pumped"),
        ("Lead", "Control", "Civil"), ("Silt", "Governor", "Seal"), 640, 9,
    ),
    Domain(
        "blood_bank_storage", "chapter", "center", "cooler", "phlebotomist", "unit_audit", "seal_breach",
        ("center_budget", "cooler_audit", "bag_vendor", "unit_archive", "staff_schedule", "shelf_rule"),
        "viable units", "stored units", ("Plasma", "Platelet", "Whole"), ("Central", "Mobile", "Hospital"),
        ("Lead", "Lab", "Intake"), ("Temp", "Label", "Expiry"), 450, 10,
    ),
    Domain(
        "printing_presses", "syndicate", "pressroom", "press", "pressman", "print_run", "ink_smudge",
        ("press_budget", "press_audit", "paper_vendor", "print_archive", "press_roster", "color_rule"),
        "salable sheets", "printed sheets", ("Offset", "Flexo", "Digital"), ("Commercial", "Packaging", "News"),
        ("Lead", "Color", "Bindery"), ("Register", "Smudge", "Web-Break"), 5000, 11,
    ),
    Domain(
        "cable_car_systems", "mountain_op", "station", "gondola", "mechanic", "haul_day", "grip_alert",
        ("station_budget", "gondola_audit", "rope_vendor", "haul_archive", "mech_roster", "gust_limit"),
        "smooth cycles", "total cycles", ("Detachable", "Bi-Cable", "Funicular"), ("Base", "Mid", "Summit"),
        ("Lift", "Rope", "Electric"), ("Grip", "Sheave", "Wind"), 340, 12,
    ),
    Domain(
        "ceramic_kilns", "atelier", "workshop", "kiln", "potter", "firing_cycle", "glaze_flaw",
        ("workshop_budget", "kiln_audit", "clay_vendor", "firing_archive", "potter_roster", "cone_rule"),
        "intact pieces", "fired pieces", ("Gas", "Electric", "Wood"), ("Studio", "Tile", "Tableware"),
        ("Master", "Glaze", "Kiln"), ("Crazing", "Warp", "Thermocouple"), 210, 6,
    ),
    Domain(
        "airport_baggage", "hub_group", "concourse", "carousel", "handler", "bag_wave", "belt_halt",
        ("concourse_budget", "carousel_audit", "scanner_vendor", "wave_archive", "handler_roster", "sla_rule"),
        "on-time bags", "routed bags", ("Tilt-Tray", "Belt", "Sorter"), ("Domestic", "Intl", "Transfer"),
        ("Ramp", "Control", "Tug"), ("Diverter", "Tag-Read", "Motor"), 1800, 7,
    ),
    Domain(
        "desalination_plants", "coastal_board", "desal_unit", "membrane", "specialist", "brine_run", "fouling_alert",
        ("desal_budget", "membrane_audit", "chem_vendor", "brine_archive", "spec_roster", "ppm_rule"),
        "potable m3", "intake m3", ("SWRO", "BWRO", "MED"), ("Municipal", "Island", "Industrial"),
        ("Membrane", "Chem", "Shift"), ("Biofoul", "Scale", "Pump"), 900, 8,
    ),
    Domain(
        "scooter_charging_hubs", "mobility_net", "charge_hub", "cabinet", "swapper", "charge_cycle", "pack_fault",
        ("hub_budget", "cabinet_audit", "cell_vendor", "cycle_archive", "swapper_roster", "soc_rule"),
        "charged packs", "docked packs", ("Fast-DC", "Standard", "Solar"), ("Transit", "Campus", "Downtown"),
        ("Field", "Van", "Bench"), ("Latch", "Thermal", "Connector"), 280, 9,
    ),
    Domain(
        "biogas_digesters", "eco_coop", "digester_yard", "reactor", "agritech", "methane_log", "pressure_trip",
        ("yard_budget", "reactor_audit", "substrate_vendor", "methane_archive", "tech_roster", "gas_rule"),
        "clean nm3", "raw nm3", ("Mesophilic", "Thermophilic", "Dry"), ("Dairy", "Food-Waste", "Crop"),
        ("Bio", "Gas", "Maint"), ("H2S", "Agitator", "Flare"), 720, 10,
    ),
    Domain(
        "packaging_bottling", "bottler", "line_hall", "filler", "line_lead", "bottle_run", "cap_defect",
        ("hall_budget", "filler_audit", "glass_supplier", "bottle_archive", "lead_roster", "torque_rule"),
        "sealed cases", "filled cases", ("Rotary", "Aseptic", "Canning"), ("Beverage", "Sparkling", "Juice"),
        ("Line", "QA", "Sanitation"), ("Torque", "Fill-Level", "Label"), 1400, 11,
    ),
    Domain(
        "elevator_maintenance", "property_grp", "tower", "shaft_car", "tech_lead", "ride_audit", "brake_flag",
        ("tower_budget", "car_audit", "cable_vendor", "ride_archive", "tech_schedule", "level_rule"),
        "normal trips", "logged trips", ("Traction", "Hydraulic", "MRL"), ("Office", "Residential", "Mixed"),
        ("Senior", "Safety", "Dispatch"), ("Door-Sensor", "Brake", "Leveling"), 600, 12,
    ),
    Domain(
        "foundry_casting", "metalworks", "foundry", "furnace", "caster", "pour_heat", "slag_defect",
        ("foundry_budget", "furnace_audit", "alloy_vendor", "pour_archive", "caster_roster", "melt_rule"),
        "sound castings", "poured castings", ("Induction", "Arc", "Crucible"), ("Iron", "Aluminum", "Bronze"),
        ("Melt", "Mold", "QA"), ("Porosity", "Slag", "Shrink"), 250, 6,
    ),
    Domain(
        "veterinary_labs", "vet_network", "clinic_lab", "analyzer", "vet_tech", "assay_batch", "sample_reject",
        ("lab_budget", "analyzer_audit", "kit_vendor", "assay_archive", "vet_roster", "calib_rule"),
        "validated panels", "received panels", ("Hematology", "Chemistry", "PCR"), ("Companion", "Equine", "Avian"),
        ("Lead", "Bench", "Path"), ("Hemolysis", "Clot", "Control"), 310, 7,
    ),
    Domain(
        "stadium_lighting", "venue_ops", "arena", "rig_bank", "electrician", "match_check", "ballast_out",
        ("arena_budget", "rig_audit", "led_vendor", "match_archive", "elec_roster", "lumen_rule"),
        "active fixtures", "installed fixtures", ("LED-Array", "Halide", "Broadcast"), ("Bowl", "Roof", "Field"),
        ("Master", "Rigging", "DMX"), ("Driver", "DMX-Drop", "Overheat"), 480, 8,
    ),
    Domain(
        "grain_elevators", "prairie_coop", "silo_yard", "bin_tower", "grader", "load_batch", "moisture_flag",
        ("yard_budget", "bin_audit", "dryer_vendor", "load_archive", "grader_roster", "grade_rule"),
        "grade-1 tonnes", "received tonnes", ("Concrete", "Steel", "Flat"), ("Rail-Hub", "Country", "River"),
        ("USDA", "Scale", "Dryer"), ("Moisture", "Aeration", "Auger"), 520, 9,
    ),
    Domain(
        "fiber_optics_isp", "backbone", "pop_node", "switch_rack", "net_eng", "link_window", "packet_fault",
        ("pop_budget", "rack_audit", "optic_vendor", "link_archive", "eng_roster", "latency_rule"),
        "clean packets", "sent packets", ("DWDM", "Core-IP", "Edge"), ("Metro", "IXP", "Regional"),
        ("NOC", "Field", "Core"), ("CRC", "Optic-Loss", "BGP"), 3600, 10,
    ),
    Domain(
        "paper_pulping", "timber_grp", "pulp_mill", "digester", "millwright", "sheet_run", "tear_event",
        ("mill_budget", "digester_audit", "chip_vendor", "sheet_archive", "mill_roster", "bright_rule"),
        "prime rolls", "wound rolls", ("Kraft", "TMP", "Recycled"), ("Newsprint", "Board", "Tissue"),
        ("Pulp", "Machine", "Lab"), ("Web-Tear", "Moisture", "Caliper"), 410, 11,
    ),
    Domain(
        "commercial_laundry", "linen_grp", "wash_plant", "tunnel_washer", "attendant", "wash_load", "stain_rework",
        ("plant_budget", "washer_audit", "soap_vendor", "wash_archive", "shift_roster", "ph_rule"),
        "clean bundles", "washed bundles", ("Tunnel", "Barrier", "Extractor"), ("Hospital", "Hospitality", "Uniform"),
        ("Wash", "Press", "Sort"), ("Stain", "Torn", "Temp-Low"), 550, 12,
    ),
    Domain(
        "drone_parcel_pads", "air_grid", "vertiport", "quad_pad", "flight_ops", "sortie_log", "rotor_alert",
        ("port_budget", "pad_audit", "airframe_vendor", "sortie_archive", "ops_roster", "wind_cap"),
        "delivered drops", "dispatched drops", ("VTOL", "Hex", "Fixed-Wing"), ("Suburban", "Rural", "Medical"),
        ("Pilot", "Ground", "Avionics"), ("ESC", "GPS", "Weather"), 190, 8,
    ),
)

# 4 Completely Disjoint Validation Domains
VAL_DOMAINS: tuple[Domain, ...] = (
    Domain(
        "subway_ventilation", "transit_board", "vent_shaft", "fan_unit", "airflow_tech", "airflow_log", "damper_fault",
        ("shaft_budget", "fan_audit", "duct_vendor", "airflow_archive", "tech_roster", "cfm_rule"),
        "nominal cfm", "rated cfm", ("Axial", "Jet", "Reversible"), ("Tunnel", "Platform", "Portal"),
        ("HVAC", "Control", "Tunnel"), ("Damper", "Vibration", "Bearing"), 860, 8,
    ),
    Domain(
        "olive_oil_mills", "grove_union", "press_house", "decanter", "miller", "press_batch", "acidity_flag",
        ("mill_budget", "decanter_audit", "bottle_vendor", "press_archive", "miller_roster", "acid_rule"),
        "extra-virgin kg", "pressed kg", ("Two-Phase", "Three-Phase", "Cold"), ("Estate", "Coop", "Organic"),
        ("Master", "Taster", "Press"), ("Acidity", "Peroxide", "Temp"), 390, 9,
    ),
    Domain(
        "cryogenic_tanks", "gas_division", "cryo_yard", "dewar", "cryo_tech", "boiloff_log", "valve_frost",
        ("yard_budget", "dewar_audit", "vacuum_vendor", "boiloff_archive", "cryo_roster", "bar_rule"),
        "retained kg", "filled kg", ("LN2", "LOX", "LAr"), ("Hospital", "Industrial", "Launch"),
        ("Cryo", "Safety", "Gauge"), ("Relief-Valve", "Vacuum", "Frost"), 740, 10,
    ),
    Domain(
        "concert_acoustics", "hall_network", "auditorium", "array_stack", "sound_eng", "show_log", "clip_alert",
        ("hall_budget", "array_audit", "amp_vendor", "show_archive", "eng_roster", "spl_rule"),
        "clean cues", "total cues", ("Line-Array", "Sub-Bank", "Delay"), ("Symphony", "Theater", "Recital"),
        ("FOH", "Monitor", "System"), ("Clip", "Phase", "RF-Noise"), 260, 11,
    ),
)

ALL_DOMAINS = TRAIN_DOMAINS + VAL_DOMAINS


def quote_ident(name: str, mark: str = '"') -> str:
    return mark + name.replace(mark, mark * 2) + mark


def build_population_data(d: Domain, pop_id: int) -> dict[str, list[dict[str, Any]]]:
    """Generate deterministic relational table rows with edge cases: NULLs, ties, 0-bases, missing FKs, fanout."""
    rng = random.Random(f"{SEED}/{d.name}/pop/{pop_id}")

    if pop_id == 0:
        n_orgs, n_sites, n_assets, n_staff, n_events, n_issues = 6, 16, 28, 18, 72, 44
        zero_sites, zero_assets = 2, 3
        null_staff_prob, zero_base_prob, open_res_prob = 0.14, 0.11, 0.30
    elif pop_id == 1:
        n_orgs, n_sites, n_assets, n_staff, n_events, n_issues = 5, 14, 24, 15, 64, 38
        zero_sites, zero_assets = 3, 4
        null_staff_prob, zero_base_prob, open_res_prob = 0.20, 0.15, 0.40
    else:
        n_orgs, n_sites, n_assets, n_staff, n_events, n_issues = 8, 20, 36, 22, 96, 60
        zero_sites, zero_assets = 2, 4
        null_staff_prob, zero_base_prob, open_res_prob = 0.12, 0.10, 0.28

    orgs = []
    for oid in range(1, n_orgs + 1):
        # Ensure all 4 regions and multiple Active orgs exist in every pop
        region = REGIONS[(oid - 1) % 4]
        status = "Active" if oid <= max(4, n_orgs - 1) else "Paused"
        orgs.append({
            "id": oid,
            "name": f"{PLACE_WORDS[(oid - 1) % len(PLACE_WORDS)]} {d.org.replace('_', ' ').title()} {oid}",
            "status": status,
            "region-code": region,
            "group": GROUPS[(oid - 1) % 3],
            "created_at": str(date(2019 + (oid % 4), 1 + (oid % 11), 5 + (oid % 20))),
        })

    sites = []
    for sid in range(1, n_sites + 1):
        org_id = ((sid - 1) % n_orgs) + 1
        status = "Active" if sid % 5 != 0 else ("Standby" if sid % 10 != 0 else "Maintenance")
        opened = 2012 + (sid % 12)  # spans 2012..2023
        cap = None if sid % 6 == 0 else rng.choice([70, 80, 85, 90, 95, 100])
        sites.append({
            "id": sid,
            f"{d.org}_id": org_id,
            "name": f"{PLACE_WORDS[(sid * 3) % len(PLACE_WORDS)]} {d.site.replace('_', ' ').title()} {sid:02d}",
            "type": d.site_types[(sid - 1) % 3],
            "status": status,
            "opened (year)": opened,
            "capacity (%)": cap,
            "created_at": str(date(opened, 1 + (sid % 12), 1 + (sid % 25))),
        })

    active_site_ids = [s["id"] for s in sites[: n_sites - zero_sites]]
    assets = []
    for aid in range(1, n_assets + 1):
        site_id = active_site_ids[(aid - 1) % len(active_site_ids)]
        atype = d.asset_types[(aid - 1) % 3]
        status = "Retired" if aid % 9 == 0 else ("Idle" if aid % 5 == 0 else "Active")
        # Deliberate ties in "index" across assets
        idx_val = ((aid - 1) % 7) + 1 if pop_id == 1 else ((aid - 1) % 10) + 1
        target = float(rng.choice([70.0, 75.0, 80.0, 85.0, 90.0]))
        amt = None if aid % 7 == 0 else float(rng.choice([120.0, 180.0, 240.0, 300.0, 450.0]))
        assets.append({
            "id": aid,
            f"{d.site}_id": site_id,
            "name": f"{d.asset[:3].upper()}-{100 + aid}",
            "type": atype,
            "status": status,
            "target (%)": target,
            "index": idx_val,
            "amount": amt,
            "created_at": str(date(2020 + (aid % 4), 1 + (aid % 12), 1 + (aid % 26))),
        })

    staff = []
    for stid in range(1, n_staff + 1):
        site_id = ((stid - 1) % n_sites) + 1
        fname = FIRST_NAMES[(stid - 1) % len(FIRST_NAMES)]
        lname = LAST_NAMES[((stid - 1) * 3 + pop_id) % len(LAST_NAMES)]
        staff.append({
            "id": stid,
            f"{d.site}_id": site_id,
            "name": f"{fname} {lname}",
            "type": d.staff_types[(stid - 1) % 3],
            "team-code": TEAMS[(stid - 1) % 4],
            "status": "On-Leave" if stid % 7 == 0 else "Active",
            "group": GROUPS[(stid - 1) % 3],
            "created_at": str(date(2018 + (stid % 6), 1 + (stid % 12), 1 + (stid % 25))),
        })

    # Choose assets that will receive events (leave zero_assets unlogged)
    logged_asset_ids = [a["id"] for a in assets[: n_assets - zero_assets]]
    # Deliberately create a fixed pool of dates spanning 2023, 2024, 2025 with repeated dates (ties!)
    date_pool = [
        str(date(2023, 4, 1) + timedelta(days=k * 19))
        for k in range(52)
        if date(2023, 4, 1) + timedelta(days=k * 19) <= date(2025, 11, 28)
    ]

    events = []
    for eid in range(1, n_events + 1):
        asset_id = logged_asset_ids[(eid - 1) % len(logged_asset_ids)]
        # Ensure first 12 events always have staff, occasional NULLs later; avoid modulo resonance with staff.type
        if eid > 12 and rng.random() < null_staff_prob:
            staff_id = None
        else:
            staff_id = ((eid * 7 + pop_id * 5 + (eid // 6)) % n_staff) + 1
        # Ensure balanced coverage across 2023, 2024, 2025
        if eid <= 12:
            ev_date = f"2023-{1 + (eid % 12):02d}-{5 + (eid % 20):02d}"
        elif eid <= 42:
            ev_date = f"2024-{1 + (eid % 12):02d}-{3 + (eid % 22):02d}"
        elif eid <= 58:
            ev_date = f"2025-{1 + (eid % 6):02d}-{4 + (eid % 20):02d}"
        else:
            ev_date = rng.choice(date_pool)

        order_val = ((eid - 1) % 6) + 1  # deliberate ties in "order"
        is_zero = (eid % 9 == 0) or (eid > 18 and rng.random() < zero_base_prob)
        if is_zero:
            total_val = 0
            good_val = 0
            pass_pct = None
        else:
            # Make deliberate ties in good_val and total_val
            step = max(1, d.capacity // 12)
            total_val = rng.choice([step * m for m in range(5, 13)])
            # Ensure mix of below-target (<70%) and above-target (>=85%)
            ratio_choice = rng.choice([0.50, 0.62, 0.72, 0.80, 0.88, 0.95])
            good_val = int(round(total_val * ratio_choice))
            pass_pct = round(100.0 * good_val / total_val, 1)

        ev_status = rng.choice(["Completed", "Completed", "Completed", "Flagged", "Pending"])
        amt = None if eid % 8 == 0 else float(rng.choice([150.0, 225.0, 300.0, 450.0, 600.0, 750.0]))
        val = None if eid % 7 == 0 else float(rng.choice([12.5, 25.0, 37.5, 50.0, 62.5, 80.0]))
        note = None if eid % 3 == 0 else rng.choice(["Verified", "Recheck", "Approved", "Escalated"])
        events.append({
            "id": eid,
            f"{d.asset}_id": asset_id,
            f"{d.staff}_id": staff_id,
            "date": ev_date,
            "order": order_val,
            d.good_col: good_val,
            d.total_col: total_val,
            "amount": amt,
            "value": val,
            "pass (%)": pass_pct,
            "status": ev_status,
            "review note": note,
            "created_at": ev_date,
        })

    # Link issues ONLY to a subset of events (so several logged assets have NO issues -> guarantees w06 non-empty!)
    # Specifically exclude events belonging to the last 4 logged assets
    issue_eligible_assets = set(logged_asset_ids[:-4])
    issue_eligible_events = [e for e in events if e[f"{d.asset}_id"] in issue_eligible_assets]

    issues = []
    for iid in range(1, n_issues + 1):
        # Create deliberate fanout (multiple issues on the same event!)
        ev = issue_eligible_events[(iid - 1) % max(1, len(issue_eligible_events) // 2)]
        sev = ((iid - 1) % 5) + 1
        istatus = ISSUE_STATUSES[(iid - 1) % 3]
        if iid % 3 == 0 or rng.random() < open_res_prob:
            res_min = None
        else:
            res_min = rng.choice([15, 30, 45, 60, 90, 120, 180])
        amt = None if iid % 5 == 0 else float(rng.choice([50.0, 120.0, 200.0, 350.0, 500.0]))
        val = float(rng.choice([1.5, 2.5, 4.0, 6.5, 9.0]))
        # Ensure plenty of issues in 2024-2025
        idate = ev["date"] if ev["date"] >= "2024-01-01" else f"2024-{1 + (iid % 12):02d}-{2 + (iid % 24):02d}"
        issues.append({
            "id": iid,
            f"{d.event}_id": ev["id"],
            "type": d.issue_types[(iid - 1) % 3],
            "status": istatus,
            "severity (1-5)": sev,
            "resolution (min)": res_min,
            "amount": amt,
            "value": val,
            "date": idate,
            "created_at": idate,
        })

    # Populate all 6 decoy tables with realistic, overlapping column data
    decoy_budget, decoy_audit, decoy_vendor, decoy_archive, decoy_schedule, decoy_alert = d.decoys
    budgets = [
        {
            "id": k,
            f"{d.site}_id": ((k - 1) % n_sites) + 1,
            "name": f"FY{2023 + (k % 3)} Budget {k}",
            "status": "Active" if k % 2 else "Closed",
            "amount": float(10000 * (1 + (k % 5))),
            "fiscal-year": 2023 + (k % 3),
            "group": GROUPS[k % 3],
            "created_at": f"202{3 + (k % 3)}-01-15",
        }
        for k in range(1, 13)
    ]
    audits = [
        {
            "id": k,
            f"{d.asset}_id": ((k - 1) % n_assets) + 1,
            "type": rng.choice(["Annual", "Spot", "Safety"]),
            "status": "Completed" if k % 2 else "Pending",
            "score (0-100)": 60 + (k * 7) % 40,
            "date": f"2024-{1 + (k % 12):02d}-10",
            "index": (k % 5) + 1,
            "created_at": f"2024-{1 + (k % 12):02d}-10",
        }
        for k in range(1, 15)
    ]
    vendors = [
        {
            "id": k,
            f"{d.org}_id": ((k - 1) % n_orgs) + 1,
            "name": f"{PLACE_WORDS[(k * 5) % len(PLACE_WORDS)]} Supply {k}",
            "type": rng.choice(["Primary", "Backup", "Parts"]),
            "status": "Active" if k % 3 else "Paused",
            "contract-fee": float(1200 + k * 250),
            "amount": float(5000 + k * 400),
            "created_at": f"2022-{1 + (k % 12):02d}-01",
        }
        for k in range(1, 11)
    ]
    archives = [
        {
            "id": k,
            f"{d.asset}_id": ((k - 1) % n_assets) + 1,
            "date": f"2022-{1 + (k % 12):02d}-{(k % 25) + 1:02d}",
            "amount": float(999.0 + k * 10),
            "value": float(42.0 + k),
            "order": (k % 4) + 1,
            "status": "Completed",
            "created_at": f"2022-{1 + (k % 12):02d}-28",
        }
        for k in range(1, 17)
    ]
    schedules = [
        {
            "id": k,
            f"{d.staff}_id": ((k - 1) % n_staff) + 1,
            f"{d.site}_id": ((k - 1) % n_sites) + 1,
            "date": f"2024-{1 + (k % 12):02d}-12",
            "order": (k % 3) + 1,
            "type": rng.choice(["Day", "Night", "Swing"]),
            "status": "Active",
            "created_at": f"2024-{1 + (k % 12):02d}-01",
        }
        for k in range(1, 16)
    ]
    alerts = [
        {
            "id": k,
            f"{d.org}_id": ((k - 1) % n_orgs) + 1,
            "name": f"Threshold Policy {k}",
            "type": rng.choice(["Warning", "Critical", "Info"]),
            "target (%)": float(75 + (k % 4) * 5),
            "value": float(10.0 * k),
            "status": "Active",
            "created_at": "2023-01-01",
        }
        for k in range(1, 9)
    ]

    return {
        d.org: orgs,
        d.site: sites,
        d.asset: assets,
        d.staff: staff,
        d.event: events,
        d.issue: issues,
        decoy_budget: budgets,
        decoy_audit: audits,
        decoy_vendor: vendors,
        decoy_archive: archives,
        decoy_schedule: schedules,
        decoy_alert: alerts,
    }


def table_specs(d: Domain) -> list[tuple[str, list[tuple[str, str]]]]:
    """Return ordered (table_name, [(col_name, sql_type_spec), ...]) for 6 core + 6 decoy tables."""
    decoy_budget, decoy_audit, decoy_vendor, decoy_archive, decoy_schedule, decoy_alert = d.decoys
    core = [
        (d.org, [
            ("id", "INTEGER PRIMARY KEY"),
            ("name", "TEXT NOT NULL UNIQUE"),
            ("status", "TEXT NOT NULL"),
            ("region-code", "TEXT NOT NULL"),
            ("group", "TEXT NOT NULL"),
            ("created_at", "TEXT NOT NULL"),
        ]),
        (d.site, [
            ("id", "INTEGER PRIMARY KEY"),
            (f"{d.org}_id", f"INTEGER NOT NULL REFERENCES {d.org}(id)"),
            ("name", "TEXT NOT NULL UNIQUE"),
            ("type", "TEXT NOT NULL"),
            ("status", "TEXT NOT NULL"),
            ("opened (year)", "INTEGER NOT NULL"),
            ("capacity (%)", "INTEGER"),
            ("created_at", "TEXT NOT NULL"),
        ]),
        (d.asset, [
            ("id", "INTEGER PRIMARY KEY"),
            (f"{d.site}_id", f"INTEGER NOT NULL REFERENCES {d.site}(id)"),
            ("name", "TEXT NOT NULL UNIQUE"),
            ("type", "TEXT NOT NULL"),
            ("status", "TEXT NOT NULL"),
            ("target (%)", "REAL NOT NULL"),
            ("index", "INTEGER NOT NULL"),
            ("amount", "REAL"),
            ("created_at", "TEXT NOT NULL"),
        ]),
        (d.staff, [
            ("id", "INTEGER PRIMARY KEY"),
            (f"{d.site}_id", f"INTEGER NOT NULL REFERENCES {d.site}(id)"),
            ("name", "TEXT NOT NULL"),
            ("type", "TEXT NOT NULL"),
            ("team-code", "TEXT NOT NULL"),
            ("status", "TEXT NOT NULL"),
            ("group", "TEXT NOT NULL"),
            ("created_at", "TEXT NOT NULL"),
        ]),
        (d.event, [
            ("id", "INTEGER PRIMARY KEY"),
            (f"{d.asset}_id", f"INTEGER NOT NULL REFERENCES {d.asset}(id)"),
            (f"{d.staff}_id", f"INTEGER REFERENCES {d.staff}(id)"),
            ("date", "TEXT NOT NULL"),
            ("order", "INTEGER NOT NULL"),
            (d.good_col, "INTEGER NOT NULL"),
            (d.total_col, "INTEGER NOT NULL"),
            ("amount", "REAL"),
            ("value", "REAL"),
            ("pass (%)", "REAL"),
            ("status", "TEXT NOT NULL"),
            ("review note", "TEXT"),
            ("created_at", "TEXT NOT NULL"),
        ]),
        (d.issue, [
            ("id", "INTEGER PRIMARY KEY"),
            (f"{d.event}_id", f"INTEGER NOT NULL REFERENCES {d.event}(id)"),
            ("type", "TEXT NOT NULL"),
            ("status", "TEXT NOT NULL"),
            ("severity (1-5)", "INTEGER NOT NULL"),
            ("resolution (min)", "INTEGER"),
            ("amount", "REAL"),
            ("value", "REAL"),
            ("date", "TEXT NOT NULL"),
            ("created_at", "TEXT NOT NULL"),
        ]),
    ]
    decoys = [
        (decoy_archive, [
            ("id", "INTEGER PRIMARY KEY"),
            (f"{d.asset}_id", f"INTEGER NOT NULL REFERENCES {d.asset}(id)"),
            ("date", "TEXT NOT NULL"),
            ("amount", "REAL"),
            ("value", "REAL"),
            ("order", "INTEGER NOT NULL"),
            ("status", "TEXT NOT NULL"),
            ("created_at", "TEXT NOT NULL"),
        ]),
        (decoy_schedule, [
            ("id", "INTEGER PRIMARY KEY"),
            (f"{d.staff}_id", f"INTEGER NOT NULL REFERENCES {d.staff}(id)"),
            (f"{d.site}_id", f"INTEGER NOT NULL REFERENCES {d.site}(id)"),
            ("date", "TEXT NOT NULL"),
            ("order", "INTEGER NOT NULL"),
            ("type", "TEXT NOT NULL"),
            ("status", "TEXT NOT NULL"),
            ("created_at", "TEXT NOT NULL"),
        ]),
        (decoy_budget, [
            ("id", "INTEGER PRIMARY KEY"),
            (f"{d.site}_id", f"INTEGER NOT NULL REFERENCES {d.site}(id)"),
            ("name", "TEXT NOT NULL"),
            ("status", "TEXT NOT NULL"),
            ("amount", "REAL NOT NULL"),
            ("fiscal-year", "INTEGER NOT NULL"),
            ("group", "TEXT NOT NULL"),
            ("created_at", "TEXT NOT NULL"),
        ]),
        (decoy_audit, [
            ("id", "INTEGER PRIMARY KEY"),
            (f"{d.asset}_id", f"INTEGER NOT NULL REFERENCES {d.asset}(id)"),
            ("type", "TEXT NOT NULL"),
            ("status", "TEXT NOT NULL"),
            ("score (0-100)", "INTEGER NOT NULL"),
            ("date", "TEXT NOT NULL"),
            ("index", "INTEGER NOT NULL"),
            ("created_at", "TEXT NOT NULL"),
        ]),
        (decoy_vendor, [
            ("id", "INTEGER PRIMARY KEY"),
            (f"{d.org}_id", f"INTEGER NOT NULL REFERENCES {d.org}(id)"),
            ("name", "TEXT NOT NULL"),
            ("type", "TEXT NOT NULL"),
            ("status", "TEXT NOT NULL"),
            ("contract-fee", "REAL NOT NULL"),
            ("amount", "REAL NOT NULL"),
            ("created_at", "TEXT NOT NULL"),
        ]),
        (decoy_alert, [
            ("id", "INTEGER PRIMARY KEY"),
            (f"{d.org}_id", f"INTEGER NOT NULL REFERENCES {d.org}(id)"),
            ("name", "TEXT NOT NULL"),
            ("type", "TEXT NOT NULL"),
            ("target (%)", "REAL NOT NULL"),
            ("value", "REAL NOT NULL"),
            ("status", "TEXT NOT NULL"),
            ("created_at", "TEXT NOT NULL"),
        ]),
    ]
    return core + decoys


def create_sqlite_db(
    d: Domain,
    data: dict[str, list[dict[str, Any]]],
    num_tables: int,
) -> tuple[sqlite3.Connection, str]:
    """Create in-memory SQLite DB with `num_tables` (6..12) tables and return (conn, ddl_text)."""
    assert 6 <= num_tables <= 12
    specs = table_specs(d)[:num_tables]
    db = sqlite3.connect(":memory:")
    db.execute("PRAGMA foreign_keys = ON")

    ddl_blocks: list[tuple[str, str]] = []
    for tname, cols in specs:
        col_lines = []
        rows = data[tname]
        for i, (cname, cspec) in enumerate(cols):
            # Quote identifiers with spaces, punctuation, or reserved keywords in DDL
            needs_quote = (
                not re.fullmatch(r"[a-z_][a-z0-9_]*", cname)
                or cname in {"order", "group", "index", "value", "date"}
            )
            rendered = quote_ident(cname, '"') if needs_quote else cname
            sample = next((r[cname] for r in rows if r[cname] is not None), None)
            comma = "," if i + 1 < len(cols) else ""
            hint = f" -- e.g. {sample!r}" if sample is not None and i > 0 and cname not in {f"{d.org}_id", f"{d.site}_id", f"{d.asset}_id", f"{d.staff}_id", f"{d.event}_id"} else ""
            col_lines.append(f"  {rendered} {cspec}{comma}{hint}")
        create_sql = f"CREATE TABLE {tname} (\n" + "\n".join(col_lines) + "\n);"
        db.execute(create_sql)
        col_names = [c for c, _ in cols]
        placeholders = ",".join("?" for _ in col_names)
        db.executemany(
            f"INSERT INTO {tname} VALUES ({placeholders})",
            [tuple(r[c] for c in col_names) for r in rows],
        )
        ddl_blocks.append((tname, create_sql))
    db.commit()

    # Deterministic interleaving of decoy tables into DDL display for realism
    rng = random.Random(f"{SEED}/{d.name}/ddl/{num_tables}")
    display_blocks = list(ddl_blocks)
    if num_tables > 6:
        core_blocks = display_blocks[:6]
        decoy_blocks = display_blocks[6:]
        rng.shuffle(decoy_blocks)
        merged: list[tuple[str, str]] = []
        di = 0
        for ci, cb in enumerate(core_blocks):
            merged.append(cb)
            if ci in (1, 3, 4, 5) and di < len(decoy_blocks):
                merged.append(decoy_blocks[di])
                di += 1
        while di < len(decoy_blocks):
            merged.append(decoy_blocks[di])
            di += 1
        display_blocks = merged

    ddl_text = "\n\n".join(sql for _, sql in display_blocks)
    return db, ddl_text


def rows_equal(actual: list[tuple[Any, ...]], expected: list[tuple[Any, ...]], tol: float = 1e-9) -> bool:
    if len(actual) != len(expected):
        return False
    for r1, r2 in zip(actual, expected):
        if len(r1) != len(r2):
            return False
        for v1, v2 in zip(r1, r2):
            if v1 is None and v2 is None:
                continue
            if (v1 is None) != (v2 is None):
                return False
            if isinstance(v1, (int, float)) and isinstance(v2, (int, float)):
                if isinstance(v1, bool) or isinstance(v2, bool):
                    if v1 != v2:
                        return False
                elif not math.isclose(float(v1), float(v2), rel_tol=tol, abs_tol=tol):
                    return False
            elif v1 != v2:
                return False
    return True


def sql_sort_key(val: Any) -> tuple[int, Any]:
    """Match SQLite ASC NULLS FIRST ordering."""
    return (0, "") if val is None else (1, val)


def build_queries(
    d: Domain,
    domain_idx: int,
) -> list[tuple[str, str, str, str, str, Callable[[dict[str, list[dict[str, Any]]]], list[tuple[Any, ...]]]]]:
    """Build 40 query specs: (template_id, category, difficulty, question, sql, oracle_fn).

    Exact category split per domain (sum = 40):
        12 joins_wide (30%)
        10 group_agg (25%)
         8 sqlite_dates_math_nulls (20%)
         6 cte_window_subquery (15%)
         4 distractor_heavy (10%)
    """
    O, S, A, ST, E, I = d.org, d.site, d.asset, d.staff, d.event, d.issue
    good_raw, total_raw = d.good_col, d.total_col
    region = REGIONS[domain_idx % 4]
    atype = d.asset_types[domain_idx % 3]
    stype = d.site_types[domain_idx % 3]
    sttype = d.staff_types[domain_idx % 3]
    team = TEAMS[domain_idx % 4]
    opened_cut = 2014 + (domain_idx % 4)
    idx_cut = 5 + (domain_idx % 3)
    res_cut = 90 + (domain_idx % 2) * 30
    amt_cut = 200.0 + (domain_idx % 2) * 100.0
    total_cut = d.capacity

    specs: list[tuple[str, str, str, str, str, Callable[[dict[str, list[dict[str, Any]]]], list[tuple[Any, ...]]]]] = []

    def add(
        tid: str,
        cat: str,
        diff: str,
        q_variants: tuple[str, ...],
        sql_builder: Callable[[Callable[[str], str]], str],
        oracle: Callable[[dict[str, list[dict[str, Any]]]], list[tuple[Any, ...]]],
    ) -> None:
        # Mix double-quotes (~75%) and backticks (~25%) deterministically
        mark = "`" if (domain_idx + len(specs)) % 4 == 0 else '"'
        q_fn = lambda col: quote_ident(col, mark)
        question = q_variants[(domain_idx + len(specs)) % len(q_variants)]
        sql = sql_builder(q_fn)
        specs.append((tid, cat, diff, question, sql, oracle))

    # =========================================================================
    # CATEGORY 1: joins_wide (12 templates -> 384 train, 48 val)
    # =========================================================================

    # 1. j01: 2-table INNER JOIN (event + asset) with reserved words "index", "order", repeated id/status
    def o_j01(data):
        amap = {r["id"]: r for r in data[A]}
        out = []
        for e in data[E]:
            a = amap[e[f"{A}_id"]]
            if a["type"] == atype and e["status"] == "Completed":
                out.append((e["id"], a["name"], a["index"], e["order"], e["status"]))
        out.sort(key=lambda r: (r[3], r[0]))
        return out

    add(
        "j01_2tab_event_asset", "joins_wide", "medium",
        (
            f"For completed {E} records belonging to {A} units of type '{atype}', return the {E} id, {A} name, {A} index, {E} order, and {E} status. Sort by {E} order ascending, then {E} id ascending.",
            f"List the {E} id, {A} name, {A} index, {E} order, and {E} status for every Completed {E} linked to a '{atype}' {A}. Order by {E} order, then {E} id.",
        ),
        lambda q: (
            f"SELECT e.id, a.name, a.{q('index')}, e.{q('order')}, e.status "
            f"FROM {E} e INNER JOIN {A} a ON a.id = e.{A}_id "
            f"WHERE a.type = '{atype}' AND e.status = 'Completed' "
            f"ORDER BY e.{q('order')}, e.id"
        ),
        o_j01,
    )

    # 2. j02: 2-table LEFT JOIN (event LEFT JOIN staff) with NULL FK, hyphenated team-code, reserved date & group
    def o_j02(data):
        stmap = {r["id"]: r for r in data[ST]}
        out = []
        for e in data[E]:
            if e["amount"] is not None and e["amount"] >= amt_cut:
                st = stmap.get(e[f"{ST}_id"])
                out.append((
                    e["id"], e["date"],
                    st["name"] if st else None,
                    st["team-code"] if st else None,
                    st["group"] if st else None,
                ))
        out.sort(key=lambda r: (r[1], r[0]))
        return out

    add(
        "j02_2tab_event_staff_left", "joins_wide", "medium",
        (
            f"Show the {E} id, {E} date, {ST} name, {ST} team-code, and {ST} group for all {E} rows with amount at least {int(amt_cut)}, including rows with no assigned {ST}. Order by {E} date then {E} id.",
            f"For every {E} where amount >= {int(amt_cut)}, return {E} id, date, and the matching {ST} name, team-code, and group (keeping NULLs when no {ST} is assigned). Sort by {E} date, then {E} id.",
        ),
        lambda q: (
            f"SELECT e.id, e.{q('date')}, st.name, st.{q('team-code')}, st.{q('group')} "
            f"FROM {E} e LEFT JOIN {ST} st ON st.id = e.{ST}_id "
            f"WHERE e.amount >= {int(amt_cut)} "
            f"ORDER BY e.{q('date')}, e.id"
        ),
        o_j02,
    )

    # 3. j03: 3-table INNER JOIN (event -> asset -> site) with spaced good_col, parenthesized opened (year), repeated name/status/amount
    def o_j03(data):
        smap = {r["id"]: r for r in data[S]}
        amap = {r["id"]: r for r in data[A]}
        out = []
        for e in data[E]:
            a = amap[e[f"{A}_id"]]
            s = smap[a[f"{S}_id"]]
            if s["status"] == "Active" and s["opened (year)"] >= opened_cut:
                out.append((s["name"], a["name"], e["date"], e[good_raw], e["amount"], e["id"]))
        out.sort(key=lambda r: (r[0], r[5]))
        return [r[:5] for r in out]

    add(
        "j03_3tab_event_asset_site", "joins_wide", "medium",
        (
            f"For active {S} locations opened in {opened_cut} or later, return the {S} name, {A} name, {E} date, {good_raw}, and {E} amount for each {E}. Sort by {S} name then {E} id.",
            f"List {S} name, {A} name, {E} date, {good_raw}, and {E} amount for {E} records under Active {S} sites with opened (year) >= {opened_cut}, ordered by {S} name, then {E} id.",
        ),
        lambda q: (
            f"SELECT s.name, a.name, e.{q('date')}, e.{q(good_raw)}, e.amount "
            f"FROM {E} e "
            f"INNER JOIN {A} a ON a.id = e.{A}_id "
            f"INNER JOIN {S} s ON s.id = a.{S}_id "
            f"WHERE s.status = 'Active' AND s.{q('opened (year)')} >= {opened_cut} "
            f"ORDER BY s.name, e.id"
        ),
        o_j03,
    )

    # 4. j04: 3-table INNER JOIN (org -> site -> asset) with region-code, group, target (%), index
    def o_j04(data):
        omap = {r["id"]: r for r in data[O]}
        smap = {r["id"]: r for r in data[S]}
        out = []
        for a in data[A]:
            s = smap[a[f"{S}_id"]]
            o = omap[s[f"{O}_id"]]
            if o["status"] == "Active" and a["status"] != "Retired":
                out.append((o["region-code"], o["group"], s["name"], a["name"], a["target (%)"], a["index"], a["id"]))
        out.sort(key=lambda r: (r[0], r[5], r[6]))
        return [r[:5] for r in out]

    add(
        "j04_3tab_org_site_asset", "joins_wide", "medium",
        (
            f"Return the {O} region-code, {O} group, {S} name, {A} name, and {A} target (%) for non-Retired {A} records under Active {O} organizations. Sort by {O} region-code, then {A} index, then {A} id.",
            f"For every Active {O}, list its region-code, group, {S} name, {A} name, and target (%) excluding Retired {A} items. Order by {O} region-code, {A} index, and {A} id.",
        ),
        lambda q: (
            f"SELECT o.{q('region-code')}, o.{q('group')}, s.name, a.name, a.{q('target (%)')} "
            f"FROM {O} o "
            f"INNER JOIN {S} s ON s.{O}_id = o.id "
            f"INNER JOIN {A} a ON a.{S}_id = s.id "
            f"WHERE o.status = 'Active' AND a.status <> 'Retired' "
            f"ORDER BY o.{q('region-code')}, a.{q('index')}, a.id"
        ),
        o_j04,
    )

    # 5. j05: 4-table INNER JOIN (org -> site -> asset -> event) with reserved "value" & repeated name/id
    def o_j05(data):
        omap = {r["id"]: r for r in data[O]}
        smap = {r["id"]: r for r in data[S]}
        amap = {r["id"]: r for r in data[A]}
        out = []
        for e in data[E]:
            a = amap[e[f"{A}_id"]]
            s = smap[a[f"{S}_id"]]
            o = omap[s[f"{O}_id"]]
            if o["region-code"] == region and e["value"] is not None:
                out.append((o["name"], s["name"], a["type"], e["id"], e["value"]))
        out.sort(key=lambda r: (-r[4], r[3]))
        return out

    add(
        "j05_4tab_org_site_asset_event", "joins_wide", "hard",
        (
            f"For {E} records in the '{region}' region that have a non-NULL value, return the {O} name, {S} name, {A} type, {E} id, and {E} value. Sort by {E} value descending, then {E} id ascending.",
            f"Across {O}, {S}, {A}, and {E}, list {O} name, {S} name, {A} type, {E} id, and {E} value for '{region}' region rows where {E} value is not NULL, ordered by {E} value DESC, {E} id ASC.",
        ),
        lambda q: (
            f"SELECT o.name, s.name, a.type, e.id, e.{q('value')} "
            f"FROM {E} e "
            f"INNER JOIN {A} a ON a.id = e.{A}_id "
            f"INNER JOIN {S} s ON s.id = a.{S}_id "
            f"INNER JOIN {O} o ON o.id = s.{O}_id "
            f"WHERE o.{q('region-code')} = '{region}' AND e.{q('value')} IS NOT NULL "
            f"ORDER BY e.{q('value')} DESC, e.id"
        ),
        o_j05,
    )

    # 6. j06: 4-table INNER JOIN (event -> staff -> site -> org)
    def o_j06(data):
        omap = {r["id"]: r for r in data[O]}
        smap = {r["id"]: r for r in data[S]}
        stmap = {r["id"]: r for r in data[ST]}
        out = []
        for e in data[E]:
            stid = e[f"{ST}_id"]
            if stid is None:
                continue
            st = stmap[stid]
            s = smap[st[f"{S}_id"]]
            o = omap[s[f"{O}_id"]]
            if st["type"] == sttype and e["status"] == "Completed":
                out.append((e["id"], st["name"], st["group"], s["name"], o["region-code"]))
        out.sort(key=lambda r: r[0])
        return out

    add(
        "j06_4tab_event_staff_site_org", "joins_wide", "hard",
        (
            f"For Completed {E} records handled by a '{sttype}' {ST}, return {E} id, {ST} name, {ST} group, the {ST}'s home {S} name, and that {S}'s {O} region-code. Sort by {E} id.",
            f"Join {E} to {ST}, {ST}'s {S}, and {O}: list {E} id, {ST} name, {ST} group, {S} name, and {O} region-code where {ST} type is '{sttype}' and {E} status is 'Completed'. Order by {E} id.",
        ),
        lambda q: (
            f"SELECT e.id, st.name, st.{q('group')}, s.name, o.{q('region-code')} "
            f"FROM {E} e "
            f"INNER JOIN {ST} st ON st.id = e.{ST}_id "
            f"INNER JOIN {S} s ON s.id = st.{S}_id "
            f"INNER JOIN {O} o ON o.id = s.{O}_id "
            f"WHERE st.type = '{sttype}' AND e.status = 'Completed' "
            f"ORDER BY e.id"
        ),
        o_j06,
    )

    # 7. j07: 4-table INNER JOIN (issue -> event -> asset -> site) with severity (1-5)
    def o_j07(data):
        smap = {r["id"]: r for r in data[S]}
        amap = {r["id"]: r for r in data[A]}
        emap = {r["id"]: r for r in data[E]}
        out = []
        for iss in data[I]:
            if iss["severity (1-5)"] >= 3:
                e = emap[iss[f"{E}_id"]]
                a = amap[e[f"{A}_id"]]
                s = smap[a[f"{S}_id"]]
                out.append((iss["id"], s["name"], a["name"], iss["severity (1-5)"], iss["status"]))
        out.sort(key=lambda r: (-r[3], r[0]))
        return out

    add(
        "j07_4tab_issue_event_asset_site", "joins_wide", "hard",
        (
            f"For all {I} records with severity (1-5) of 3 or higher, show {I} id, {S} name, {A} name, severity (1-5), and {I} status. Sort by severity descending, then {I} id ascending.",
            f"List {I} id, {S} name, {A} name, {I} severity (1-5), and {I} status for {I} rows where severity (1-5) >= 3. Order by severity descending, then {I} id.",
        ),
        lambda q: (
            f"SELECT i.id, s.name, a.name, i.{q('severity (1-5)')}, i.status "
            f"FROM {I} i "
            f"INNER JOIN {E} e ON e.id = i.{E}_id "
            f"INNER JOIN {A} a ON a.id = e.{A}_id "
            f"INNER JOIN {S} s ON s.id = a.{S}_id "
            f"WHERE i.{q('severity (1-5)')} >= 3 "
            f"ORDER BY i.{q('severity (1-5)')} DESC, i.id"
        ),
        o_j07,
    )

    # 8. j08: 3-table LEFT JOIN (site -> asset -> event) preserving unmatched sites & assets
    def o_j08(data):
        a_by_s: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for a in data[A]:
            a_by_s[a[f"{S}_id"]].append(a)
        e_by_a: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for e in data[E]:
            e_by_a[e[f"{A}_id"]].append(e)
        out = []
        for s in data[S]:
            if s["type"] != stype:
                continue
            alist = a_by_s.get(s["id"], [])
            if not alist:
                out.append((s["name"], None, None, None))
            else:
                for a in alist:
                    elist = e_by_a.get(a["id"], [])
                    if not elist:
                        out.append((s["name"], a["name"], None, None))
                    else:
                        for e in elist:
                            out.append((s["name"], a["name"], e["id"], e["date"]))
        out.sort(key=lambda r: (sql_sort_key(r[0]), sql_sort_key(r[1]), sql_sort_key(r[2])))
        return out

    add(
        "j08_3tab_left_site_asset_event", "joins_wide", "medium",
        (
            f"For every '{stype}' {S}, list its {S} name along with any {A} name, {E} id, and {E} date, keeping {S} locations with no {A} and {A} units with no {E}. Order by {S} name, {A} name, and {E} id.",
            f"Show all '{stype}' {S} names with their {A} names, {E} ids, and {E} dates using LEFT JOINs so sites without assets and assets without events still appear. Sort by {S} name, {A} name, {E} id.",
        ),
        lambda q: (
            f"SELECT s.name, a.name, e.id, e.{q('date')} "
            f"FROM {S} s "
            f"LEFT JOIN {A} a ON a.{S}_id = s.id "
            f"LEFT JOIN {E} e ON e.{A}_id = a.id "
            f"WHERE s.type = '{stype}' "
            f"ORDER BY s.name, a.name, e.id"
        ),
        o_j08,
    )

    # 9. j09: 3-table join (issue INNER JOIN event LEFT JOIN staff) with repeated date/amount/status
    def o_j09(data):
        emap = {r["id"]: r for r in data[E]}
        stmap = {r["id"]: r for r in data[ST]}
        out = []
        for iss in data[I]:
            if iss["status"] != "Closed":
                e = emap[iss[f"{E}_id"]]
                st = stmap.get(e[f"{ST}_id"])
                out.append((iss["id"], iss["date"], e["order"], st["name"] if st else None, iss["amount"]))
        out.sort(key=lambda r: r[0])
        return out

    add(
        "j09_3tab_issue_event_staff_left", "joins_wide", "medium",
        (
            f"For all non-Closed {I} records, return {I} id, {I} date, the linked {E} order, the assigned {ST} name (NULL if unassigned), and {I} amount. Sort by {I} id.",
            f"List {I} id, {I} date, {E} order, {ST} name (via LEFT JOIN), and {I} amount for every {I} whose status is not 'Closed', ordered by {I} id.",
        ),
        lambda q: (
            f"SELECT i.id, i.{q('date')}, e.{q('order')}, st.name, i.amount "
            f"FROM {I} i "
            f"INNER JOIN {E} e ON e.id = i.{E}_id "
            f"LEFT JOIN {ST} st ON st.id = e.{ST}_id "
            f"WHERE i.status <> 'Closed' "
            f"ORDER BY i.id"
        ),
        o_j09,
    )

    # 10. j10: 4-table join (event -> asset -> site AND event -> staff) with repeated name/created_at
    def o_j10(data):
        smap = {r["id"]: r for r in data[S]}
        amap = {r["id"]: r for r in data[A]}
        stmap = {r["id"]: r for r in data[ST]}
        out = []
        for e in data[E]:
            stid = e[f"{ST}_id"]
            if stid is None:
                continue
            st = stmap[stid]
            if st["team-code"] == team:
                a = amap[e[f"{A}_id"]]
                s = smap[a[f"{S}_id"]]
                out.append((e["id"], s["name"], a["name"], st["name"], e["created_at"]))
        out.sort(key=lambda r: (r[4], r[0]))
        return out

    add(
        "j10_4tab_event_asset_site_staff", "joins_wide", "hard",
        (
            f"For {E} records assigned to {ST} on team-code '{team}', show {E} id, the {A}'s {S} name, {A} name, {ST} name, and {E} created_at. Order by {E} created_at then {E} id.",
            f"Return {E} id, {S} name (of the {A}), {A} name, {ST} name, and {E} created_at for every {E} where the assigned {ST} has team-code '{team}'. Sort by {E} created_at, then {E} id.",
        ),
        lambda q: (
            f"SELECT e.id, s.name, a.name, st.name, e.created_at "
            f"FROM {E} e "
            f"INNER JOIN {A} a ON a.id = e.{A}_id "
            f"INNER JOIN {S} s ON s.id = a.{S}_id "
            f"INNER JOIN {ST} st ON st.id = e.{ST}_id "
            f"WHERE st.{q('team-code')} = '{team}' "
            f"ORDER BY e.created_at, e.id"
        ),
        o_j10,
    )

    # 11. j11: 2-table join (asset -> site) with reserved "index", capacity (%), target (%)
    def o_j11(data):
        smap = {r["id"]: r for r in data[S]}
        out = []
        for a in data[A]:
            s = smap[a[f"{S}_id"]]
            if a["index"] <= idx_cut and s["capacity (%)"] is not None:
                out.append((a["id"], a["name"], s["name"], s["capacity (%)"], a["target (%)"], a["index"]))
        out.sort(key=lambda r: (r[5], r[0]))
        return [r[:5] for r in out]

    add(
        "j11_2tab_asset_site_reserved", "joins_wide", "medium",
        (
            f"List {A} id, {A} name, {S} name, {S} capacity (%), and {A} target (%) for {A} items with index at most {idx_cut} at {S} sites that have a non-NULL capacity (%). Sort by {A} index, then {A} id.",
            f"For {A} rows where index <= {idx_cut} and the parent {S} has non-NULL capacity (%), return {A} id, {A} name, {S} name, {S} capacity (%), and {A} target (%). Order by {A} index, {A} id.",
        ),
        lambda q: (
            f"SELECT a.id, a.name, s.name, s.{q('capacity (%)')}, a.{q('target (%)')} "
            f"FROM {A} a INNER JOIN {S} s ON s.id = a.{S}_id "
            f"WHERE a.{q('index')} <= {idx_cut} AND s.{q('capacity (%)')} IS NOT NULL "
            f"ORDER BY a.{q('index')}, a.id"
        ),
        o_j11,
    )

    # 12. j12: 4-table join (site -> asset -> event -> issue) with resolution (min), index, date
    def o_j12(data):
        smap = {r["id"]: r for r in data[S]}
        amap = {r["id"]: r for r in data[A]}
        emap = {r["id"]: r for r in data[E]}
        out = []
        for iss in data[I]:
            if iss["resolution (min)"] is not None and iss["resolution (min)"] <= res_cut:
                e = emap[iss[f"{E}_id"]]
                a = amap[e[f"{A}_id"]]
                s = smap[a[f"{S}_id"]]
                if s["status"] == "Active":
                    out.append((s["name"], a["index"], e["date"], iss["type"], iss["resolution (min)"], iss["id"]))
        out.sort(key=lambda r: (r[4], r[5]))
        return [r[:5] for r in out]

    add(
        "j12_4tab_site_asset_event_issue", "joins_wide", "hard",
        (
            f"For {I} records at Active {S} sites resolved in at most {res_cut} minutes, return {S} name, {A} index, {E} date, {I} type, and resolution (min). Sort by resolution (min) ascending, then {I} id.",
            f"Show {S} name, {A} index, {E} date, {I} type, and {I} resolution (min) for {I} rows with resolution (min) <= {res_cut} belonging to Active {S} locations. Order by resolution (min), then {I} id.",
        ),
        lambda q: (
            f"SELECT s.name, a.{q('index')}, e.{q('date')}, i.type, i.{q('resolution (min)')} "
            f"FROM {I} i "
            f"INNER JOIN {E} e ON e.id = i.{E}_id "
            f"INNER JOIN {A} a ON a.id = e.{A}_id "
            f"INNER JOIN {S} s ON s.id = a.{S}_id "
            f"WHERE s.status = 'Active' AND i.{q('resolution (min)')} <= {res_cut} "
            f"ORDER BY i.{q('resolution (min)')}, i.id"
        ),
        o_j12,
    )

    # =========================================================================
    # CATEGORY 2: group_agg (10 templates -> 320 train, 40 val)
    # =========================================================================

    # 13. g01: Zero-match LEFT JOIN count with predicate in ON clause
    def o_g01(data):
        counts: Counter[int] = Counter()
        for a in data[A]:
            if a["type"] == atype:
                counts[a[f"{S}_id"]] += 1
        out = [(s["name"], counts[s["id"]]) for s in data[S]]
        out.sort(key=lambda r: r[0])
        return out

    add(
        "g01_left_zero_asset_count", "group_agg", "medium",
        (
            f"For every {S}, return its {S} name and the number of {A} units of type '{atype}'. Include {S} locations with zero matches and sort by {S} name.",
            f"List every {S} name and the count of '{atype}' {A} records it owns (0 when none match). Order alphabetically by {S} name.",
        ),
        lambda q: (
            f"SELECT s.name, COUNT(a.id) "
            f"FROM {S} s LEFT JOIN {A} a ON a.{S}_id = s.id AND a.type = '{atype}' "
            f"GROUP BY s.id, s.name ORDER BY s.name"
        ),
        o_g01,
    )

    # 14. g02: Zero-match LEFT JOIN count + COALESCE(SUM(...), 0) across 3 tables
    def o_g02(data):
        amap = {r["id"]: r for r in data[A]}
        cnt: Counter[int] = Counter()
        tot: Counter[int] = Counter()
        for e in data[E]:
            sid = amap[e[f"{A}_id"]][f"{S}_id"]
            cnt[sid] += 1
            tot[sid] += e[good_raw]
        out = [(s["name"], cnt[s["id"]], tot[s["id"]]) for s in data[S]]
        out.sort(key=lambda r: r[0])
        return out

    add(
        "g02_left_zero_event_sum", "group_agg", "medium",
        (
            f"For every {S}, return {S} name, total number of {E} logs, and total {good_raw} (use 0 when a {S} has no logs). Sort by {S} name.",
            f"Return every {S} name, its count of {E} entries, and summed {good_raw} defaulting to 0 for sites without activity. Order by {S} name.",
        ),
        lambda q: (
            f"SELECT s.name, COUNT(e.id), COALESCE(SUM(e.{q(good_raw)}), 0) "
            f"FROM {S} s "
            f"LEFT JOIN {A} a ON a.{S}_id = s.id "
            f"LEFT JOIN {E} e ON e.{A}_id = a.id "
            f"GROUP BY s.id, s.name ORDER BY s.name"
        ),
        o_g02,
    )

    # 15. g03: COUNT(DISTINCT ...) across 4 tables with zero-match orgs preserved or active orgs
    def o_g03(data):
        smap = {r["id"]: r for r in data[S]}
        amap = {r["id"]: r for r in data[A]}
        seen: dict[int, set[int]] = defaultdict(set)
        for e in data[E]:
            if e["status"] == "Completed":
                a = amap[e[f"{A}_id"]]
                s = smap[a[f"{S}_id"]]
                seen[s[f"{O}_id"]].add(a["id"])
        out = [(o["name"], len(seen[o["id"]])) for o in data[O]]
        out.sort(key=lambda r: r[0])
        return out

    add(
        "g03_count_distinct_assets_per_org", "group_agg", "hard",
        (
            f"For every {O}, return {O} name and the number of distinct {A} units that have at least one Completed {E}. Include {O} organizations with 0 and sort by {O} name.",
            f"Show each {O} name and COUNT(DISTINCT {A}) with Completed {E} records (0 if none), ordered by {O} name.",
        ),
        lambda q: (
            f"SELECT o.name, COUNT(DISTINCT CASE WHEN e.status = 'Completed' THEN a.id END) "
            f"FROM {O} o "
            f"LEFT JOIN {S} s ON s.{O}_id = o.id "
            f"LEFT JOIN {A} a ON a.{S}_id = s.id "
            f"LEFT JOIN {E} e ON e.{A}_id = a.id "
            f"GROUP BY o.id, o.name ORDER BY o.name"
        ),
        o_g03,
    )

    # 16. g04: COUNT(DISTINCT staff_id) + HAVING COUNT(e.id) >= 2
    def o_g04(data):
        smap = {r["id"]: r for r in data[S]}
        amap = {r["id"]: r for r in data[A]}
        by_s: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for e in data[E]:
            sid = amap[e[f"{A}_id"]][f"{S}_id"]
            by_s[sid].append(e)
        out = []
        for sid, evs in by_s.items():
            if len(evs) >= 2:
                distinct_st = len({e[f"{ST}_id"] for e in evs if e[f"{ST}_id"] is not None})
                out.append((smap[sid]["name"], distinct_st, len(evs)))
        out.sort(key=lambda r: r[0])
        return out

    add(
        "g04_count_distinct_staff_per_site", "group_agg", "medium",
        (
            f"For each {S} with at least 2 {E} logs, return {S} name, the number of distinct non-NULL {ST} members assigned to those logs, and the total log count. Sort by {S} name.",
            f"List {S} name, count of distinct assigned {ST} ids, and total {E} count for {S} sites having at least 2 {E} rows. Order by {S} name.",
        ),
        lambda q: (
            f"SELECT s.name, COUNT(DISTINCT e.{ST}_id), COUNT(e.id) "
            f"FROM {E} e "
            f"INNER JOIN {A} a ON a.id = e.{A}_id "
            f"INNER JOIN {S} s ON s.id = a.{S}_id "
            f"GROUP BY s.id, s.name HAVING COUNT(e.id) >= 2 ORDER BY s.name"
        ),
        o_g04,
    )

    # 17. g05: GROUP BY + multi-condition HAVING
    def o_g05(data):
        amap = {r["id"]: r for r in data[A]}
        by_a: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for e in data[E]:
            by_a[e[f"{A}_id"]].append(e)
        out = []
        for aid, evs in by_a.items():
            tot = sum(e[total_raw] for e in evs)
            if len(evs) >= 2 and tot > total_cut:
                out.append((amap[aid]["name"], len(evs), tot))
        out.sort(key=lambda r: (-r[2], r[0]))
        return out

    add(
        "g05_having_multi_metric", "group_agg", "medium",
        (
            f"For each {A} with at least 2 {E} logs and summed {total_raw} strictly greater than {total_cut}, return {A} name, log count, and summed {total_raw}. Sort by summed {total_raw} descending, then {A} name.",
            f"Show {A} name, count of {E} records, and total {total_raw} for {A} units having COUNT >= 2 and SUM({total_raw}) > {total_cut}. Order by total {total_raw} DESC, {A} name ASC.",
        ),
        lambda q: (
            f"SELECT a.name, COUNT(e.id), SUM(e.{q(total_raw)}) "
            f"FROM {E} e INNER JOIN {A} a ON a.id = e.{A}_id "
            f"GROUP BY a.id, a.name "
            f"HAVING COUNT(e.id) >= 2 AND SUM(e.{q(total_raw)}) > {total_cut} "
            f"ORDER BY SUM(e.{q(total_raw)}) DESC, a.name"
        ),
        o_g05,
    )

    # 18. g06: Conditional aggregation pivot (Completed vs Flagged counts per site)
    def o_g06(data):
        smap = {r["id"]: r for r in data[S]}
        amap = {r["id"]: r for r in data[A]}
        comp: Counter[int] = Counter()
        flag: Counter[int] = Counter()
        present: set[int] = set()
        for e in data[E]:
            sid = amap[e[f"{A}_id"]][f"{S}_id"]
            present.add(sid)
            if e["status"] == "Completed":
                comp[sid] += 1
            elif e["status"] == "Flagged":
                flag[sid] += 1
        out = [(smap[sid]["name"], comp[sid], flag[sid]) for sid in present]
        out.sort(key=lambda r: r[0])
        return out

    add(
        "g06_cond_agg_status_pivot", "group_agg", "medium",
        (
            f"For each {S} that has {E} logs, return {S} name, the count of Completed logs, and the count of Flagged logs (use 0 when none match). Sort by {S} name.",
            f"Pivot {E} statuses by {S}: for every {S} with logs, output {S} name, number of Completed rows, and number of Flagged rows. Order by {S} name.",
        ),
        lambda q: (
            f"SELECT s.name, "
            f"SUM(CASE WHEN e.status = 'Completed' THEN 1 ELSE 0 END), "
            f"SUM(CASE WHEN e.status = 'Flagged' THEN 1 ELSE 0 END) "
            f"FROM {E} e "
            f"INNER JOIN {A} a ON a.id = e.{A}_id "
            f"INNER JOIN {S} s ON s.id = a.{S}_id "
            f"GROUP BY s.id, s.name ORDER BY s.name"
        ),
        o_g06,
    )

    # 19. g07: Conditional aggregation on pass (%) buckets by team-code
    def o_g07(data):
        stmap = {r["id"]: r for r in data[ST]}
        hi: Counter[str] = Counter()
        lo: Counter[str] = Counter()
        teams_seen: set[str] = set()
        for e in data[E]:
            stid = e[f"{ST}_id"]
            if stid is None:
                continue
            tc = stmap[stid]["team-code"]
            teams_seen.add(tc)
            if e["pass (%)"] is not None:
                if e["pass (%)"] >= 80.0:
                    hi[tc] += 1
                else:
                    lo[tc] += 1
        out = [(tc, hi[tc], lo[tc]) for tc in sorted(teams_seen)]
        return out

    add(
        "g07_cond_agg_pass_buckets", "group_agg", "medium",
        (
            f"By {ST} team-code across assigned {E} logs, return team-code, count of logs with pass (%) at least 80, and count of logs with pass (%) strictly below 80 (excluding NULL pass (%) from both counts). Sort by team-code.",
            f"For each {ST} team-code with assigned {E} records, show team-code, number of logs with pass (%) >= 80, and number of logs with pass (%) < 80. Order by team-code.",
        ),
        lambda q: (
            f"SELECT st.{q('team-code')}, "
            f"SUM(CASE WHEN e.{q('pass (%)')} >= 80 THEN 1 ELSE 0 END), "
            f"SUM(CASE WHEN e.{q('pass (%)')} < 80 THEN 1 ELSE 0 END) "
            f"FROM {E} e INNER JOIN {ST} st ON st.id = e.{ST}_id "
            f"GROUP BY st.{q('team-code')} ORDER BY st.{q('team-code')}"
        ),
        o_g07,
    )

    # 20. g08: 4-table LEFT JOIN zero-match count of high-severity issues per site
    def o_g08(data):
        amap = {r["id"]: r for r in data[A]}
        emap = {r["id"]: r for r in data[E]}
        cnt: Counter[int] = Counter()
        for iss in data[I]:
            if iss["severity (1-5)"] >= 4:
                sid = amap[emap[iss[f"{E}_id"]][f"{A}_id"]][f"{S}_id"]
                cnt[sid] += 1
        out = [(s["name"], cnt[s["id"]]) for s in data[S]]
        out.sort(key=lambda r: r[0])
        return out

    add(
        "g08_left_zero_high_sev_issues", "group_agg", "hard",
        (
            f"For every {S}, return {S} name and the number of {I} records with severity (1-5) at least 4, including {S} locations with 0. Sort by {S} name.",
            f"List all {S} names with their count of severity >= 4 {I} records (0 when none exist), ordered by {S} name.",
        ),
        lambda q: (
            f"SELECT s.name, COUNT(i.id) "
            f"FROM {S} s "
            f"LEFT JOIN {A} a ON a.{S}_id = s.id "
            f"LEFT JOIN {E} e ON e.{A}_id = a.id "
            f"LEFT JOIN {I} i ON i.{E}_id = e.id AND i.{q('severity (1-5)')} >= 4 "
            f"GROUP BY s.id, s.name ORDER BY s.name"
        ),
        o_g08,
    )

    # 21. g09: GROUP BY reserved "group" & hyphenated "region-code" + COUNT(DISTINCT) + HAVING
    def o_g09(data):
        omap = {r["id"]: r for r in data[O]}
        smap = {r["id"]: r for r in data[S]}
        amap = {r["id"]: r for r in data[A]}
        buckets: dict[tuple[str, str], list[tuple[int, int]]] = defaultdict(list)
        for e in data[E]:
            a = amap[e[f"{A}_id"]]
            s = smap[a[f"{S}_id"]]
            o = omap[s[f"{O}_id"]]
            buckets[(o["group"], o["region-code"])].append((s["id"], e[good_raw]))
        out = []
        for (grp, reg), items in buckets.items():
            if len(items) >= 3:
                out.append((grp, reg, len({sid for sid, _ in items}), sum(g for _, g in items)))
        out.sort(key=lambda r: (r[0], r[1]))
        return out

    add(
        "g09_group_reserved_having", "group_agg", "hard",
        (
            f"Group {E} logs by {O} group and {O} region-code, keeping pairs with at least 3 logs. Return {O} group, {O} region-code, distinct {S} count, and total {good_raw}. Sort by {O} group, then {O} region-code.",
            f"For each ({O} group, {O} region-code) pair having at least 3 {E} rows, show {O} group, {O} region-code, count of distinct {S} ids, and summed {good_raw}. Order by {O} group, {O} region-code.",
        ),
        lambda q: (
            f"SELECT o.{q('group')}, o.{q('region-code')}, COUNT(DISTINCT s.id), SUM(e.{q(good_raw)}) "
            f"FROM {E} e "
            f"INNER JOIN {A} a ON a.id = e.{A}_id "
            f"INNER JOIN {S} s ON s.id = a.{S}_id "
            f"INNER JOIN {O} o ON o.id = s.{O}_id "
            f"GROUP BY o.{q('group')}, o.{q('region-code')} "
            f"HAVING COUNT(e.id) >= 3 "
            f"ORDER BY o.{q('group')}, o.{q('region-code')}"
        ),
        o_g09,
    )

    # 22. g10: Conditional sum of issue amount with COALESCE inside CASE by asset type
    def o_g10(data):
        amap = {r["id"]: r for r in data[A]}
        emap = {r["id"]: r for r in data[E]}
        cnt: Counter[str] = Counter()
        open_amt: defaultdict[str, float] = defaultdict(float)
        for iss in data[I]:
            at = amap[emap[iss[f"{E}_id"]][f"{A}_id"]]["type"]
            cnt[at] += 1
            if iss["status"] == "Open" and iss["amount"] is not None:
                open_amt[at] += iss["amount"]
        return [(at, cnt[at], open_amt[at]) for at in sorted(cnt)]

    add(
        "g10_cond_sum_issue_amount", "group_agg", "medium",
        (
            f"By {A} type across all {I} records, return {A} type, total {I} count, and total {I} amount for Open {I} rows (treating NULL amounts as 0.0). Sort by {A} type.",
            f"For each {A} type that has {I} records, list {A} type, number of {I} entries, and summed {I} amount where {I} status is 'Open' (0.0 when none or NULL). Order by {A} type.",
        ),
        lambda q: (
            f"SELECT a.type, COUNT(i.id), "
            f"SUM(CASE WHEN i.status = 'Open' THEN COALESCE(i.amount, 0.0) ELSE 0.0 END) "
            f"FROM {I} i "
            f"INNER JOIN {E} e ON e.id = i.{E}_id "
            f"INNER JOIN {A} a ON a.id = e.{A}_id "
            f"GROUP BY a.type ORDER BY a.type"
        ),
        o_g10,
    )

    # =========================================================================
    # CATEGORY 3: sqlite_dates_math_nulls (8 templates -> 256 train, 32 val)
    # =========================================================================

    # 23. d01: strftime('%Y', ...) yearly aggregation
    def o_d01(data):
        by_y: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for e in data[E]:
            by_y[e["date"][:4]].append(e)
        return [(y, len(evs), sum(e[good_raw] for e in evs)) for y, evs in sorted(by_y.items())]

    add(
        "d01_strftime_year_agg", "sqlite_dates_math_nulls", "medium",
        (
            f"Using SQLite date extraction on {E} date, return the 4-digit year, number of {E} logs, and total {good_raw} for each year. Sort by year ascending.",
            f"Group {E} records by 4-digit year extracted from {E} date; output year, log count, and summed {good_raw}, ordered by year.",
        ),
        lambda q: (
            f"SELECT strftime('%Y', e.{q('date')}), COUNT(e.id), SUM(e.{q(good_raw)}) "
            f"FROM {E} e "
            f"GROUP BY strftime('%Y', e.{q('date')}) "
            f"ORDER BY strftime('%Y', e.{q('date')})"
        ),
        o_d01,
    )

    # 24. d02: strftime('%Y-%m', ...) with date range filter + AVG(CAST(... AS REAL))
    def o_d02(data):
        by_ym: dict[str, list[int]] = defaultdict(list)
        for e in data[E]:
            if "2024-01-01" <= e["date"] < "2025-07-01":
                by_ym[e["date"][:7]].append(e[good_raw])
        return [(ym, len(vals), sum(vals) / len(vals)) for ym, vals in sorted(by_ym.items())]

    add(
        "d02_strftime_ym_range_cast", "sqlite_dates_math_nulls", "medium",
        (
            f"For {E} logs dated from '2024-01-01' (inclusive) through '2025-06-30' (inclusive), return year-month ('YYYY-MM'), log count, and floating-point average {good_raw}. Sort by year-month.",
            f"Using SQLite year-month formatting, list each YYYY-MM between 2024-01-01 and 2025-07-01 (exclusive), its {E} count, and mean {good_raw} as a real number. Order by year-month.",
        ),
        lambda q: (
            f"SELECT strftime('%Y-%m', e.{q('date')}), COUNT(e.id), AVG(CAST(e.{q(good_raw)} AS REAL)) "
            f"FROM {E} e "
            f"WHERE e.{q('date')} >= '2024-01-01' AND e.{q('date')} < '2025-07-01' "
            f"GROUP BY strftime('%Y-%m', e.{q('date')}) "
            f"ORDER BY strftime('%Y-%m', e.{q('date')})"
        ),
        o_d02,
    )

    # 25. d03: substr(date, 1, 4) + floating-point ratio with NULLIF
    def o_d03(data):
        smap = {r["id"]: r for r in data[S]}
        amap = {r["id"]: r for r in data[A]}
        buckets: dict[tuple[str, str], list[tuple[int, int]]] = defaultdict(list)
        for e in data[E]:
            yr = e["date"][:4]
            if yr in ("2024", "2025"):
                sname = smap[amap[e[f"{A}_id"]][f"{S}_id"]]["name"]
                buckets[(sname, yr)].append((e[good_raw], e[total_raw]))
        out = []
        for (sname, yr), pairs in sorted(buckets.items()):
            sg = sum(g for g, _ in pairs)
            st = sum(t for _, t in pairs)
            ratio = (1.0 * sg / st) if st != 0 else None
            out.append((sname, yr, ratio))
        return out

    add(
        "d03_substr_year_ratio_nullif", "sqlite_dates_math_nulls", "hard",
        (
            f"For {E} logs in 2024 or 2025, return {S} name, 4-digit year (via substr), and the decimal ratio of summed {good_raw} divided by summed {total_raw} (NULL if denominator is 0). Sort by {S} name, then year.",
            f"Per {S} and year (2024 and 2025 only), compute the floating-point ratio SUM({good_raw}) / SUM({total_raw}) returning NULL on zero base. Output {S} name, year, and ratio ordered by {S} name, year.",
        ),
        lambda q: (
            f"SELECT s.name, substr(e.{q('date')}, 1, 4), "
            f"1.0 * SUM(e.{q(good_raw)}) / NULLIF(SUM(e.{q(total_raw)}), 0) "
            f"FROM {E} e "
            f"INNER JOIN {A} a ON a.id = e.{A}_id "
            f"INNER JOIN {S} s ON s.id = a.{S}_id "
            f"WHERE substr(e.{q('date')}, 1, 4) IN ('2024', '2025') "
            f"GROUP BY s.id, s.name, substr(e.{q('date')}, 1, 4) "
            f"ORDER BY s.name, substr(e.{q('date')}, 1, 4)"
        ),
        o_d03,
    )

    # 26. d04: Per-event floating-point ratio with NULLIF(b, 0) in a region
    def o_d04(data):
        omap = {r["id"]: r for r in data[O]}
        smap = {r["id"]: r for r in data[S]}
        amap = {r["id"]: r for r in data[A]}
        out = []
        for e in data[E]:
            a = amap[e[f"{A}_id"]]
            o = omap[smap[a[f"{S}_id"]][f"{O}_id"]]
            if o["region-code"] == region:
                ratio = (1.0 * e[good_raw] / e[total_raw]) if e[total_raw] != 0 else None
                out.append((e["id"], a["name"], ratio))
        out.sort(key=lambda r: r[0])
        return out

    add(
        "d04_event_ratio_nullif", "sqlite_dates_math_nulls", "medium",
        (
            f"For every {E} in the '{region}' region, return {E} id, {A} name, and the unrounded decimal ratio of {good_raw} divided by {total_raw} (NULL when {total_raw} is 0). Order by {E} id.",
            f"Show {E} id, {A} name, and floating-point {good_raw} / {total_raw} (NULL for zero denominator) for all '{region}' region {E} records. Sort by {E} id.",
        ),
        lambda q: (
            f"SELECT e.id, a.name, 1.0 * e.{q(good_raw)} / NULLIF(e.{q(total_raw)}, 0) "
            f"FROM {E} e "
            f"INNER JOIN {A} a ON a.id = e.{A}_id "
            f"INNER JOIN {S} s ON s.id = a.{S}_id "
            f"INNER JOIN {O} o ON o.id = s.{O}_id "
            f"WHERE o.{q('region-code')} = '{region}' "
            f"ORDER BY e.id"
        ),
        o_d04,
    )

    # 27. d05: CAST(... AS REAL) unrounded percentage compared to target (%)
    def o_d05(data):
        amap = {r["id"]: r for r in data[A]}
        out = []
        for e in data[E]:
            if e[total_raw] > 0:
                a = amap[e[f"{A}_id"]]
                pct = 100.0 * float(e[good_raw]) / e[total_raw]
                if pct < a["target (%)"]:
                    out.append((e["id"], a["name"], a["target (%)"], pct))
        out.sort(key=lambda r: r[0])
        return out

    add(
        "d05_cast_real_below_target", "sqlite_dates_math_nulls", "hard",
        (
            f"Find {E} records with positive {total_raw} whose unrounded percentage (100.0 * {good_raw} / {total_raw}) is strictly below the {A}'s target (%). Return {E} id, {A} name, {A} target (%), and the unrounded percentage. Sort by {E} id.",
            f"List {E} id, {A} name, {A} target (%), and unrounded 100.0 * CAST({good_raw} AS REAL) / {total_raw} for {E} rows where {total_raw} > 0 and that percentage is below target (%). Order by {E} id.",
        ),
        lambda q: (
            f"SELECT e.id, a.name, a.{q('target (%)')}, 100.0 * CAST(e.{q(good_raw)} AS REAL) / e.{q(total_raw)} "
            f"FROM {E} e INNER JOIN {A} a ON a.id = e.{A}_id "
            f"WHERE e.{q(total_raw)} > 0 "
            f"AND 100.0 * CAST(e.{q(good_raw)} AS REAL) / e.{q(total_raw)} < a.{q('target (%)')} "
            f"ORDER BY e.id"
        ),
        o_d05,
    )

    # 28. d06: strftime('%Y', ...) = '2024' + COALESCE for text and numeric NULLs
    def o_d06(data):
        amap = {r["id"]: r for r in data[A]}
        out = []
        for e in data[E]:
            if e["date"][:4] == "2024":
                out.append((
                    e["id"],
                    amap[e[f"{A}_id"]]["name"],
                    e["review note"] if e["review note"] is not None else "None",
                    e["amount"] if e["amount"] is not None else 0.0,
                ))
        out.sort(key=lambda r: r[0])
        return out

    add(
        "d06_coalesce_2024_nulls", "sqlite_dates_math_nulls", "medium",
        (
            f"For all {E} logs in 2024, return {E} id, {A} name, review note (substituting 'None' when NULL), and {E} amount (substituting 0.0 when NULL). Order by {E} id.",
            f"List {E} id, {A} name, COALESCE(review note, 'None'), and COALESCE({E} amount, 0.0) for 2024 {E} entries. Sort by {E} id.",
        ),
        lambda q: (
            f"SELECT e.id, a.name, COALESCE(e.{q('review note')}, 'None'), COALESCE(e.amount, 0.0) "
            f"FROM {E} e INNER JOIN {A} a ON a.id = e.{A}_id "
            f"WHERE strftime('%Y', e.{q('date')}) = '2024' "
            f"ORDER BY e.id"
        ),
        o_d06,
    )

    # 29. d07: IS NOT NULL + date BETWEEN + AVG(CAST(... AS REAL))
    def o_d07(data):
        amap = {r["id"]: r for r in data[A]}
        emap = {r["id"]: r for r in data[E]}
        by_t: dict[str, list[int]] = defaultdict(list)
        for iss in data[I]:
            if iss["resolution (min)"] is not None and "2024-01-01" <= iss["date"] <= "2025-12-31":
                at = amap[emap[iss[f"{E}_id"]][f"{A}_id"]]["type"]
                by_t[at].append(iss["resolution (min)"])
        return [(at, len(vals), sum(vals) / len(vals)) for at, vals in sorted(by_t.items())]

    add(
        "d07_is_not_null_resolution_avg", "sqlite_dates_math_nulls", "medium",
        (
            f"For resolved {I} records (resolution (min) IS NOT NULL) with {I} date between '2024-01-01' and '2025-12-31', return {A} type, resolved {I} count, and floating-point average resolution (min). Sort by {A} type.",
            f"Group resolved {I} rows dated '2024-01-01' through '2025-12-31' by {A} type, returning {A} type, count, and average resolution (min) as REAL. Order by {A} type.",
        ),
        lambda q: (
            f"SELECT a.type, COUNT(i.id), AVG(CAST(i.{q('resolution (min)')} AS REAL)) "
            f"FROM {I} i "
            f"INNER JOIN {E} e ON e.id = i.{E}_id "
            f"INNER JOIN {A} a ON a.id = e.{A}_id "
            f"WHERE i.{q('resolution (min)')} IS NOT NULL "
            f"AND i.{q('date')} BETWEEN '2024-01-01' AND '2025-12-31' "
            f"GROUP BY a.type ORDER BY a.type"
        ),
        o_d07,
    )

    # 30. d08: IS NOT NULL on reserved "value" + weighted percentage with NULLIF
    def o_d08(data):
        smap = {r["id"]: r for r in data[S]}
        amap = {r["id"]: r for r in data[A]}
        by_s: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for e in data[E]:
            if e["value"] is not None:
                sname = smap[amap[e[f"{A}_id"]][f"{S}_id"]]["name"]
                by_s[sname].append(e)
        out = []
        for sname, evs in sorted(by_s.items()):
            sg = sum(e[good_raw] for e in evs)
            st = sum(e[total_raw] for e in evs)
            wpct = (100.0 * sg / st) if st != 0 else None
            avg_v = sum(e["value"] for e in evs) / len(evs)
            out.append((sname, wpct, avg_v))
        return out

    add(
        "d08_weighted_pct_and_null_value", "sqlite_dates_math_nulls", "hard",
        (
            f"Considering only {E} logs where value is not NULL, return for each {S} its {S} name, weighted percentage 100.0 * SUM({good_raw}) / SUM({total_raw}) (NULL if zero denominator), and average {E} value. Sort by {S} name.",
            f"Filter {E} to non-NULL value, then per {S} output {S} name, overall percentage of {good_raw} over {total_raw} (NULL on zero base), and mean {E} value. Order by {S} name.",
        ),
        lambda q: (
            f"SELECT s.name, 100.0 * SUM(e.{q(good_raw)}) / NULLIF(SUM(e.{q(total_raw)}), 0), AVG(e.{q('value')}) "
            f"FROM {E} e "
            f"INNER JOIN {A} a ON a.id = e.{A}_id "
            f"INNER JOIN {S} s ON s.id = a.{S}_id "
            f"WHERE e.{q('value')} IS NOT NULL "
            f"GROUP BY s.id, s.name ORDER BY s.name"
        ),
        o_d08,
    )

    # =========================================================================
    # CATEGORY 4: cte_window_subquery (6 templates -> 192 train, 24 val)
    # =========================================================================

    # 31. w01: CTE + Top-K with deterministic tie-breaking
    def o_w01(data):
        smap = {r["id"]: r for r in data[S]}
        amap = {r["id"]: r for r in data[A]}
        totals: Counter[int] = Counter()
        for e in data[E]:
            totals[e[f"{A}_id"]] += e[good_raw]
        rows = [(amap[aid]["name"], smap[amap[aid][f"{S}_id"]]["name"], tot) for aid, tot in totals.items()]
        rows.sort(key=lambda r: (-r[2], r[0]))
        return rows[:5]

    add(
        "w01_cte_topk_assets", "cte_window_subquery", "hard",
        (
            f"Using a CTE, find the top 5 {A} units by summed {good_raw}. Return {A} name, {S} name, and total {good_raw}, ordered by total descending then {A} name ascending.",
            f"Write a CTE aggregating total {good_raw} per {A}, and return the top 5 rows with {A} name, {S} name, and total {good_raw}. Break ties by {A} name ascending.",
        ),
        lambda q: (
            f"WITH asset_totals AS ("
            f"SELECT a.id AS asset_id, a.name AS asset_name, s.name AS site_name, SUM(e.{q(good_raw)}) AS total_good "
            f"FROM {E} e "
            f"INNER JOIN {A} a ON a.id = e.{A}_id "
            f"INNER JOIN {S} s ON s.id = a.{S}_id "
            f"GROUP BY a.id, a.name, s.name"
            f") "
            f"SELECT asset_name, site_name, total_good "
            f"FROM asset_totals "
            f"ORDER BY total_good DESC, asset_name LIMIT 5"
        ),
        o_w01,
    )

    # 32. w02: CTE + ROW_NUMBER() latest log per asset with tie-breaking
    def o_w02(data):
        amap = {r["id"]: r for r in data[A]}
        by_a: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for e in data[E]:
            by_a[e[f"{A}_id"]].append(e)
        out = []
        for aid, evs in by_a.items():
            best = max(evs, key=lambda e: (e["date"], e["id"]))
            out.append((amap[aid]["name"], best["date"], best[good_raw]))
        out.sort(key=lambda r: r[0])
        return out

    add(
        "w02_window_row_number_latest", "cte_window_subquery", "hard",
        (
            f"For each logged {A}, use ROW_NUMBER() in a CTE to return {A} name, its most recent {E} date, and {good_raw} from that log (highest {E} id breaks date ties). Sort by {A} name.",
            f"Return {A} name, latest {E} date, and {good_raw} from the latest {E} per {A} (tie-breaking by largest {E} id). Order alphabetically by {A} name.",
        ),
        lambda q: (
            f"WITH ranked AS ("
            f"SELECT a.name AS asset_name, e.{q('date')} AS ev_date, e.{q(good_raw)} AS good_val, "
            f"ROW_NUMBER() OVER (PARTITION BY e.{A}_id ORDER BY e.{q('date')} DESC, e.id DESC) AS rn "
            f"FROM {E} e INNER JOIN {A} a ON a.id = e.{A}_id"
            f") "
            f"SELECT asset_name, ev_date, good_val FROM ranked WHERE rn = 1 ORDER BY asset_name"
        ),
        o_w02,
    )

    # 33. w03: RANK() OVER (PARTITION BY region-code ORDER BY good DESC)
    def o_w03(data):
        omap = {r["id"]: r for r in data[O]}
        smap = {r["id"]: r for r in data[S]}
        amap = {r["id"]: r for r in data[A]}
        by_reg: dict[str, list[tuple[int, str, int]]] = defaultdict(list)
        for e in data[E]:
            reg = omap[smap[amap[e[f"{A}_id"]][f"{S}_id"]][f"{O}_id"]]["region-code"]
            by_reg[reg].append((e["id"], reg, e[good_raw]))
        out = []
        for reg, items in sorted(by_reg.items()):
            items.sort(key=lambda r: (-r[2], r[0]))
            prev_val = None
            rank = 0
            for pos, (eid, rcode, gval) in enumerate(items, start=1):
                if gval != prev_val:
                    rank = pos
                    prev_val = gval
                out.append((eid, rcode, gval, rank))
        out.sort(key=lambda r: (r[1], r[3], r[0]))
        return out

    add(
        "w03_window_rank_region", "cte_window_subquery", "hard",
        (
            f"Rank every {E} within its {O} region-code by {good_raw} descending (ties share rank with gaps using RANK()). Return {E} id, {O} region-code, {good_raw}, and rank. Sort by region-code, rank, then {E} id.",
            f"Compute RANK() of each {E} partitioned by {O} region-code ordered by {good_raw} DESC. Output {E} id, region-code, {good_raw}, and rank ordered by region-code, rank, and {E} id.",
        ),
        lambda q: (
            f"SELECT e.id, o.{q('region-code')}, e.{q(good_raw)}, "
            f"RANK() OVER (PARTITION BY o.{q('region-code')} ORDER BY e.{q(good_raw)} DESC) AS rnk "
            f"FROM {E} e "
            f"INNER JOIN {A} a ON a.id = e.{A}_id "
            f"INNER JOIN {S} s ON s.id = a.{S}_id "
            f"INNER JOIN {O} o ON o.id = s.{O}_id "
            f"ORDER BY o.{q('region-code')}, rnk, e.id"
        ),
        o_w03,
    )

    # 34. w04: Running SUM() OVER per asset ordered by date, id
    def o_w04(data):
        amap = {r["id"]: r for r in data[A]}
        by_a: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for e in data[E]:
            by_a[e[f"{A}_id"]].append(e)
        out = []
        for aid, evs in by_a.items():
            aname = amap[aid]["name"]
            evs_sorted = sorted(evs, key=lambda e: (e["date"], e["id"]))
            running = 0
            for e in evs_sorted:
                running += e[good_raw]
                out.append((e["id"], aname, e["date"], e[good_raw], running))
        out.sort(key=lambda r: (r[1], r[2], r[0]))
        return out

    add(
        "w04_window_running_sum", "cte_window_subquery", "hard",
        (
            f"For every {E}, compute the cumulative running total of {good_raw} per {A} ordered by {E} date then {E} id. Return {E} id, {A} name, {E} date, {good_raw}, and running total. Sort by {A} name, {E} date, {E} id.",
            f"Using SUM() OVER partitioned by {A}, list {E} id, {A} name, {E} date, {good_raw}, and cumulative {good_raw} in chronological ({E} date, {E} id) order. Sort by {A} name, {E} date, then {E} id.",
        ),
        lambda q: (
            f"SELECT e.id, a.name, e.{q('date')}, e.{q(good_raw)}, "
            f"SUM(e.{q(good_raw)}) OVER (PARTITION BY e.{A}_id ORDER BY e.{q('date')}, e.id ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) "
            f"FROM {E} e INNER JOIN {A} a ON a.id = e.{A}_id "
            f"ORDER BY a.name, e.{q('date')}, e.id"
        ),
        o_w04,
    )

    # 35. w05: Correlated subquery above per-asset mean
    def o_w05(data):
        amap = {r["id"]: r for r in data[A]}
        by_a: dict[int, list[int]] = defaultdict(list)
        for e in data[E]:
            by_a[e[f"{A}_id"]].append(e[good_raw])
        means = {aid: sum(vals) / len(vals) for aid, vals in by_a.items()}
        out = [
            (e["id"], amap[e[f"{A}_id"]]["name"], e[good_raw])
            for e in data[E]
            if e[good_raw] > means[e[f"{A}_id"]]
        ]
        out.sort(key=lambda r: r[0])
        return out

    add(
        "w05_correlated_above_asset_mean", "cte_window_subquery", "hard",
        (
            f"Using a correlated subquery, return {E} id, {A} name, and {good_raw} for logs whose {good_raw} is strictly greater than the average {good_raw} for the same {A}. Sort by {E} id.",
            f"List {E} id, {A} name, and {good_raw} wherever {good_raw} exceeds that {A}'s mean {good_raw}. Order by {E} id.",
        ),
        lambda q: (
            f"SELECT e.id, a.name, e.{q(good_raw)} "
            f"FROM {E} e INNER JOIN {A} a ON a.id = e.{A}_id "
            f"WHERE e.{q(good_raw)} > (SELECT AVG(x.{q(good_raw)}) FROM {E} x WHERE x.{A}_id = e.{A}_id) "
            f"ORDER BY e.id"
        ),
        o_w05,
    )

    # 36. w06: Correlated NOT EXISTS for assets with zero issues across all their events
    def o_w06(data):
        smap = {r["id"]: r for r in data[S]}
        emap = {r["id"]: r for r in data[E]}
        assets_with_issues = {emap[iss[f"{E}_id"]][f"{A}_id"] for iss in data[I]}
        out = [
            (a["name"], smap[a[f"{S}_id"]]["name"], a["target (%)"])
            for a in data[A]
            if a["id"] not in assets_with_issues
        ]
        out.sort(key=lambda r: r[0])
        return out

    add(
        "w06_not_exists_issue_free_assets", "cte_window_subquery", "hard",
        (
            f"List {A} name, {S} name, and {A} target (%) for all {A} units that have never had any {I} recorded on any of their {E} logs. Sort by {A} name.",
            f"Using NOT EXISTS, return {A} name, parent {S} name, and target (%) for {A} items with zero linked {I} records across {E}. Order by {A} name.",
        ),
        lambda q: (
            f"SELECT a.name, s.name, a.{q('target (%)')} "
            f"FROM {A} a INNER JOIN {S} s ON s.id = a.{S}_id "
            f"WHERE NOT EXISTS ("
            f"SELECT 1 FROM {E} e INNER JOIN {I} i ON i.{E}_id = e.id WHERE e.{A}_id = a.id"
            f") ORDER BY a.name"
        ),
        o_w06,
    )

    # =========================================================================
    # CATEGORY 5: distractor_heavy (4 templates -> 128 train, 16 val)
    # Always rendered with 8..12 tables including deceptive decoys!
    # =========================================================================

    # 37. x01: 5-table exact join path (org -> site -> asset -> event -> issue) ignoring 4-6 decoy tables
    def o_x01(data):
        omap = {r["id"]: r for r in data[O]}
        smap = {r["id"]: r for r in data[S]}
        amap = {r["id"]: r for r in data[A]}
        emap = {r["id"]: r for r in data[E]}
        out = []
        for iss in data[I]:
            if iss["status"] in ("Open", "Escalated"):
                e = emap[iss[f"{E}_id"]]
                a = amap[e[f"{A}_id"]]
                s = smap[a[f"{S}_id"]]
                o = omap[s[f"{O}_id"]]
                out.append((iss["id"], o["region-code"], s["name"], a["name"], e["date"], iss["severity (1-5)"]))
        out.sort(key=lambda r: (-r[5], r[0]))
        return out

    add(
        "x01_exact_path_5tab_live_issues", "distractor_heavy", "hard",
        (
            f"Using only live operational tables (ignoring archive, budget, audit, vendor, roster, and rule tables), trace Open or Escalated {I} records through {E}, {A}, {S}, and {O}. Return in exact order: {I} id, {O} region-code, {S} name, {A} name, {E} date, and {I} severity (1-5). Sort by severity descending, then {I} id.",
            f"For Open or Escalated {I} entries, follow the exact {I} -> {E} -> {A} -> {S} -> {O} join path and return exactly: {I} id, {O} region-code, {S} name, {A} name, {E} date, and {I} severity (1-5). Order by severity DESC, then {I} id.",
        ),
        lambda q: (
            f"SELECT i.id, o.{q('region-code')}, s.name, a.name, e.{q('date')}, i.{q('severity (1-5)')} "
            f"FROM {I} i "
            f"INNER JOIN {E} e ON e.id = i.{E}_id "
            f"INNER JOIN {A} a ON a.id = e.{A}_id "
            f"INNER JOIN {S} s ON s.id = a.{S}_id "
            f"INNER JOIN {O} o ON o.id = s.{O}_id "
            f"WHERE i.status IN ('Open', 'Escalated') "
            f"ORDER BY i.{q('severity (1-5)')} DESC, i.id"
        ),
        o_x01,
    )

    # 38. x02: Ignore decoy archive & alert tables; exact column order & weighted percentage
    def o_x02(data):
        omap = {r["id"]: r for r in data[O]}
        smap = {r["id"]: r for r in data[S]}
        amap = {r["id"]: r for r in data[A]}
        by_s: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for e in data[E]:
            if e["status"] == "Completed":
                by_s[amap[e[f"{A}_id"]][f"{S}_id"]].append(e)
        out = []
        for sid, evs in by_s.items():
            s = smap[sid]
            o = omap[s[f"{O}_id"]]
            sg = sum(e[good_raw] for e in evs)
            st = sum(e[total_raw] for e in evs)
            pct = (100.0 * sg / st) if st != 0 else None
            out.append((s["name"], o["group"], len(evs), pct))
        out.sort(key=lambda r: r[0])
        return out

    add(
        "x02_ignore_archive_site_ratio", "distractor_heavy", "hard",
        (
            f"From live {E} records (do not use {d.decoys[3]}) where {E} status is 'Completed', summarize by {S} and parent {O} group. Return in exact column order: {S} name, {O} group, Completed {E} count, and weighted percentage 100.0 * SUM({good_raw}) / SUM({total_raw}) (NULL if zero base). Sort by {S} name.",
            f"Using {E} (not {d.decoys[3]}), {A}, {S}, and {O}, filter to Completed {E} rows and return in exact order: {S} name, {O} group, log count, and 100.0 * SUM({good_raw}) / NULLIF(SUM({total_raw}), 0). Order by {S} name.",
        ),
        lambda q: (
            f"SELECT s.name, o.{q('group')}, COUNT(e.id), "
            f"100.0 * SUM(e.{q(good_raw)}) / NULLIF(SUM(e.{q(total_raw)}), 0) "
            f"FROM {E} e "
            f"INNER JOIN {A} a ON a.id = e.{A}_id "
            f"INNER JOIN {S} s ON s.id = a.{S}_id "
            f"INNER JOIN {O} o ON o.id = s.{O}_id "
            f"WHERE e.status = 'Completed' "
            f"GROUP BY s.id, s.name, o.{q('group')} "
            f"ORDER BY s.name"
        ),
        o_x02,
    )

    # 39. x03: Ignore decoy staff roster/schedule table; exact 2024 staff event amount summary
    def o_x03(data):
        stmap = {r["id"]: r for r in data[ST]}
        by_st: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for e in data[E]:
            stid = e[f"{ST}_id"]
            if stid is not None and e["date"][:4] == "2024":
                by_st[stid].append(e)
        out = []
        for stid, evs in by_st.items():
            st = stmap[stid]
            amt_sum = sum(e["amount"] for e in evs if e["amount"] is not None)
            out.append((st["team-code"], st["name"], len(evs), float(amt_sum)))
        out.sort(key=lambda r: (r[0], r[1]))
        return out

    add(
        "x03_ignore_roster_staff_2024", "distractor_heavy", "hard",
        (
            f"Using {E} and {ST} (not {d.decoys[4]}), summarize 2024 {E} records per assigned {ST}. Return in exact order: {ST} team-code, {ST} name, 2024 {E} count, and summed {E} amount (0.0 if all NULL). Sort by team-code, then {ST} name.",
            f"Ignore {d.decoys[4]} and join {E} directly to {ST} for year 2024. Output in exact order: {ST} team-code, {ST} name, count of 2024 {E} logs, and COALESCE(SUM({E} amount), 0.0). Order by team-code, then {ST} name.",
        ),
        lambda q: (
            f"SELECT st.{q('team-code')}, st.name, COUNT(e.id), COALESCE(SUM(e.amount), 0.0) "
            f"FROM {E} e INNER JOIN {ST} st ON st.id = e.{ST}_id "
            f"WHERE strftime('%Y', e.{q('date')}) = '2024' "
            f"GROUP BY st.id, st.{q('team-code')}, st.name "
            f"ORDER BY st.{q('team-code')}, st.name"
        ),
        o_x03,
    )

    # 40. x04: Distractor-heavy CTE top-5 sites by unresolved issue count & summed issue amount
    def o_x04(data):
        smap = {r["id"]: r for r in data[S]}
        amap = {r["id"]: r for r in data[A]}
        emap = {r["id"]: r for r in data[E]}
        by_s: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for iss in data[I]:
            if iss["resolution (min)"] is None:
                sid = amap[emap[iss[f"{E}_id"]][f"{A}_id"]][f"{S}_id"]
                by_s[sid].append(iss)
        out = []
        for sid, isss in by_s.items():
            s = smap[sid]
            amt_sum = sum(i["amount"] for i in isss if i["amount"] is not None)
            out.append((s["name"], s["status"], len(isss), float(amt_sum)))
        out.sort(key=lambda r: (-r[2], r[0]))
        return out[:5]

    add(
        "x04_distractor_cte_topk_unresolved", "distractor_heavy", "hard",
        (
            f"Ignoring budget, vendor, audit, archive, roster, and rule tables, use a CTE over {S}, {A}, {E}, and {I} to find the top 5 {S} locations by count of unresolved {I} records (resolution (min) IS NULL). Return in exact column order: {S} name, {S} status, unresolved count, and summed {I} amount (0.0 if NULL). Sort by unresolved count descending, then {S} name ascending.",
            f"With a CTE joining {I} -> {E} -> {A} -> {S} (excluding decoy tables), return the top 5 {S} sites by number of unresolved {I} rows (resolution (min) IS NULL). Exact columns: {S} name, {S} status, unresolved count, and COALESCE(SUM({I} amount), 0.0). Order by count DESC, {S} name ASC.",
        ),
        lambda q: (
            f"WITH open_by_site AS ("
            f"SELECT s.id AS site_id, s.name AS site_name, s.status AS site_status, "
            f"COUNT(i.id) AS unresolved_cnt, COALESCE(SUM(i.amount), 0.0) AS total_amt "
            f"FROM {I} i "
            f"INNER JOIN {E} e ON e.id = i.{E}_id "
            f"INNER JOIN {A} a ON a.id = e.{A}_id "
            f"INNER JOIN {S} s ON s.id = a.{S}_id "
            f"WHERE i.{q('resolution (min)')} IS NULL "
            f"GROUP BY s.id, s.name, s.status"
            f") "
            f"SELECT site_name, site_status, unresolved_cnt, total_amt "
            f"FROM open_by_site "
            f"ORDER BY unresolved_cnt DESC, site_name LIMIT 5"
        ),
        o_x04,
    )

    assert len(specs) == 40, f"Expected 40 templates, got {len(specs)}"
    return specs


def verify_and_build_domain_rows(
    d: Domain,
    domain_idx: int,
    split_name: str,
) -> list[dict[str, Any]]:
    """Build and strictly verify all 40 query examples for a single domain across 3 randomized DB populations."""
    # Pre-build 3 randomized database populations
    pops = [build_population_data(d, pop_id) for pop_id in range(3)]
    base_num_tables = d.base_tables
    heavy_num_tables = max(8, min(12, d.base_tables + (2 if d.base_tables < 10 else 0)))
    assert 6 <= base_num_tables <= 12
    assert 8 <= heavy_num_tables <= 12

    # Open 3 SQLite connections for base_num_tables and 3 for heavy_num_tables (reusing if equal)
    dbs_base = [create_sqlite_db(d, pops[p], base_num_tables) for p in range(3)]
    if heavy_num_tables == base_num_tables:
        dbs_heavy = dbs_base
    else:
        dbs_heavy = [create_sqlite_db(d, pops[p], heavy_num_tables) for p in range(3)]

    ddl_base = dbs_base[0][1]
    ddl_heavy = dbs_heavy[0][1]

    rows: list[dict[str, Any]] = []
    try:
        for q_idx, (tid, category, difficulty, question, sql, oracle) in enumerate(build_queries(d, domain_idx)):
            if MYSQL_FORBIDDEN_RE.search(sql):
                raise ValueError(f"MySQL syntax detected in {d.name}/{tid}: {sql}")

            is_heavy = category == "distractor_heavy"
            num_tables = heavy_num_tables if is_heavy else base_num_tables
            ddl = ddl_heavy if is_heavy else ddl_base
            db_list = dbs_heavy if is_heavy else dbs_base

            # REAL EXECUTION VERIFICATION across all 3 randomized database populations
            for pop_id in range(3):
                conn = db_list[pop_id][0]
                conn.execute("PRAGMA reverse_unordered_selects = OFF")
                res_off = conn.execute(sql).fetchall()
                conn.execute("PRAGMA reverse_unordered_selects = ON")
                res_on = conn.execute(sql).fetchall()
                if res_off != res_on:
                    raise ValueError(
                        f"Non-deterministic result in {d.name}/{tid} pop={pop_id}: "
                        f"OFF={res_off[:3]} vs ON={res_on[:3]}"
                    )
                if not res_off:
                    raise ValueError(f"Empty result in {d.name}/{tid} pop={pop_id}: {sql}")

                expected = oracle(pops[pop_id])
                if not rows_equal(res_off, expected):
                    raise ValueError(
                        f"Oracle mismatch in {d.name}/{tid} pop={pop_id}!\n"
                        f"SQL: {sql}\n"
                        f"SQLite ({len(res_off)}): {res_off[:5]}\n"
                        f"Oracle ({len(expected)}): {expected[:5]}"
                    )

            sys_prompt = SYSTEM_PROMPTS[(domain_idx * 7 + q_idx) % len(SYSTEM_PROMPTS)]
            user_tpl = USER_TEMPLATES[(domain_idx * 3 + q_idx) % len(USER_TEMPLATES)]
            user_content = user_tpl.format(ddl=ddl, question=question)
            assistant_content = f"```sql\n{sql};\n```"

            row = {
                "task_id": f"r2_{split_name}_{d.name}_{tid}",
                "family_id": tid,
                "db_domain": d.name,
                "category": category,
                "difficulty": difficulty,
                "source": "r2_cleanroom_wide",
                "num_tables": num_tables,
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": user_content},
                    {"role": "assistant", "content": assistant_content},
                ],
            }
            check_row_guards(row)
            rows.append(row)
    finally:
        for conn, _ in dbs_base:
            conn.close()
        if dbs_heavy is not dbs_base:
            for conn, _ in dbs_heavy:
                conn.close()

    return rows


def check_row_guards(row: dict[str, Any]) -> None:
    """Enforce zero BIRD contamination, length ceiling, and valid chat format."""
    msgs = row["messages"]
    if len(msgs) != 3 or [m["role"] for m in msgs] != ["system", "user", "assistant"]:
        raise ValueError(f"Bad messages structure in {row['task_id']}")

    total_chars = sum(len(m["content"]) for m in msgs)
    if total_chars > MAX_CHARS:
        raise ValueError(f"Row {row['task_id']} exceeds MAX_CHARS ({total_chars} > {MAX_CHARS})")

    asst = msgs[2]["content"]
    if asst.count("```sql") != 1 or not asst.strip().endswith("```"):
        raise ValueError(f"Assistant output must contain one ```sql block in {row['task_id']}")

    blob = json.dumps(row, ensure_ascii=False).casefold()
    for word in FORBIDDEN_BIRD_SUBSTRINGS:
        if word in blob:
            raise ValueError(f"Forbidden BIRD token '{word}' found in {row['task_id']}")


def sample_v3_replay(target_n: int = 320) -> list[dict[str, Any]]:
    """Deterministically stratify `target_n` replay rows from sql_v3_train.jsonl under MAX_CHARS."""
    if not V3_BUNDLE.exists():
        raise FileNotFoundError(f"Missing v3 bundle: {V3_BUNDLE}")

    with tarfile.open(V3_BUNDLE, "r:gz") as tf:
        raw_rows = [json.loads(line) for line in tf.extractfile("sql_v3_train.jsonl")]

    eligible: list[dict[str, Any]] = []
    for r in raw_rows:
        total_chars = sum(len(m["content"]) for m in r["messages"])
        if total_chars > MAX_CHARS:
            continue
        blob = json.dumps(r, ensure_ascii=False).casefold()
        if any(w in blob for w in FORBIDDEN_BIRD_SUBSTRINGS):
            continue
        eligible.append(r)

    if len(eligible) < target_n:
        raise ValueError(f"Not enough eligible replay rows ({len(eligible)} < {target_n})")

    strata: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in eligible:
        src = r.get("source_file") or "v3_wide"
        cat = r.get("category") or "unknown"
        strata[(src, cat)].append(r)

    rng = random.Random(SEED + 999)
    total_elig = len(eligible)
    # Largest-remainder proportional allocation across strata
    quotas: dict[tuple[str, str], int] = {}
    remainders: list[tuple[float, tuple[str, str]]] = []
    assigned = 0
    for key in sorted(strata):
        exact = target_n * len(strata[key]) / total_elig
        floor_q = min(len(strata[key]), int(math.floor(exact)))
        quotas[key] = floor_q
        assigned += floor_q
        remainders.append((exact - floor_q, key))

    remainders.sort(key=lambda x: (-x[0], x[1]))
    idx = 0
    while assigned < target_n:
        _, key = remainders[idx % len(remainders)]
        if quotas[key] < len(strata[key]):
            quotas[key] += 1
            assigned += 1
        idx += 1

    sampled: list[dict[str, Any]] = []
    for key in sorted(strata):
        pool = list(strata[key])
        rng.shuffle(pool)
        for r in pool[: quotas[key]]:
            row = dict(r)
            row["source"] = "replay_sql_v3"
            row["original_category"] = r.get("category")
            if not row.get("db_domain"):
                row["db_domain"] = f"v3_replay_{(r.get('source_file') or 'core').removesuffix('.jsonl')}"
            check_row_guards(row)
            sampled.append(row)

    assert len(sampled) == target_n, f"Expected {target_n} replay rows, got {len(sampled)}"
    return sampled


def validate_domain_definitions() -> None:
    """Assert 40 unique domains, 36 train + 4 disjoint val, 0 BIRD or v3 collisions, unique table names."""
    assert len(TRAIN_DOMAINS) == 36
    assert len(VAL_DOMAINS) == 4
    train_names = {d.name for d in TRAIN_DOMAINS}
    val_names = {d.name for d in VAL_DOMAINS}
    assert len(train_names) == 36
    assert len(val_names) == 4
    assert train_names.isdisjoint(val_names), "Train and val domains overlap!"
    all_names = train_names | val_names
    assert all_names.isdisjoint(V3_WIDE_DOMAINS), f"Collision with v3 domains: {all_names & V3_WIDE_DOMAINS}"
    assert all_names.isdisjoint(FORBIDDEN_BIRD_EXACT_NAMES), (
        f"Collision with BIRD DB names: {all_names & FORBIDDEN_BIRD_EXACT_NAMES}"
    )
    for d in ALL_DOMAINS:
        tnames = [d.org, d.site, d.asset, d.staff, d.event, d.issue, *d.decoys]
        assert len(set(tnames)) == 12, f"Duplicate table names in domain {d.name}: {tnames}"
        for t in tnames:
            assert t not in FORBIDDEN_BIRD_EXACT_NAMES, f"Table {t} in {d.name} collides with BIRD DB name"


def normalize_sql(sql: str) -> str:
    return " ".join(sql.casefold().translate(str.maketrans("", "", '"`[];')).split())


def main() -> None:
    validate_domain_definitions()

    # 1. Generate and verify all 40 templates across 36 train domains -> 1,440 verified candidates
    train_by_template: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for d_idx, d in enumerate(TRAIN_DOMAINS):
        domain_rows = verify_and_build_domain_rows(d, d_idx, "train")
        for r in domain_rows:
            train_by_template[r["family_id"]].append(r)

    # Select exact 32 of 36 train domains per template in a staggered rotation -> exact 1,280 rows:
    # 12*32=384 joins_wide, 10*32=320 group_agg, 8*32=256 sqlite_dates_math_nulls,
    # 6*32=192 cte_window_subquery, 4*32=128 distractor_heavy; every train domain gets 35 or 36 rows.
    new_train_rows: list[dict[str, Any]] = []
    for t_idx, tid in enumerate(sorted(train_by_template)):
        pool = train_by_template[tid]
        assert len(pool) == 36
        offset = (t_idx * 4) % 36
        selected = [pool[(offset + k) % 36] for k in range(32)]
        new_train_rows.extend(selected)

    assert len(new_train_rows) == 1280, f"Expected 1280 new train rows, got {len(new_train_rows)}"

    # Verify exact category targets for new train rows
    new_train_cats = Counter(r["category"] for r in new_train_rows)
    expected_train_cats = {
        "joins_wide": 384,
        "group_agg": 320,
        "sqlite_dates_math_nulls": 256,
        "cte_window_subquery": 192,
        "distractor_heavy": 128,
    }
    assert dict(new_train_cats) == expected_train_cats, f"Category mismatch: {new_train_cats}"

    # 2. Generate and verify all 40 templates across 4 disjoint val domains -> exact 160 val rows
    val_rows: list[dict[str, Any]] = []
    for v_idx, d in enumerate(VAL_DOMAINS):
        val_rows.extend(verify_and_build_domain_rows(d, 36 + v_idx, "val"))

    assert len(val_rows) == 160, f"Expected 160 val rows, got {len(val_rows)}"
    val_cats = Counter(r["category"] for r in val_rows)
    expected_val_cats = {
        "joins_wide": 48,
        "group_agg": 40,
        "sqlite_dates_math_nulls": 32,
        "cte_window_subquery": 24,
        "distractor_heavy": 16,
    }
    assert dict(val_cats) == expected_val_cats, f"Val category mismatch: {val_cats}"

    # Verify zero duplicate SQL across all 1,440 new rows
    seen_sql = set()
    for r in new_train_rows + val_rows:
        norm = normalize_sql(r["messages"][2]["content"])
        if norm in seen_sql:
            raise ValueError(f"Duplicate normalized SQL found in {r['task_id']}")
        seen_sql.add(norm)

    # 3. Sample 320 stratified replay rows from sql_v3_train.jsonl
    replay_rows = sample_v3_replay(320)

    # 4. Assemble train (1,600) & val (160), assert strict domain disjointness
    train_rows = new_train_rows + replay_rows
    assert len(train_rows) == 1600

    train_domains = {r["db_domain"] for r in train_rows}
    val_domains = {r["db_domain"] for r in val_rows}
    overlap = train_domains & val_domains
    assert not overlap, f"Domain overlap between train and val: {overlap}"

    # Ensure unique task_ids across train + val
    all_tids = [r["task_id"] for r in train_rows + val_rows]
    assert len(all_tids) == len(set(all_tids)), "Duplicate task_id detected!"

    # Deterministic shuffle
    rng = random.Random(SEED)
    rng.shuffle(train_rows)
    rng.shuffle(val_rows)

    # 5. Write JSONL outputs
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    DIST_DIR.mkdir(parents=True, exist_ok=True)

    with OUT_TRAIN.open("w", encoding="utf-8") as f:
        for r in train_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    with OUT_VAL.open("w", encoding="utf-8") as f:
        for r in val_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 6. Package dist/knurl_sql_v4_r2_bundle.tar.gz with both files at archive root
    with tarfile.open(OUT_BUNDLE, "w:gz") as tf:
        tf.add(OUT_TRAIN, arcname="sql_v4_r2_train.jsonl")
        tf.add(OUT_VAL, arcname="sql_v4_r2_val.jsonl")

    # Summary stats
    train_lens = [sum(len(m["content"]) for m in r["messages"]) for r in train_rows]
    val_lens = [sum(len(m["content"]) for m in r["messages"]) for r in val_rows]
    table_counts = Counter(r["num_tables"] for r in new_train_rows + val_rows)
    prompt_counts = Counter(r["messages"][0]["content"] for r in new_train_rows + val_rows)
    bundle_size = OUT_BUNDLE.stat().st_size

    print("=== SQL-v4 Round 2 Generation Complete ===")
    print(f"Train rows: {len(train_rows)} (1,280 new wide + {len(replay_rows)} v3 replay)")
    print(f"Val rows:   {len(val_rows)}")
    print(f"New train categories: {dict(new_train_cats)}")
    print(f"Val categories:       {dict(val_cats)}")
    print(f"Train domains ({len(train_domains)}): {len(TRAIN_DOMAINS)} new + {len(train_domains) - len(TRAIN_DOMAINS)} replay")
    print(f"Val domains ({len(val_domains)}): {sorted(val_domains)}")
    print(f"Train/Val domain overlap: {len(overlap)}")
    print(f"Table count distribution (new rows): {dict(sorted(table_counts.items()))}")
    print(f"System prompt variants used (new rows): {len(prompt_counts)} -> {list(prompt_counts.values())}")
    print(f"Char lengths (train): min={min(train_lens)}, median={sorted(train_lens)[len(train_lens)//2]}, max={max(train_lens)}")
    print(f"Char lengths (val):   min={min(val_lens)}, median={sorted(val_lens)[len(val_lens)//2]}, max={max(val_lens)}")
    print(f"Outputs:")
    print(f"  {OUT_TRAIN}")
    print(f"  {OUT_VAL}")
    print(f"  {OUT_BUNDLE} ({bundle_size:,} bytes)")


if __name__ == "__main__":
    main()
