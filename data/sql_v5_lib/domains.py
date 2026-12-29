"""50 clean-room business & scientific SQLite domains across 8 distinct schema topologies.

40 train domains + 10 completely held-out validation domains.
Zero overlap with BIRD benchmarks, eval_sql_v1/v2, or knurl_sql_v3 replay domains.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DomainSpec:
    name: str
    split: str  # "train" or "val"
    topology: str  # one of 8 relational topologies
    variant_id: int  # 0..4 structural query variation selector
    title: str
    # Role -> actual domain-authentic SQLite table name
    tables: dict[str, str]
    # Role -> natural multi-letter SQL alias (never repetitive 1-letter 'a'/'e'/'i'/'s')
    aliases: dict[str, str]
    # Role -> domain-specific terminology for natural language prompts & realistic seed rows
    vocab: dict[str, object]


def _make_domain(
    name: str,
    split: str,
    topology: str,
    variant_id: int,
    title: str,
    tables: dict[str, str],
    aliases: dict[str, str],
    vocab: dict[str, object],
) -> DomainSpec:
    return DomainSpec(
        name=name,
        split=split,
        topology=topology,
        variant_id=variant_id,
        title=title,
        tables=tables,
        aliases=aliases,
        vocab=vocab,
    )


# =============================================================================
# 8 TOPOLOGIES:
#   1. star_ops             (6 tables: site, unit, staff, event, log, audit_log)
#   2. marketplace_billing  (7 tables: account, plan, invoice, line_item, payment, credit, dispute)
#   3. graph_dispatch       (6 tables: hub [self-ref], corridor, vehicle, dispatch, checkpoint, alert)
#   4. clinical_experiment  (7 tables: study, center, subject, visit, assay, adverse, amendment)
#   5. supply_batch         (7 tables: vendor, material, facility, batch [self-ref], inspection, shipment, ship_item)
#   6. catalog_circulation  (6 tables: branch, title, copy, member, loan, fine)
#   7. telemetry_timeseries (6 tables: zone, station, sensor, reading, calibration, advisory)
#   8. tournament_schedule  (7 tables: league, team, player, venue, match, stat, penalty)
# =============================================================================

DOMAINS: tuple[DomainSpec, ...] = (
    # =========================================================================
    # TOPOLOGY 1: star_ops (5 train + 2 val)
    # =========================================================================
    _make_domain(
        "brewery_fermentation", "train", "star_ops", 0,
        "Craft Brewery Cellar Operations",
        tables={
            "site": "brewhouse_cellars", "unit": "fermenter_tanks", "staff": "brewmasters",
            "event": "mash_batches", "log": "tasting_checks", "audit": "cellar_audit_events",
            "staging": "batch_patch_queue",
        },
        aliases={
            "site": "cellar", "unit": "tank", "staff": "brewer",
            "event": "mash", "log": "taste", "audit": "aud", "staging": "patch",
        },
        vocab={
            "site_names": ["Cascade Cellar", "Copper Hall", "North Maltroom", "River Vault", "Barrel Annex"],
            "regions": ["Pacific", "Mountain", "Midwest"],
            "unit_prefix": "FV",
            "unit_models": ["Conical-40BBL", "Foeder-20BBL", "Brite-60BBL", "Lagering-80BBL"],
            "staff_names": ["Hannah Vogt", "Devon Sato", "Mateo Cruz", "Nora Lind", "Caleb Park", "Priya Nair"],
            "staff_roles": ["Lead Brewer", "Cellar Tech", "QA Chemist"],
            "categories": ["IPA", "Pilsner", "Stout", "Saison"],
            "metric_label": "yield_liters",
            "score_label": "gravity_score",
            "cost_label": "ingredient_cost",
            "json_key": "hop_profile",
            "json_vals": ["citrus", "pine", "floral", "herbal"],
            "log_types": ["diacetyl", "clarity", "aroma", "carbonation"],
        },
    ),
    _make_domain(
        "veterinary_hospitals", "train", "star_ops", 1,
        "Veterinary Hospital Operations",
        tables={
            "site": "vet_clinics", "unit": "exam_suites", "staff": "veterinarians",
            "event": "patient_intakes", "log": "lab_panels", "audit": "clinic_audit_log",
            "staging": "intake_updates",
        },
        aliases={
            "site": "clinic", "unit": "suite", "staff": "vet",
            "event": "intake", "log": "panel", "audit": "caud", "staging": "upd",
        },
        vocab={
            "site_names": ["Oakridge Animal Care", "Harbor Pet Clinic", "Meadowbrook Vet", "Summit Exotics", "Bayside Surgery"],
            "regions": ["Northeast", "Southeast", "Central"],
            "unit_prefix": "EX",
            "unit_models": ["Radiology-Suite", "Dental-Bay", "Triage-Room", "ICU-Ward"],
            "staff_names": ["Dr. Maya Lin", "Dr. Owen Brooks", "Dr. Sofia Patel", "Dr. Liam Ortiz", "Dr. Claire Cho", "Dr. Samira Ali"],
            "staff_roles": ["Surgeon", "Internist", "Emergency Vet"],
            "categories": ["Canine", "Feline", "Avian", "Equine"],
            "metric_label": "care_minutes",
            "score_label": "triage_score",
            "cost_label": "procedure_fee",
            "json_key": "species_tag",
            "json_vals": ["domestic", "working", "exotic", "rescue"],
            "log_types": ["hematology", "urinalysis", "biopsy", "imaging"],
        },
    ),
    _make_domain(
        "museum_curation", "train", "star_ops", 2,
        "Museum Curation & Conservation",
        tables={
            "site": "exhibit_galleries", "unit": "display_cases", "staff": "curators",
            "event": "artifact_installs", "log": "conservation_notes", "audit": "gallery_audit_trail",
            "staging": "install_revisions",
        },
        aliases={
            "site": "gal", "unit": "vitr", "staff": "cur",
            "event": "inst", "log": "cons", "audit": "gaud", "staging": "rev",
        },
        vocab={
            "site_names": ["Rotunda Wing", "Antiquities Hall", "East Textile Room", "Bronze Pavilion", "Modernist Loft"],
            "regions": ["NorthWing", "SouthWing", "WestWing"],
            "unit_prefix": "VC",
            "unit_models": ["Humidity-Sealed", "UV-Shielded", "Pedestal-Open", "Climate-Vault"],
            "staff_names": ["Elena Rossi", "Arthur Mensah", "Keiko Tanaka", "Jonas Weber", "Farah Haddad", "Beatrice Cole"],
            "staff_roles": ["Chief Curator", "Conservator", "Registrar"],
            "categories": ["Ceramics", "Manuscripts", "Sculpture", "Textiles"],
            "metric_label": "lux_hours",
            "score_label": "condition_index",
            "cost_label": "restoration_usd",
            "json_key": "era_label",
            "json_vals": ["classical", "medieval", "renaissance", "modern"],
            "log_types": ["humidity", "pigment", "structural", "pest_check"],
        },
    ),
    _make_domain(
        "airline_hangar_mro", "train", "star_ops", 3,
        "Airline Hangar Maintenance & Repair",
        tables={
            "site": "mro_hangars", "unit": "service_bays", "staff": "airframe_mechanics",
            "event": "maintenance_checks", "log": "defect_squawks", "audit": "hangar_audit_records",
            "staging": "check_sync_stage",
        },
        aliases={
            "site": "hgr", "unit": "bay", "staff": "mech",
            "event": "chk", "log": "sqk", "audit": "haud", "staging": "stg",
        },
        vocab={
            "site_names": ["Hangar Alpha", "Bravo Widebody", "Charlie Avionics", "Delta Line Base", "Echo Paint Dock"],
            "regions": ["WestHub", "MidHub", "EastHub"],
            "unit_prefix": "BAY",
            "unit_models": ["Narrowbody-Lift", "Widebody-Dock", "Engine-Test", "Avionics-Rig"],
            "staff_names": ["Victor Novak", "Tessa Grant", "Rohan Mehta", "Denise Silva", "Greg Alvarez", "Hana Kim"],
            "staff_roles": ["IA Inspector", "A&P Lead", "Avionics Tech"],
            "categories": ["A-Check", "C-Check", "Engine-Swap", "Landing-Gear"],
            "metric_label": "labor_hours",
            "score_label": "airworthiness_pts",
            "cost_label": "parts_spend",
            "json_key": "fleet_family",
            "json_vals": ["narrowbody", "widebody", "regional", "cargo"],
            "log_types": ["hydraulic", "avionics", "corrosion", "fastener"],
        },
    ),
    _make_domain(
        "wafer_lithography", "train", "star_ops", 4,
        "Semiconductor Lithography Bay Operations",
        tables={
            "site": "cleanroom_bays", "unit": "euv_scanners", "staff": "litho_engineers",
            "event": "wafer_exposures", "log": "metrology_scans", "audit": "bay_audit_ledger",
            "staging": "exposure_patch_buf",
        },
        aliases={
            "site": "crbay", "unit": "scan", "staff": "engr",
            "event": "expo", "log": "metr", "audit": "baud", "staging": "ebuf",
        },
        vocab={
            "site_names": ["Fab Bay 12", "Fab Bay 14", "Subfab Annex", "EUV Corridor", "Metrology Wing"],
            "regions": ["Zone-N", "Zone-S", "Zone-W"],
            "unit_prefix": "EUV",
            "unit_models": ["NXE-3600", "ArF-Immersion", "KrF-Stepper", "HighNA-5000"],
            "staff_names": ["Wei Zhang", "Amina Yusuf", "Lucas Meyer", "Sora Fujimoto", "Rachel Cohen", "Diego Reyes"],
            "staff_roles": ["Process Lead", "Litho Integrator", "Yield Analyst"],
            "categories": ["Metal1", "Via2", "GatePoly", "FinEtch"],
            "metric_label": "wafers_processed",
            "score_label": "overlay_nm_score",
            "cost_label": "resist_cost",
            "json_key": "node_tech",
            "json_vals": ["2nm", "3nm", "5nm", "7nm"],
            "log_types": ["overlay", "cd_uniformity", "particle", "dose_drift"],
        },
    ),
    # =========================================================================
    # TOPOLOGY 2: marketplace_billing (5 train + 2 val)
    # =========================================================================
    _make_domain(
        "saas_invoicing", "train", "marketplace_billing", 0,
        "B2B SaaS Subscription Invoicing",
        tables={
            "account": "tenant_accounts", "plan": "subscription_tiers", "invoice": "monthly_invoices",
            "line_item": "invoice_charges", "payment": "settlement_payments", "credit": "credit_memos",
            "dispute": "billing_disputes", "audit": "invoice_audit_log", "staging": "invoice_patch_feed",
        },
        aliases={
            "account": "acct", "plan": "tier", "invoice": "inv", "line_item": "chg",
            "payment": "pmt", "credit": "cred", "dispute": "disp", "audit": "iaud", "staging": "ipatch",
        },
        vocab={
            "accounts": ["Northstar Analytics", "Helios Bio", "Redwood Logistics", "Cobalt Security", "Vesper Media", "Kestrel Retail"],
            "segments": ["Enterprise", "MidMarket", "Startup"],
            "plans": ["Starter", "Growth", "Scale", "Dedicated"],
            "charge_types": ["seat_license", "api_overage", "storage_tb", "support_addon"],
            "methods": ["ach", "wire", "card"],
            "json_key": "billing_cycle",
            "json_vals": ["monthly", "quarterly", "annual"],
            "dispute_reasons": ["duplicate_charge", "seat_mismatch", "sla_breach", "tax_exempt"],
        },
    ),
    _make_domain(
        "cloud_metering", "train", "marketplace_billing", 1,
        "Cloud Compute Metering & Billing",
        tables={
            "account": "cloud_orgs", "plan": "cluster_plans", "invoice": "compute_statements",
            "line_item": "usage_line_items", "payment": "wire_settlements", "credit": "sla_rebates",
            "dispute": "quota_tickets", "audit": "statement_audit_log", "staging": "statement_stage",
        },
        aliases={
            "account": "org", "plan": "cplan", "invoice": "stmt", "line_item": "usg",
            "payment": "wire", "credit": "reb", "dispute": "qtkt", "audit": "saud", "staging": "sstg",
        },
        vocab={
            "accounts": ["Stratos AI", "Deepfield Labs", "Orion Fintech", "Canopy Health", "Trellis Games", "Quartz Robotics"],
            "segments": ["Hyperscale", "Commercial", "Academic"],
            "plans": ["OnDemand", "Reserved1Y", "Reserved3Y", "SpotPool"],
            "charge_types": ["gpu_hours", "egress_gb", "nvme_iops", "managed_db"],
            "methods": ["wire", "ach", "credit_line"],
            "json_key": "region_group",
            "json_vals": ["us-east", "eu-west", "ap-south"],
            "dispute_reasons": ["preemption_bug", "egress_spike", "idle_gpu", "zone_outage"],
        },
    ),
    _make_domain(
        "freight_customs", "train", "marketplace_billing", 2,
        "International Freight Customs Brokerage",
        tables={
            "account": "importer_firms", "plan": "brokerage_retainers", "invoice": "duty_statements",
            "line_item": "tariff_entries", "payment": "customs_remittances", "credit": "drawback_credits",
            "dispute": "customs_holds", "audit": "duty_audit_log", "staging": "duty_sync_queue",
        },
        aliases={
            "account": "imp", "plan": "ret", "invoice": "duty", "line_item": "tar",
            "payment": "rem", "credit": "drw", "dispute": "hld", "audit": "daud", "staging": "dsync",
        },
        vocab={
            "accounts": ["Pacific Timber Co", "Boreal Textiles", "Meridian Auto", "Solstice Foods", "Crestline Tools", "Vanguard Pharma"],
            "segments": ["HighVolume", "Bonded", "Express"],
            "plans": ["StandardEntry", "PriorityClear", "BondedWarehouse", "AEO-Gold"],
            "charge_types": ["ad_valorem", "harbor_fee", "inspection_fee", "bond_premium"],
            "methods": ["ach_debit", "swift_wire", "escrow"],
            "json_key": "incoterm",
            "json_vals": ["FOB", "CIF", "DDP"],
            "dispute_reasons": ["hs_code_review", "origin_cert", "weight_delta", "valuation"],
        },
    ),
    _make_domain(
        "commercial_insurance", "train", "marketplace_billing", 3,
        "Commercial Property Insurance Billing",
        tables={
            "account": "policyholders", "plan": "coverage_binders", "invoice": "premium_notices",
            "line_item": "endorsement_items", "payment": "premium_receipts", "credit": "dividend_refunds",
            "dispute": "underwriting_reviews", "audit": "policy_audit_log", "staging": "notice_patch_tbl",
        },
        aliases={
            "account": "pol", "plan": "bnd", "invoice": "prem", "line_item": "endr",
            "payment": "rcpt", "credit": "rfnd", "dispute": "uwr", "audit": "paud", "staging": "npch",
        },
        vocab={
            "accounts": ["Silverpine Hotels", "Ironworks Mfg", "Harborview Realty", "Apex Coldstore", "Granite Builders", "Summit Clinics"],
            "segments": ["Industrial", "Hospitality", "Commercial"],
            "plans": ["CoreProp", "AllRisk", "UmbrellaPlus", "Parametric"],
            "charge_types": ["base_premium", "flood_rider", "cyber_endorsement", "broker_fee"],
            "methods": ["ach", "check", "escrow_wire"],
            "json_key": "risk_tier",
            "json_vals": ["low", "moderate", "elevated"],
            "dispute_reasons": ["appraisal_gap", "rider_cancel", "deductible_err", "loss_run"],
        },
    ),
    _make_domain(
        "municipal_water_billing", "train", "marketplace_billing", 4,
        "Municipal Water Utility Billing",
        tables={
            "account": "water_customers", "plan": "meter_tariffs", "invoice": "cycle_statements",
            "line_item": "tier_charges", "payment": "utility_payments", "credit": "leak_adjustments",
            "dispute": "meter_inquiries", "audit": "utility_audit_log", "staging": "cycle_patch_tbl",
        },
        aliases={
            "account": "cust", "plan": "trf", "invoice": "cyc", "line_item": "tchg",
            "payment": "upmt", "credit": "ladj", "dispute": "minq", "audit": "uaud", "staging": "cpch",
        },
        vocab={
            "accounts": ["Maple Terrace HOA", "Westside Laundry", "Greenfield Bakery", "Riverbend School", "Oakmont Plaza", "Cedar Apartments"],
            "segments": ["Residential", "Commercial", "Institutional"],
            "plans": ["Tier1-Base", "Tier2-Eco", "Irrigation", "IndustrialFlow"],
            "charge_types": ["potable_ccf", "sewer_surcharge", "stormwater_fee", "meter_rental"],
            "methods": ["autopay", "portal_card", "lockbox"],
            "json_key": "meter_type",
            "json_vals": ["ami_smart", "amr_radio", "manual_read"],
            "dispute_reasons": ["pipe_leak", "estimated_read", "stuck_meter", "vacancy_credit"],
        },
    ),
    # =========================================================================
    # TOPOLOGY 3: graph_dispatch (5 train + 1 val)
    # =========================================================================
    _make_domain(
        "railway_dispatch", "train", "graph_dispatch", 0,
        "Freight & Commuter Railway Dispatch",
        tables={
            "hub": "rail_yards", "corridor": "track_corridors", "vehicle": "locomotives",
            "dispatch": "train_dispatches", "checkpoint": "signal_checkpoints", "alert": "delay_bulletins",
            "audit": "dispatch_audit_log", "staging": "dispatch_sync_buf",
        },
        aliases={
            "hub": "yard", "corridor": "corr", "vehicle": "loco", "dispatch": "trn",
            "checkpoint": "sig", "alert": "dly", "audit": "raud", "staging": "tsync",
        },
        vocab={
            "hub_names": ["Central Terminal", "North Classification", "West Intermodal", "River Junction", "Port Siding", "East Freight Yard"],
            "zones": ["NorthernDiv", "CoastalDiv", "InlandDiv"],
            "vehicle_prefix": "LOCO",
            "vehicle_classes": ["Diesel-4400", "Electric-6000", "Hybrid-Switch"],
            "service_types": ["Intermodal", "Manifest", "Express", "Local"],
            "json_key": "track_gauge",
            "json_vals": ["standard", "heavy_haul", "electrified"],
            "alert_codes": ["switch_fault", "signal_hold", "crew_timeout", "weather_slow"],
        },
    ),
    _make_domain(
        "urban_bikeshare", "train", "graph_dispatch", 1,
        "Urban E-Bike Rebalancing Network",
        tables={
            "hub": "dock_hubs", "corridor": "rebalance_lanes", "vehicle": "van_carriers",
            "dispatch": "rebalance_runs", "checkpoint": "dock_stops", "alert": "battery_alerts",
            "audit": "dock_audit_log", "staging": "run_patch_buf",
        },
        aliases={
            "hub": "dock", "corridor": "lane", "vehicle": "van", "dispatch": "rebal",
            "checkpoint": "stop", "alert": "batt", "audit": "kaud", "staging": "rpatch",
        },
        vocab={
            "hub_names": ["Civic Plaza Hub", "Midtown Transit", "Waterfront Pier", "University Quad", "Market Square", "Hilltop Park"],
            "zones": ["Downtown", "Waterfront", "Uptown"],
            "vehicle_prefix": "VAN",
            "vehicle_classes": ["EV-Sprinter", "Cargo-Trike", "Flatbed-Trailer"],
            "service_types": ["MorningPeak", "EveningPeak", "BatterySwap", "NightSweep"],
            "json_key": "dock_power",
            "json_vals": ["solar_dc", "grid_ac", "unpowered"],
            "alert_codes": ["dock_full", "dock_empty", "low_soc", "lock_jam"],
        },
    ),
    _make_domain(
        "airline_crew_routing", "train", "graph_dispatch", 2,
        "Airline Flight Crew Pairing & Routing",
        tables={
            "hub": "crew_bases", "corridor": "flight_sectors", "vehicle": "crew_rosters",
            "dispatch": "duty_pairings", "checkpoint": "turnaround_logs", "alert": "fatigue_notices",
            "audit": "pairing_audit_log", "staging": "pairing_updates",
        },
        aliases={
            "hub": "base", "corridor": "sect", "vehicle": "crew", "dispatch": "pair",
            "checkpoint": "turn", "alert": "fatg", "audit": "faud", "staging": "pupd",
        },
        vocab={
            "hub_names": ["Pacific Domicile", "Mountain Base", "Midwest Hub", "Atlantic Gate", "Gulf Crew Base", "Northern Outstation"],
            "zones": ["DomesticW", "DomesticE", "Transcon"],
            "vehicle_prefix": "CRW",
            "vehicle_classes": ["B737-Crew", "A321-Crew", "B787-LongHaul"],
            "service_types": ["RedEye", "HubTurn", "ReserveCall", "MultiDay"],
            "json_key": "union_rule",
            "json_vals": ["far117_std", "augmented", "short_call"],
            "alert_codes": ["duty_limit", "min_rest", "gate_hold", "aircraft_swap"],
        },
    ),
    _make_domain(
        "emergency_ambulance", "train", "graph_dispatch", 3,
        "Regional EMS Ambulance Dispatch",
        tables={
            "hub": "ems_stations", "corridor": "response_corridors", "vehicle": "medic_units",
            "dispatch": "ems_dispatches", "checkpoint": "handoff_logs", "alert": "diversion_alerts",
            "audit": "ems_audit_log", "staging": "ems_patch_queue",
        },
        aliases={
            "hub": "stn", "corridor": "rcor", "vehicle": "med", "dispatch": "call",
            "checkpoint": "hnd", "alert": "divr", "audit": "eaud", "staging": "epch",
        },
        vocab={
            "hub_names": ["Central Trauma Base", "Northside Fire-EMS", "Valley Staging", "Harbor Medic Post", "Westgate Outpost", "South County Base"],
            "zones": ["MetroCore", "SuburbanN", "CoastalS"],
            "vehicle_prefix": "AMB",
            "vehicle_classes": ["ALS-Type1", "BLS-Type2", "CriticalCare"],
            "service_types": ["Code3-Trauma", "Code2-Urgent", "InterFacility", "Standby"],
            "json_key": "dispatch_tier",
            "json_vals": ["als", "bls", "flight_assist"],
            "alert_codes": ["er_diversion", "traffic_block", "unit_restock", "radio_deadzone"],
        },
    ),
    _make_domain(
        "coldchain_courier", "train", "graph_dispatch", 4,
        "Biologics Cold-Chain Courier Network",
        tables={
            "hub": "cryo_hubs", "corridor": "cold_lanes", "vehicle": "reefer_vans",
            "dispatch": "courier_runs", "checkpoint": "thermal_scans", "alert": "excursion_alerts",
            "audit": "cryo_audit_log", "staging": "courier_stage",
        },
        aliases={
            "hub": "chub", "corridor": "clane", "vehicle": "rfr", "dispatch": "crun",
            "checkpoint": "thrm", "alert": "exc", "audit": "xaud", "staging": "cstg",
        },
        vocab={
            "hub_names": ["Apex Cryo Vault", "Midlands Pharma Hub", "Seaport Reefer Dock", "Airport Tarmac Cold", "BioPark Transfer", "Alpine Relay"],
            "zones": ["CorridorA", "CorridorB", "CorridorC"],
            "vehicle_prefix": "RFR",
            "vehicle_classes": ["UltraLow-80C", "Chilled-2to8C", "DryIce-Express"],
            "service_types": ["StatBiologic", "VaccineTrunk", "ClinicalSample", "TissueRelay"],
            "json_key": "temp_band",
            "json_vals": ["minus80", "2to8c", "ambient_ctrl"],
            "alert_codes": ["temp_excursion", "door_ajar", "compressor_warn", "customs_wait"],
        },
    ),
    # =========================================================================
    # TOPOLOGY 4: clinical_experiment (5 train + 1 val)
    # =========================================================================
    _make_domain(
        "clinical_trials", "train", "clinical_experiment", 0,
        "Phase III Clinical Trial Biomarker Management",
        tables={
            "study": "trial_protocols", "center": "hospital_sites", "subject": "trial_participants",
            "visit": "clinic_visits", "assay": "biomarker_assays", "adverse": "adverse_events",
            "amendment": "protocol_revisions", "audit": "trial_audit_log", "staging": "assay_patch_tbl",
        },
        aliases={
            "study": "prot", "center": "hosp", "subject": "subj", "visit": "vis",
            "assay": "biom", "adverse": "adv", "amendment": "amnd", "audit": "taud", "staging": "apch",
        },
        vocab={
            "studies": ["CARDIO-301", "ONCO-214", "NEURO-108", "IMMUNO-405"],
            "arms": ["Placebo", "LowDose", "HighDose"],
            "centers": ["St. Jude Metro", "Pacific Medical", "Mercy Research", "Lakeside General", "Beacon Health"],
            "countries": ["US", "DE", "JP"],
            "assay_types": ["CRP_mgL", "Troponin_ngL", "IL6_pgmL", "HbA1c_pct"],
            "json_key": "cohort_tag",
            "json_vals": ["naive", "refractory", "elderly"],
            "event_grades": ["mild", "moderate", "severe"],
        },
    ),
    _make_domain(
        "genomics_sequencing", "train", "clinical_experiment", 1,
        "Genomics Core Sequencing Pipeline",
        tables={
            "study": "sequencing_cohorts", "center": "core_facilities", "subject": "tissue_donors",
            "visit": "library_preps", "assay": "variant_metrics", "adverse": "qc_anomalies",
            "amendment": "pipeline_releases", "audit": "seq_audit_log", "staging": "metric_patch_tbl",
        },
        aliases={
            "study": "coh", "center": "core", "subject": "don", "visit": "prep",
            "assay": "vmet", "adverse": "qca", "amendment": "rel", "audit": "qaud", "staging": "mpch",
        },
        vocab={
            "studies": ["WGS-Rare-01", "RNA-Atlas-04", "Exome-Onco-09", "SingleCell-12"],
            "arms": ["Control", "Treated", "Longitudinal"],
            "centers": ["Broadwalk Core", "Helix North", "Genome West", "Sequencing East", "BioCore Central"],
            "countries": ["US", "UK", "CH"],
            "assay_types": ["Q30_Pct", "Depth_X", "Duplication_Pct", "Mapping_Pct"],
            "json_key": "kit_chem",
            "json_vals": ["novaseq_x", "ont_prom", "pacbio_revio"],
            "event_grades": ["low_yield", "adapter_dimer", "contamination"],
        },
    ),
    _make_domain(
        "soil_agronomy", "train", "clinical_experiment", 2,
        "Agronomy Field Plot Nutrient Trials",
        tables={
            "study": "field_trials", "center": "research_farms", "subject": "soil_plots",
            "visit": "sampling_cycles", "assay": "nutrient_assays", "adverse": "pest_sightings",
            "amendment": "treatment_revisions", "audit": "agronomy_audit_log", "staging": "soil_patch_tbl",
        },
        aliases={
            "study": "trl", "center": "farm", "subject": "plot", "visit": "samp",
            "assay": "nutr", "adverse": "pest", "amendment": "trev", "audit": "aaud", "staging": "spch",
        },
        vocab={
            "studies": ["NITRO-24A", "COVERCROP-24B", "BIOCHAR-25C", "DRIP-25D"],
            "arms": ["Untreated", "BioChar", "SplitNitrogen"],
            "centers": ["Prairie Station", "Loam Valley", "RedClay Research", "Delta Extension", "HighPlains Lab"],
            "countries": ["US", "CA", "BR"],
            "assay_types": ["Nitrate_ppm", "OrganicC_pct", "Phosphorus_ppm", "SoilPH"],
            "json_key": "tillage_mode",
            "json_vals": ["no_till", "strip_till", "conventional"],
            "event_grades": ["trace", "threshold", "outbreak"],
        },
    ),
    _make_domain(
        "marine_ecology", "train", "clinical_experiment", 3,
        "Coral Reef Marine Ecology Surveys",
        tables={
            "study": "reef_expeditions", "center": "coastal_labs", "subject": "transect_reefs",
            "visit": "dive_surveys", "assay": "water_assays", "adverse": "bleaching_events",
            "amendment": "survey_updates", "audit": "reef_audit_log", "staging": "water_patch_tbl",
        },
        aliases={
            "study": "expd", "center": "clab", "subject": "reef", "visit": "dive",
            "assay": "watr", "adverse": "blch", "amendment": "supd", "audit": "maud", "staging": "wpch",
        },
        vocab={
            "studies": ["CORAL-PAC-24", "KELP-N-24", "ATOLL-S-25", "MANGROVE-25"],
            "arms": ["Protected", "Buffer", "OpenFishery"],
            "centers": ["Kona Marine Lab", "Cairns Reef Base", "Palau Station", "Bonaire Outpost", "KeyLargo Inst"],
            "countries": ["AU", "PW", "US"],
            "assay_types": ["Salinity_PSU", "Aragonite_Sat", "Temp_C", "Turbidity_NTU"],
            "json_key": "depth_zone",
            "json_vals": ["shallow", "mesophotic", "crest"],
            "event_grades": ["paling", "partial_bleach", "severe_bleach"],
        },
    ),
    _make_domain(
        "materials_fatigue", "train", "clinical_experiment", 4,
        "Aerospace Alloy Fatigue Testing",
        tables={
            "study": "fatigue_programs", "center": "metallurgy_labs", "subject": "alloy_coupons",
            "visit": "load_cycles", "assay": "fracture_metrics", "adverse": "failure_events",
            "amendment": "spec_amendments", "audit": "alloy_audit_log", "staging": "fracture_patch_tbl",
        },
        aliases={
            "study": "prog", "center": "mlab", "subject": "coup", "visit": "lcyc",
            "assay": "frac", "adverse": "fail", "amendment": "spec", "audit": "laud", "staging": "fpch",
        },
        vocab={
            "studies": ["TI64-HIGHCYC", "INCO718-THERM", "AL7075-CORR", "CFRP-IMPACT"],
            "arms": ["AsCast", "HeatTreated", "ShotPeened"],
            "centers": ["Wichita Aero Lab", "Toulouse Materials", "Nagoya Stress Core", "Derby Turbine Lab", "Seattle Structures"],
            "countries": ["US", "FR", "JP"],
            "assay_types": ["Yield_MPa", "Crack_mm", "Elongation_pct", "Hardness_HRC"],
            "json_key": "furnace_atm",
            "json_vals": ["vacuum", "argon", "air_aged"],
            "event_grades": ["microcrack", "delamination", "rupture"],
        },
    ),
    # =========================================================================
    # TOPOLOGY 5: supply_batch (5 train + 1 val)
    # =========================================================================
    _make_domain(
        "pharma_compounding", "train", "supply_batch", 0,
        "Sterile Pharmaceutical Compounding",
        tables={
            "vendor": "api_suppliers", "material": "raw_compounds", "facility": "clean_suites",
            "batch": "drug_batches", "inspection": "purity_checks", "shipment": "cold_dispatches",
            "ship_item": "carton_items", "audit": "batch_audit_log", "staging": "batch_patch_tbl",
        },
        aliases={
            "vendor": "vend", "material": "comp", "facility": "suit", "batch": "dbat",
            "inspection": "puri", "shipment": "cdisp", "ship_item": "cart", "audit": "paud", "staging": "bpch",
        },
        vocab={
            "vendors": ["Basel Synth AG", "Kobe Chem Co", "Midwest APIs", "Nordic Biopharma", "Verona Excipients"],
            "origins": ["CH", "JP", "US"],
            "materials": ["Buffer-Saline", "Lipid-NP", "Peptide-X", "Sterile-Solvent"],
            "facilities": ["Suite-ISO5-A", "Suite-ISO5-B", "FillLine-C", "Lyophilizer-D"],
            "json_key": "sterility_class",
            "json_vals": ["iso5", "iso7", "terminal_autoclave"],
            "inspectors": ["QA-01", "QA-02", "QA-03", "QA-04"],
        },
    ),
    _make_domain(
        "specialty_chocolate", "train", "supply_batch", 1,
        "Bean-to-Bar Specialty Chocolate Production",
        tables={
            "vendor": "cacao_estates", "material": "bean_harvests", "facility": "roaster_plants",
            "batch": "conche_batches", "inspection": "sensory_checks", "shipment": "pallet_dispatches",
            "ship_item": "case_items", "audit": "conche_audit_log", "staging": "conche_patch_tbl",
        },
        aliases={
            "vendor": "est", "material": "harv", "facility": "rstr", "batch": "cnch",
            "inspection": "sens", "shipment": "pllt", "ship_item": "csit", "audit": "caud", "staging": "cpch",
        },
        vocab={
            "vendors": ["Esmeraldas Co-op", "Piura Valley Farm", "Sambirano Estate", "Oaxaca Cacao", "Alto Beni Growers"],
            "origins": ["EC", "PE", "MG"],
            "materials": ["Criollo-Raw", "Trinitario-Ferm", "Nacional-Sun", "Forastero-Select"],
            "facilities": ["Roaster-East", "Melanger-Room", "Temper-Line1", "Molding-Hall"],
            "json_key": "roast_profile",
            "json_vals": ["light_fruit", "medium_nut", "dark_spice"],
            "inspectors": ["SENS-A", "SENS-B", "SENS-C", "SENS-D"],
        },
    ),
    _make_domain(
        "precision_optics", "train", "supply_batch", 2,
        "Precision Optical Glass & Lens Fabrication",
        tables={
            "vendor": "glass_foundries", "material": "blank_ingots", "facility": "polishing_cells",
            "batch": "lens_batches", "inspection": "wavefront_checks", "shipment": "crate_dispatches",
            "ship_item": "optic_items", "audit": "optic_audit_log", "staging": "lens_patch_tbl",
        },
        aliases={
            "vendor": "fndr", "material": "ingt", "facility": "cell", "batch": "lens",
            "inspection": "wave", "shipment": "crat", "ship_item": "opit", "audit": "oaud", "staging": "lpch",
        },
        vocab={
            "vendors": ["Jena Optical Glass", "Osaka Quartz Ltd", "Corning Specialty", "Zurich Crystal", "Sheffield Silica"],
            "origins": ["DE", "JP", "US"],
            "materials": ["Fused-Silica", "BK7-Crown", "CaF2-Crystal", "SF11-Flint"],
            "facilities": ["CNC-Grind-1", "MRF-Polish-2", "Coating-Vac-3", "Interfero-Lab"],
            "json_key": "coating_spec",
            "json_vals": ["ar_broadband", "hr_1064nm", "uncoated"],
            "inspectors": ["OPT-1", "OPT-2", "OPT-3", "OPT-4"],
        },
    ),
    _make_domain(
        "craft_cheesemaking", "train", "supply_batch", 3,
        "Artisanal Creamery & Aging Caves",
        tables={
            "vendor": "partner_dairies", "material": "milk_tankings", "facility": "aging_caves",
            "batch": "wheel_batches", "inspection": "microbial_checks", "shipment": "chilled_dispatches",
            "ship_item": "wheel_items", "audit": "cave_audit_log", "staging": "wheel_patch_tbl",
        },
        aliases={
            "vendor": "dair", "material": "milk", "facility": "cave", "batch": "whl",
            "inspection": "micr", "shipment": "chld", "ship_item": "whit", "audit": "vaud", "staging": "wpch",
        },
        vocab={
            "vendors": ["Alpine Meadow Dairy", "Cloverbrook Jersey", "GreenPasture Goat", "Highland Sheep Co", "Valley Holsteins"],
            "origins": ["VT", "WI", "OR"],
            "materials": ["Raw-Jersey", "Pasture-Goat", "Whole-Sheep", "Organic-BrownSwiss"],
            "facilities": ["Cave-North-52F", "Cave-WashedRind", "Brine-Cellar", "Smoke-Room"],
            "json_key": "rind_style",
            "json_vals": ["natural_bloomy", "washed_brine", "clothbound"],
            "inspectors": ["AFF-1", "AFF-2", "AFF-3", "AFF-4"],
        },
    ),
    _make_domain(
        "carbon_composites", "train", "supply_batch", 4,
        "Aerospace Carbon-Fiber Composite Layup",
        tables={
            "vendor": "fiber_mills", "material": "resin_spools", "facility": "autoclave_bays",
            "batch": "laminate_batches", "inspection": "ultrasonic_checks", "shipment": "panel_dispatches",
            "ship_item": "panel_items", "audit": "layup_audit_log", "staging": "laminate_patch_tbl",
        },
        aliases={
            "vendor": "mill", "material": "resn", "facility": "clav", "batch": "lam",
            "inspection": "ultr", "shipment": "pdisp", "ship_item": "pnit", "audit": "yaud", "staging": "mpch",
        },
        vocab={
            "vendors": ["Toray Carbon Div", "Hexcel Fibers", "SGL Composites", "Teijin Aramid", "Solvay Resins"],
            "origins": ["JP", "US", "DE"],
            "materials": ["T800-Prepreg", "IM7-Unidir", "Epoxy-977", "BMI-HighTemp"],
            "facilities": ["Autoclave-01", "Autoclave-02", "AFP-Cell-3", "Trim-Waterjet"],
            "json_key": "cure_cycle",
            "json_vals": ["180c_6bar", "120c_3bar", "out_of_autoclave"],
            "inspectors": ["NDT-1", "NDT-2", "NDT-3", "NDT-4"],
        },
    ),
    # =========================================================================
    # TOPOLOGY 6: catalog_circulation (5 train + 1 val)
    # =========================================================================
    _make_domain(
        "civic_archive_loans", "train", "catalog_circulation", 0,
        "Civic Historical Archive Reading Room",
        tables={
            "branch": "reading_rooms", "title": "archival_folios", "copy": "folio_copies",
            "member": "research_fellows", "loan": "folio_checkouts", "fine": "handling_fees",
            "audit": "archive_audit_log", "staging": "checkout_patch_tbl",
        },
        aliases={
            "branch": "room", "title": "fol", "copy": "fcpy", "member": "fel",
            "loan": "chk", "fine": "hfee", "audit": "raud", "staging": "cpch",
        },
        vocab={
            "branches": ["Rare Books Vault", "Cartography Room", "Civic Deeds Hall", "Microfilm Annex"],
            "districts": ["Central", "OldTown", "University"],
            "categories": ["Maps", "Charters", "Letters", "Ledgers"],
            "titles": ["1892 Harbor Survey", "Founders Charter Vol II", "Canal Engineering Roll", "Railroad Land Grants", "Civic Census 1910", "Maritime Trade Ledger"],
            "members": ["Prof. Clara Vance", "Dr. Julian Cho", "Adele Moreau", "Tariq Mansour", "Ingrid Lindholm", "Simon Brooks"],
            "tiers": ["Fellow", "Visiting", "Graduate"],
            "json_key": "preservation_tier",
            "json_vals": ["white_glove", "standard_cradle", "restricted"],
        },
    ),
    _make_domain(
        "tool_lending_coop", "train", "catalog_circulation", 1,
        "Community Tool Lending Cooperative",
        tables={
            "branch": "tool_depots_coop", "title": "tool_models", "copy": "serialized_tools",
            "member": "coop_members", "loan": "tool_rentals", "fine": "repair_surcharges",
            "audit": "coop_audit_log", "staging": "rental_patch_tbl",
        },
        aliases={
            "branch": "shed", "title": "tmod", "copy": "unit", "member": "memb",
            "loan": "rent", "fine": "surch", "audit": "taud", "staging": "rpch",
        },
        vocab={
            "branches": ["Eastside Tool Shed", "North Makerspace", "South Garden Annex", "Harbor Workshop"],
            "districts": ["Eastside", "Northside", "Southside"],
            "categories": ["Woodworking", "Masonry", "Plumbing", "Garden"],
            "titles": ["Track Saw 18V", "Rotary Hammer SDS", "Tile Wet Saw", "Drain Auger 50ft", "Post Hole Digger", "Torque Wrench Set"],
            "members": ["Marcus Bell", "Leila Hosseini", "Kenji Ito", "Rosa Delgado", "Owen Gallagher", "Nadia Kowalski"],
            "tiers": ["Sustainer", "Standard", "Volunteer"],
            "json_key": "power_source",
            "json_vals": ["battery_18v", "corded_120v", "manual"],
        },
    ),
    _make_domain(
        "film_equipment_house", "train", "catalog_circulation", 2,
        "Cinema Camera & Lighting Rental House",
        tables={
            "branch": "rental_stages", "title": "gear_models", "copy": "gear_kits",
            "member": "cinematographers", "loan": "production_rentals", "fine": "damage_charges",
            "audit": "stage_audit_log", "staging": "prod_patch_tbl",
        },
        aliases={
            "branch": "stg", "title": "gmod", "copy": "gkit", "member": "dp",
            "loan": "prnt", "fine": "dmg", "audit": "saud", "staging": "gpch",
        },
        vocab={
            "branches": ["Burbank Stage A", "Brooklyn Camera Loft", "Atlanta Grip Bay", "Toronto Cine Dock"],
            "districts": ["WestCoast", "EastCoast", "North"],
            "categories": ["CinemaCam", "Anamorphic", "LEDLighting", "GripRig"],
            "titles": ["Mini LF Body", "Atlas Orion 40mm", "SkyPanel X21", "Dana Dolly Kit", "Teradek Bolt 6", "OConnor 2575D"],
            "members": ["Camila Duarte", "Ezra Klein", "Soraia Neves", "Darius Cole", "Mina Park", "Theo Laurent"],
            "tiers": ["Studio", "Indie", "Student"],
            "json_key": "mount_type",
            "json_vals": ["pl_mount", "lpl_mount", "v_lock"],
        },
    ),
    _make_domain(
        "university_instrument_bank", "train", "catalog_circulation", 3,
        "Conservatory Musical Instrument Bank",
        tables={
            "branch": "conservatory_vaults", "title": "instrument_types", "copy": "instrument_assets",
            "member": "music_students", "loan": "semester_loans", "fine": "luthier_fees",
            "audit": "vault_audit_log", "staging": "loan_patch_tbl",
        },
        aliases={
            "branch": "vlt", "title": "inst", "copy": "asst", "member": "stud",
            "loan": "slon", "fine": "lfee", "audit": "vaud", "staging": "lpch",
        },
        vocab={
            "branches": ["Strings Vault", "Brass Locker", "Woodwind Room", "Percussion Loft"],
            "districts": ["MainHall", "RecitalWing", "PracticeAnnex"],
            "categories": ["Strings", "Woodwinds", "Brass", "Percussion"],
            "titles": ["Concert Cello 4/4", "Oboe Loree Royal", "French Horn Double", "Marimba 5-Octave", "Bass Clarinet LowC", "Viola 16.5in"],
            "members": ["Ananya Rao", "Lukas Novak", "Mei-Ling Wu", "Gabriel Santos", "Freya Holm", "Isaac Goldstein"],
            "tiers": ["Doctoral", "Masters", "Undergrad"],
            "json_key": "insurance_band",
            "json_vals": ["master_tier", "conservatory", "practice"],
        },
    ),
    _make_domain(
        "outdoor_gear_outfitter", "train", "catalog_circulation", 4,
        "Alpine Expedition Gear Outfitter",
        tables={
            "branch": "trailhead_depots", "title": "gear_catalog", "copy": "expedition_packs",
            "member": "alpine_hikers", "loan": "trip_rentals", "fine": "late_surcharges",
            "audit": "outfitter_audit_log", "staging": "trip_patch_tbl",
        },
        aliases={
            "branch": "trhd", "title": "gcat", "copy": "pack", "member": "hikr",
            "loan": "trip", "fine": "lchg", "audit": "oaud", "staging": "tpch",
        },
        vocab={
            "branches": ["Cascade Basecamp", "Teton Outfitters", "Sierra North Hut", "Olympic Gear Post"],
            "districts": ["Cascades", "Rockies", "Sierras"],
            "categories": ["Mountaineering", "Backpacking", "SkiTour", "Kayak"],
            "titles": ["4-Season Dome Tent", "Avalanche Beacon Set", "Crampon Steel Pair", "Ultralight 65L Pack", "Subzero Down Bag", "Satellite Messenger"],
            "members": ["Callum Fraser", "Yuki Takahashi", "Sierra Gomez", "Bram DeVries", "Aisha Okafor", "Nolan Price"],
            "tiers": ["Guide", "Member", "DayPass"],
            "json_key": "season_rating",
            "json_vals": ["4season", "3season", "winter_exped"],
        },
    ),
    # =========================================================================
    # TOPOLOGY 7: telemetry_timeseries (5 train + 1 val)
    # =========================================================================
    _make_domain(
        "ocean_buoys", "train", "telemetry_timeseries", 0,
        "Deep-Ocean Meteorological Buoy Array",
        tables={
            "zone": "ocean_basins", "station": "mooring_buoys", "sensor": "buoy_sensors",
            "reading": "wave_telemetry", "calibration": "buoy_calibrations", "advisory": "storm_warnings",
            "audit": "buoy_audit_log", "staging": "telemetry_patch_tbl",
        },
        aliases={
            "zone": "bsn", "station": "buoy", "sensor": "snsr", "reading": "wave",
            "calibration": "bcal", "advisory": "strm", "audit": "baud", "staging": "wpch",
        },
        vocab={
            "zones": ["North Pacific", "Gulf Stream", "Bering Sea", "Southern Ocean"],
            "stations": ["NDBC-4601", "NDBC-4109", "BER-2204", "SO-7712", "PAC-5508"],
            "sensor_types": ["wave_height_m", "sst_celsius", "baro_hpa", "wind_knots"],
            "json_key": "telemetry_link",
            "json_vals": ["iridium", "goes_sat", "vhf_coastal"],
            "advisory_levels": ["watch", "advisory", "gale_warning"],
        },
    ),
    _make_domain(
        "seismic_network", "train", "telemetry_timeseries", 1,
        "Regional Borehole Seismic Monitoring",
        tables={
            "zone": "fault_zones", "station": "borehole_arrays", "sensor": "seismometers",
            "reading": "tremor_telemetry", "calibration": "gain_calibrations", "advisory": "quake_advisories",
            "audit": "seismic_audit_log", "staging": "tremor_patch_tbl",
        },
        aliases={
            "zone": "flt", "station": "arr", "sensor": "seis", "reading": "trem",
            "calibration": "gcal", "advisory": "quak", "audit": "saud", "staging": "tpch",
        },
        vocab={
            "zones": ["Cascadia Subduction", "Hayward Segment", "Wasatch Front", "New Madrid Zone"],
            "stations": ["BH-CAS01", "BH-HAY04", "BH-WAS02", "BH-NM08", "BH-CAS09"],
            "sensor_types": ["pga_gal", "pgv_cms", "mag_ml", "strain_nstr"],
            "json_key": "bedrock_type",
            "json_vals": ["granite", "basalt", "alluvium"],
            "advisory_levels": ["swarm_note", "felt_report", "shake_alert"],
        },
    ),
    _make_domain(
        "pv_microgrid_ops", "train", "telemetry_timeseries", 2,
        "Utility-Scale PV Microgrid Operations",
        tables={
            "zone": "feeder_zones", "station": "inverter_substations", "sensor": "string_meters",
            "reading": "solar_telemetry", "calibration": "inverter_calibrations", "advisory": "curtailment_alerts",
            "audit": "grid_audit_log", "staging": "solar_patch_tbl",
        },
        aliases={
            "zone": "fdr", "station": "sub", "sensor": "mtr", "reading": "sol",
            "calibration": "ical", "advisory": "curt", "audit": "gaud", "staging": "spch",
        },
        vocab={
            "zones": ["Mojave Feeder", "Sonoran Loop", "HighDesert Ring", "Valley Microgrid"],
            "stations": ["INV-MJ01", "INV-SN03", "INV-HD02", "INV-VL06", "INV-MJ05"],
            "sensor_types": ["ac_kw", "irradiance_wm2", "dc_volts", "bess_soc_pct"],
            "json_key": "tracker_mode",
            "json_vals": ["single_axis", "fixed_tilt", "bifacial"],
            "advisory_levels": ["ramp_notice", "volt_var", "curtailment"],
        },
    ),
    _make_domain(
        "glacier_hydrology", "train", "telemetry_timeseries", 3,
        "Alpine Glacier Melt & Watershed Telemetry",
        tables={
            "zone": "alpine_watersheds", "station": "ablation_stations", "sensor": "melt_gauges",
            "reading": "runoff_telemetry", "calibration": "probe_calibrations", "advisory": "flood_watches",
            "audit": "hydro_audit_log", "staging": "runoff_patch_tbl",
        },
        aliases={
            "zone": "wshd", "station": "abl", "sensor": "gaug", "reading": "rnff",
            "calibration": "pcal", "advisory": "fld", "audit": "haud", "staging": "rpch",
        },
        vocab={
            "zones": ["Rhone Glacier", "Columbia Icefield", "Nisqually Basin", "Jotunheimen Valley"],
            "stations": ["GL-RH01", "GL-CI03", "GL-NQ02", "GL-JT05", "GL-RH04"],
            "sensor_types": ["discharge_m3s", "albedo_idx", "snow_depth_cm", "water_temp_c"],
            "json_key": "elevation_band",
            "json_vals": ["terminus", "accumulation", "moraine"],
            "advisory_levels": ["melt_surge", "moraine_watch", "glof_warning"],
        },
    ),
    _make_domain(
        "air_quality_grid", "train", "telemetry_timeseries", 4,
        "Metropolitan Air Quality Monitoring Grid",
        tables={
            "zone": "air_districts", "station": "rooftop_stations", "sensor": "particulate_monitors",
            "reading": "aqi_telemetry", "calibration": "zero_calibrations", "advisory": "smog_advisories",
            "audit": "aqi_audit_log", "staging": "aqi_patch_tbl",
        },
        aliases={
            "zone": "dist", "station": "roof", "sensor": "pmon", "reading": "aqi",
            "calibration": "zcal", "advisory": "smog", "audit": "aaud", "staging": "apch",
        },
        vocab={
            "zones": ["Harbor Basin", "Inland Valley", "Downtown Core", "Foothill Corridor"],
            "stations": ["AQ-HB01", "AQ-IV04", "AQ-DT02", "AQ-FH07", "AQ-HB06"],
            "sensor_types": ["pm25_ugm3", "ozone_ppb", "no2_ppb", "pm10_ugm3"],
            "json_key": "intake_class",
            "json_vals": ["fem_beta", "optical_laser", "chemilum"],
            "advisory_levels": ["moderate_note", "sensitive_alert", "spare_the_air"],
        },
    ),
    # =========================================================================
    # TOPOLOGY 8: tournament_schedule (5 train + 1 val)
    # =========================================================================
    _make_domain(
        "esports_tournaments", "train", "tournament_schedule", 0,
        "Global Esports Championship Circuit",
        tables={
            "league": "esports_circuits", "team": "esports_orgs", "player": "pro_players",
            "venue": "arena_stages", "match": "bracket_matches", "stat": "map_stats",
            "penalty": "disciplinary_fines", "audit": "match_audit_log", "staging": "match_patch_tbl",
        },
        aliases={
            "league": "circ", "team": "org", "player": "plr", "venue": "arna",
            "match": "mtch", "stat": "mstat", "penalty": "pen", "audit": "eaud", "staging": "mpch",
        },
        vocab={
            "leagues": ["Pacific Masters", "EMEA Championship", "Americas Open"],
            "teams": ["Valkyrie Five", "Neon Foxes", "Iron Pulse", "Solaris Gaming", "Kodiak Esports", "Zephyr Squad"],
            "players": ["Kairo", "Nyx", "Vexel", "Sora", "Mako", "Zeph", "Riven", "Taro"],
            "roles": ["IGL", "Entry", "Support", "Sniper"],
            "venues": ["Seoul Dome", "Berlin Studio", "Austin Arena", "Tokyo Hall"],
            "json_key": "patch_ver",
            "json_vals": ["14.2", "14.4", "14.6"],
            "penalty_types": ["late_checkin", "pause_abuse", "roster_lock"],
        },
    ),
    _make_domain(
        "chess_olympiad", "train", "tournament_schedule", 1,
        "International Chess Olympiad",
        tables={
            "league": "olympiad_sections", "team": "national_squads", "player": "grandmasters",
            "venue": "match_halls", "match": "board_games", "stat": "ply_metrics",
            "penalty": "arbiter_rulings", "audit": "board_audit_log", "staging": "board_patch_tbl",
        },
        aliases={
            "league": "sec", "team": "sqd", "player": "gm", "venue": "hall",
            "match": "game", "stat": "ply", "penalty": "arb", "audit": "caud", "staging": "gpch",
        },
        vocab={
            "leagues": ["Open Section", "Womens Section", "Rapid Cup"],
            "teams": ["Nordic Union", "Danube Four", "Andes Masters", "Baltic Knights", "Rhine Chess", "Iberian Rook"],
            "players": ["GM Petrov", "GM Lindqvist", "GM Morales", "GM Banerjee", "GM Sato", "GM Koval", "GM Haddad", "GM Novak"],
            "roles": ["Board1", "Board2", "Board3", "Reserve"],
            "venues": ["Budapest Hall A", "Chennai Pavilion", "Tromso Center", "Batumi Expo"],
            "json_key": "opening_eco",
            "json_vals": ["B90_Sicilian", "C65_RuyLopez", "D37_QGD"],
            "penalty_types": ["clock_forfeit", "phone_violation", "draw_offer_err"],
        },
    ),
    _make_domain(
        "robotics_league", "train", "tournament_schedule", 2,
        "Autonomous Student Robotics League",
        tables={
            "league": "robot_divisions", "team": "robotics_clubs", "player": "student_drivers",
            "venue": "field_arenas", "match": "alliance_matches", "stat": "auton_scores",
            "penalty": "safety_penalties", "audit": "arena_audit_log", "staging": "alliance_patch_tbl",
        },
        aliases={
            "league": "rdiv", "team": "club", "player": "drvr", "venue": "fld",
            "match": "allm", "stat": "autn", "penalty": "spen", "audit": "raud", "staging": "apch",
        },
        vocab={
            "leagues": ["Galileo Division", "Newton Division", "Curie Division"],
            "teams": ["Gearheads 404", "Torque Titans", "Servo Sparks", "Hydra Bots", "Mecha Owls", "Cobalt Gears"],
            "players": ["Maya R", "Ethan K", "Zara M", "Leo T", "Aiden C", "Chloe P", "Samir H", "Nora B"],
            "roles": ["Driver", "Operator", "Coach", "Scout"],
            "venues": ["Detroit Field 1", "Houston Dome 2", "Boston Gym", "SanJose Expo"],
            "json_key": "drivetrain",
            "json_vals": ["swerve", "mecanum", "tank_6wd"],
            "penalty_types": ["frame_perimeter", "bumper_contact", "pinning_5sec"],
        },
    ),
    _make_domain(
        "sailing_regatta", "train", "tournament_schedule", 3,
        "Offshore Sailing Regatta Series",
        tables={
            "league": "yacht_classes", "team": "racing_syndicates", "player": "crew_sailors",
            "venue": "harbor_courses", "match": "fleet_heats", "stat": "leg_timings",
            "penalty": "protest_rulings", "audit": "regatta_audit_log", "staging": "heat_patch_tbl",
        },
        aliases={
            "league": "ycls", "team": "synd", "player": "sail", "venue": "crse",
            "match": "heat", "stat": "leg", "penalty": "prot", "audit": "gaud", "staging": "hpch",
        },
        vocab={
            "leagues": ["FOIL-50 Class", "TP52 Offshore", "J70 OneDesign"],
            "teams": ["Albatross Racing", "Tradewind Syndicate", "Fjord Foils", "Southern Cross", "Biscay Sails", "Aegean Wind"],
            "players": ["Skipper Holm", "Tactician Silva", "Grinder Ross", "Trimmer Cho", "Bowman Patel", "Helm Laurent", "Navigator Bell", "FlightCtrl Kim"],
            "roles": ["Helmsman", "Tactician", "Trimmer", "Bowman"],
            "venues": ["Auckland Sound", "Cowes Solent", "Newport Bay", "Palma Course"],
            "json_key": "sail_config",
            "json_vals": ["jib_heavy", "code_zero", "spinnaker_a2"],
            "penalty_types": ["port_starboard", "mark_touch", "ocs_start"],
        },
    ),
    _make_domain(
        "cycling_stage_race", "train", "tournament_schedule", 4,
        "Pro Road Cycling Stage Race",
        tables={
            "league": "cycling_tours", "team": "pro_squads", "player": "pro_riders",
            "venue": "mountain_stages", "match": "team_duels", "stat": "climb_splits",
            "penalty": "commissaire_fines", "audit": "tour_audit_log", "staging": "duel_patch_tbl",
        },
        aliases={
            "league": "tour", "team": "psqd", "player": "ridr", "venue": "stge",
            "match": "duel", "stat": "clmb", "penalty": "comm", "audit": "taud", "staging": "dpch",
        },
        vocab={
            "leagues": ["Alpine Tour", "Pyrenees Grand", "Flanders Classic"],
            "teams": ["Veloce Pro", "Boreal Cycling", "Granite Peloton", "Mistral Team", "Dolomite Riders", "Summit Aero"],
            "players": ["Vermeulen", "Castellano", "Moreau", "Kowalski", "Lindgren", "Takahashi", "DeLuca", "OConnor"],
            "roles": ["GC_Leader", "Climber", "Sprinter", "Domestique"],
            "venues": ["Col du Galibier", "Stelvio Pass", "Mont Ventoux", "Alpe Stage"],
            "json_key": "bike_setup",
            "json_vals": ["aero_tt", "light_climb", "cobble_28c"],
            "penalty_types": ["sticky_bottle", "drafting_car", "irregular_sprint"],
        },
    ),
    # =========================================================================
    # 10 COMPLETELY HELD-OUT VALIDATION DOMAINS (covering ALL 8 topologies!)
    # =========================================================================
    _make_domain(
        "geothermal_wells", "val", "star_ops", 0,
        "Geothermal Steamfield Wellhead Operations",
        tables={
            "site": "steam_fields", "unit": "production_wells", "staff": "reservoir_engineers",
            "event": "well_interventions", "log": "enthalpy_tests", "audit": "steam_audit_log",
            "staging": "well_patch_tbl",
        },
        aliases={
            "site": "stmf", "unit": "well", "staff": "reng", "event": "intv",
            "log": "enth", "audit": "waud", "staging": "wpch",
        },
        vocab={
            "site_names": ["Geysers North", "Reykjanes Field", "Taupo Caldera", "Larderello Ridge", "Salton Basin"],
            "regions": ["VolcanicN", "RiftZone", "BasinS"],
            "unit_prefix": "GW",
            "unit_models": ["Flash-Binary", "DrySteam-Deep", "Reinjection-HP", "Slimhole-Test"],
            "staff_names": ["Katrin Jonsdottir", "Matteo Conti", "Tama Wiremu", "Claire Benson", "Riku Sato", "David Alvarez"],
            "staff_roles": ["Reservoir Lead", "Wellhead Tech", "Geochemist"],
            "categories": ["AcidWash", "ScaleMill", "ValveSwap", "LoggingRun"],
            "metric_label": "steam_tons_hr",
            "score_label": "enthalpy_kjkg",
            "cost_label": "rig_cost_usd",
            "json_key": "brine_chem",
            "json_vals": ["silica_high", "low_ncg", "hypersaline", "neutral"],
            "log_types": ["pressure", "silica_scale", "h2s_gas", "flow_meter"],
        },
    ),
    _make_domain(
        "patent_annuities", "val", "marketplace_billing", 1,
        "Global Patent Annuity & Renewal Management",
        tables={
            "account": "ip_applicants", "plan": "renewal_retainers", "invoice": "annuity_notices",
            "line_item": "filing_fees", "payment": "office_remittances", "credit": "fee_refunds",
            "dispute": "docket_escalations", "audit": "annuity_audit_log", "staging": "annuity_patch_tbl",
        },
        aliases={
            "account": "appl", "plan": "rret", "invoice": "annu", "line_item": "ffee",
            "payment": "orem", "credit": "frfd", "dispute": "dckt", "audit": "iaud", "staging": "apch",
        },
        vocab={
            "accounts": ["Quantum Photonics", "Bionic MedTech", "AeroGrid Corp", "Catalyst Chem", "Veridian Semi", "Lumina Optics"],
            "segments": ["LargeEntity", "SmallEntity", "MicroEntity"],
            "plans": ["EP-Validation", "PCT-National", "US-Utility", "GlobalPortfolio"],
            "charge_types": ["official_fee", "agent_charge", "translation_fee", "late_surcharge"],
            "methods": ["swift_wire", "deposit_acct", "ach"],
            "json_key": "jurisdiction",
            "json_vals": ["USPTO", "EPO", "JPO"],
            "dispute_reasons": ["lapse_grace", "entity_status", "fx_variance", "duplicate_docket"],
        },
    ),
    _make_domain(
        "postal_airmail", "val", "graph_dispatch", 2,
        "Regional Postal Airmail Feeder Dispatch",
        tables={
            "hub": "airmail_hubs", "corridor": "air_lanes", "vehicle": "cargo_turboprops",
            "dispatch": "mail_sorties", "checkpoint": "ramp_scans", "alert": "weather_holds",
            "audit": "airmail_audit_log", "staging": "sortie_patch_tbl",
        },
        aliases={
            "hub": "ahub", "corridor": "alane", "vehicle": "prop", "dispatch": "sort",
            "checkpoint": "ramp", "alert": "whld", "audit": "paud", "staging": "spch",
        },
        vocab={
            "hub_names": ["Anchorage Sort Hub", "Memphis Feeder", "Reykjavik Airpost", "Fargo Mail Ramp", "Boise Regional", "Juneau Coastal"],
            "zones": ["ArcticRing", "PlainsNet", "CoastalNet"],
            "vehicle_prefix": "PROP",
            "vehicle_classes": ["Cessna-408", "ATR-72F", "Caravan-208"],
            "service_types": ["PriorityMail", "ExpressPouch", "RuralLift", "NightTrunk"],
            "json_key": "runway_class",
            "json_vals": ["paved_ils", "gravel_strip", "short_field"],
            "alert_codes": ["icing_hold", "crosswind", "ramp_congestion", "bag_overflow"],
        },
    ),
    _make_domain(
        "sleep_polysomnography", "val", "clinical_experiment", 3,
        "Clinical Sleep Lab Polysomnography Studies",
        tables={
            "study": "sleep_protocols", "center": "sleep_centers", "subject": "sleep_patients",
            "visit": "overnight_sessions", "assay": "epoch_metrics", "adverse": "apnea_alerts",
            "amendment": "scoring_revisions", "audit": "sleep_audit_log", "staging": "epoch_patch_tbl",
        },
        aliases={
            "study": "sprot", "center": "sctr", "subject": "spat", "visit": "sess",
            "assay": "epch", "adverse": "apna", "amendment": "srev", "audit": "saud", "staging": "ep_stg",
        },
        vocab={
            "studies": ["CPAP-TITR-24", "REM-BEHAV-24", "CIRCAD-25", "INSOM-CBT-25"],
            "arms": ["ShamMask", "AutoCPAP", "BiPAP"],
            "centers": ["Nordic Sleep Inst", "Bayside NeuroSleep", "Alpine Somnology", "Midtown Sleep Clinic", "Harbor Pulmonary"],
            "countries": ["US", "SE", "CA"],
            "assay_types": ["AHI_Index", "REM_Pct", "SpO2_Nadir", "Latency_Min"],
            "json_key": "montage_type",
            "json_vals": ["aasm_full", "home_type2", "split_night"],
            "event_grades": ["desat_mild", "arousal_cluster", "severe_hypoxia"],
        },
    ),
    _make_domain(
        "artisan_distillery", "val", "supply_batch", 4,
        "Single-Malt Artisan Distillery & Rickhouse",
        tables={
            "vendor": "maltster_mills", "material": "grain_bills", "facility": "rickhouses",
            "batch": "cask_batches", "inspection": "proof_checks", "shipment": "case_dispatches",
            "ship_item": "bottle_items", "audit": "cask_audit_log", "staging": "cask_patch_tbl",
        },
        aliases={
            "vendor": "mltr", "material": "grn", "facility": "rick", "batch": "cask",
            "inspection": "prf", "shipment": "cshp", "ship_item": "btl", "audit": "daud", "staging": "kpch",
        },
        vocab={
            "vendors": ["Islay Floor Maltings", "Speyside Grain Co", "Kentucky Heritage Mill", "Tasmania Barley", "Oregon Rye Guild"],
            "origins": ["UK", "US", "AU"],
            "materials": ["Peated-Malted", "Golden-Promise", "Heirloom-Rye", "Unmalted-Barley"],
            "facilities": ["Rickhouse-North", "Dunnage-Floor", "Sherry-Vault", "Bottling-Hall"],
            "json_key": "oak_finish",
            "json_vals": ["ex_bourbon", "oloroso_sherry", "virgin_oak"],
            "inspectors": ["DIST-1", "DIST-2", "DIST-3", "DIST-4"],
        },
    ),
    _make_domain(
        "art_print_lending", "val", "catalog_circulation", 0,
        "Municipal Art Print & Lithograph Lending",
        tables={
            "branch": "art_depots", "title": "print_editions", "copy": "framed_prints",
            "member": "art_borrowers", "loan": "print_loans", "fine": "frame_fees",
            "audit": "print_audit_log", "staging": "print_patch_tbl",
        },
        aliases={
            "branch": "adep", "title": "edit", "copy": "frm", "member": "borr",
            "loan": "plon", "fine": "ffee", "audit": "aaud", "staging": "ppch",
        },
        vocab={
            "branches": ["Civic Print Gallery", "Harbor Art Annex", "Northside Studio", "Midtown Frame Vault"],
            "districts": ["ArtsDist", "Harbor", "Midtown"],
            "categories": ["Lithograph", "Woodblock", "Etching", "Screenprint"],
            "titles": ["Solstice Harbor III", "Red Cedar Study", "Geometric Nocturne", "Bridge at Dawn", "Botanical Plate 14", "Monolith Etching"],
            "members": ["Sonia Morales", "Henrik Lind", "Amara Osei", "Daniela Conti", "Trevor Shaw", "Kei Watanabe"],
            "tiers": ["Patron", "Resident", "Educator"],
            "json_key": "glazing_spec",
            "json_vals": ["museum_acrylic", "uv_glass", "unframed_folio"],
        },
    ),
    _make_domain(
        "volcano_gas_monitors", "val", "telemetry_timeseries", 1,
        "Volcanic Plume Gas & Deformation Telemetry",
        tables={
            "zone": "volcanic_arcs", "station": "crater_stations", "sensor": "gas_spectrometers",
            "reading": "plume_telemetry", "calibration": "span_calibrations", "advisory": "eruption_advisories",
            "audit": "plume_audit_log", "staging": "plume_patch_tbl",
        },
        aliases={
            "zone": "varc", "station": "crtr", "sensor": "spec", "reading": "plum",
            "calibration": "scal", "advisory": "erup", "audit": "vaud", "staging": "ppch",
        },
        vocab={
            "zones": ["Kilauea Rift", "Etna Summit", "Sakurajima Arc", "Campi Flegrei"],
            "stations": ["VL-KIL01", "VL-ETN04", "VL-SAK02", "VL-CF07", "VL-KIL05"],
            "sensor_types": ["so2_tpd", "co2_ppm", "tilt_urad", "rsam_counts"],
            "json_key": "power_pack",
            "json_vals": ["solar_li", "fuel_cell", "wind_hybrid"],
            "advisory_levels": ["green_normal", "yellow_advisory", "orange_watch"],
        },
    ),
    _make_domain(
        "archery_championship", "val", "tournament_schedule", 2,
        "World Target Archery Championship",
        tables={
            "league": "archery_divisions", "team": "national_archers", "player": "archery_athletes",
            "venue": "target_ranges", "match": "elimination_duels", "stat": "end_scores",
            "penalty": "judge_penalties", "audit": "range_audit_log", "staging": "duel_patch_tbl",
        },
        aliases={
            "league": "adiv", "team": "natl", "player": "arch", "venue": "rng",
            "match": "edul", "stat": "ends", "penalty": "jdg", "audit": "raud", "staging": "dpch",
        },
        vocab={
            "leagues": ["Recurve 70m", "Compound 50m", "Barebow Indoor"],
            "teams": ["Seoul Quiver", "Alpine Bowmen", "Bavaria Recurve", "Solstice Archers", "Nordic Fletch", "Andean Target"],
            "players": ["Kim Min-Jae", "Elena Vogel", "Liam Fraser", "Sofia Ortega", "Haruto Sato", "Chloe Dubois", "Marek Zielinski", "Anika Verma"],
            "roles": ["Anchor", "Lead", "Middle", "Alternate"],
            "venues": ["Yankton Field", "Antalya Range", "Berlin Maifeld", "Gwangju Stadium"],
            "json_key": "bow_class",
            "json_vals": ["recurve_ol", "compound_50", "barebow_std"],
            "penalty_types": ["time_arrow", "line_fault", "equipment_fail"],
        },
    ),
    _make_domain(
        "aquarium_life_support", "val", "star_ops", 3,
        "Public Aquarium Life-Support Engineering",
        tables={
            "site": "exhibit_wings", "unit": "filtration_skids", "staff": "aquarists",
            "event": "water_changes", "log": "chemistry_checks", "audit": "lss_audit_log",
            "staging": "change_patch_tbl",
        },
        aliases={
            "site": "wing", "unit": "skid", "staff": "aqur", "event": "wchg",
            "log": "chem", "audit": "laud", "staging": "wpch",
        },
        vocab={
            "site_names": ["Kelp Forest Hall", "Open Ocean Tank", "Deep Reef Gallery", "Estuary Pavilion", "Polar Penguin Bay"],
            "regions": ["SaltwaterN", "TropicalS", "ColdwaterW"],
            "unit_prefix": "LSS",
            "unit_models": ["Ozone-Tower", "SandFilter-HP", "Protein-Skimmer", "Chiller-Loop"],
            "staff_names": ["Marina Lopes", "Gavin Reid", "Hina Watanabe", "Omar Farooq", "Tessa Lind", "Colin Walsh"],
            "staff_roles": ["LSS Engineer", "Senior Aquarist", "Water Chemist"],
            "categories": ["Backwash", "OzoneDose", "SalinityAdj", "UVLampSwap"],
            "metric_label": "flow_m3_hr",
            "score_label": "orp_mv_score",
            "cost_label": "reagent_cost",
            "json_key": "habitat_zone",
            "json_vals": ["pelagic", "coral_warm", "polar_cold", "estuarine"],
            "log_types": ["ammonia", "nitrate", "dissolved_o2", "ph_alk"],
        },
    ),
    _make_domain(
        "freight_rail_billing", "val", "marketplace_billing", 4,
        "Intermodal Railcar Demurrage & Billing",
        tables={
            "account": "shipper_accounts", "plan": "rail_contracts", "invoice": "carload_invoices",
            "line_item": "demurrage_items", "payment": "freight_settlements", "credit": "detention_waivers",
            "dispute": "carload_claims", "audit": "railbill_audit_log", "staging": "carload_patch_tbl",
        },
        aliases={
            "account": "shpr", "plan": "rcon", "invoice": "clod", "line_item": "demr",
            "payment": "fset", "credit": "waiv", "dispute": "clm", "audit": "raud", "staging": "cpch",
        },
        vocab={
            "accounts": ["Heartland Grain Co", "Timberline Mills", "Midcontinent Steel", "Gulf Petrochem", "Cascade Paper", "Prairie Potash"],
            "segments": ["UnitTrain", "Carload", "Intermodal"],
            "plans": ["AnnualVolume", "SpotTariff", "PrivateCar", "DedicatedLoop"],
            "charge_types": ["linehaul_fee", "demurrage_day", "fuel_surcharge", "switch_fee"],
            "methods": ["edi_ach", "wire", "rail_clearing"],
            "json_key": "car_type",
            "json_vals": ["covered_hopper", "tank_car", "well_car"],
            "dispute_reasons": ["constructive_place", "weather_waiver", "bunching_delay", "scale_weight"],
        },
    ),
)


def get_domains(split: str | None = None) -> list[DomainSpec]:
    if split is None or split == "all":
        return list(DOMAINS)
    return [d for d in DOMAINS if d.split == split]
