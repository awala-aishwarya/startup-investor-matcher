
from pathlib import Path
import random
import pandas as pd

random.seed(42)

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DATA_DIR.mkdir(exist_ok=True)

# Sector-specific descriptions and investor theses
sectors = {
    "AI": [
        "AI agents for automating enterprise workflows",
        "Machine learning platform for predictive analytics",
        "Generative AI tools for customer support",
        "Computer vision solutions for industrial inspection",
        "AI-powered document processing for businesses"
    ],
    "FinTech": [
        "Digital lending platform for small businesses",
        "Automated investment and wealth management tools",
        "Secure digital payment infrastructure",
        "AI-powered fraud detection for financial institutions",
        "Personal finance and budgeting application"
    ],
    "HealthTech": [
        "Remote patient monitoring using wearable devices",
        "AI-assisted medical diagnosis platform",
        "Digital appointment and healthcare management system",
        "Personalized healthcare analytics platform",
        "Telemedicine platform for underserved communities"
    ],
    "EdTech": [
        "Personalized learning platform for students",
        "AI-powered tutoring and assessment tools",
        "Online professional skill development platform",
        "Interactive STEM education application",
        "Learning management software for schools"
    ],
    "CleanTech": [
        "Solar energy monitoring and optimization platform",
        "Electric vehicle charging infrastructure",
        "Smart waste management and recycling solutions",
        "Carbon emission tracking software",
        "Energy-efficient solutions for manufacturing"
    ],
    "AgriTech": [
        "Precision farming using satellite imagery",
        "AI-powered crop disease detection",
        "Digital marketplace connecting farmers and buyers",
        "Smart irrigation and water management systems",
        "Agricultural supply chain analytics platform"
    ],
    "SaaS": [
        "Cloud-based enterprise resource planning software",
        "Customer relationship management platform",
        "Automated human resource management tools",
        "Business intelligence and reporting software",
        "Collaborative project management platform"
    ],
    "E-commerce": [
        "Online marketplace for sustainable products",
        "Personalized product recommendation platform",
        "Inventory management for online retailers",
        "Direct-to-consumer commerce infrastructure",
        "Last-mile delivery optimization for retailers"
    ]
}

theses = {
    "AI": "Investing in machine learning, generative AI, intelligent automation and enterprise AI applications.",
    "FinTech": "Supporting digital payments, lending, financial inclusion and innovative financial services.",
    "HealthTech": "Investing in digital healthcare, medical technology, diagnostics and patient care solutions.",
    "EdTech": "Supporting personalized education, digital learning and workforce skill development.",
    "CleanTech": "Investing in renewable energy, sustainability, electric mobility and climate technology.",
    "AgriTech": "Supporting precision agriculture, farming technology and agricultural supply chains.",
    "SaaS": "Investing in scalable cloud software, enterprise productivity and business automation.",
    "E-commerce": "Supporting digital commerce, online marketplaces, retail technology and logistics."
}

locations = [
    "Hyderabad", "Bengaluru", "Mumbai",
    "Delhi", "Pune", "Chennai"
]

stages = ["Pre-Seed", "Seed", "Series A"]

# All funding amounts are in INR.
funding_ranges = {
    "Pre-Seed": (1000000, 5000000),
    "Seed": (5000000, 20000000),
    "Series A": (20000000, 80000000)
}

# Generate 40 unique startups
startups = []

for sector, descriptions in sectors.items():
    for description in descriptions:
        startup_id = len(startups) + 1
        stage = random.choice(stages)
        low, high = funding_ranges[stage]

        startups.append({
            "startup_id": f"S{startup_id:03d}",
            "startup_name": f"{sector} Venture {startup_id}",
            "sector": sector,
            "stage": stage,
            "location": random.choice(locations),
            "ask_amount": random.randrange(
                low, high + 1, 500000
            ),
            "description": description
        })

# Generate 25 unique investors
investors = []
sector_names = list(sectors.keys())

for i in range(25):
    sector = sector_names[i % len(sector_names)]
    stage = stages[(i // len(sector_names)) % len(stages)]
    low, high = funding_ranges[stage]

    investors.append({
        "investor_id": f"I{i + 1:03d}",
        "investor_name": f"{sector} Capital {i + 1}",
        "sector_focus": sector,
        "stage": stage,
        "check_size": random.randrange(
            low, high + 1, 500000
        ),
        "geography": random.choice(
            locations + ["India", "India", "India"]
        ),
        "thesis": theses[sector]
    })

startup_df = pd.DataFrame(startups)
investor_df = pd.DataFrame(investors)

# Introduce intentional data quality issues
startup_df["ask_amount"] = startup_df["ask_amount"].astype(object)
investor_df["check_size"] = investor_df["check_size"].astype(object)

startup_df.loc[0, "sector"] = "  ai "
startup_df.loc[2, "stage"] = startup_df.loc[2, "stage"].lower()
startup_df.loc[4, "location"] = "  hyderabad "
startup_df.loc[6, "description"] = None
startup_df.loc[8, "ask_amount"] = (
    f"₹{startup_df.loc[8, 'ask_amount']:,}"
)
startup_df.loc[10, "sector"] = "fintech "
startup_df.loc[12, "location"] = None
startup_df.loc[14, "ask_amount"] = None

investor_df.loc[0, "sector_focus"] = " ai "
investor_df.loc[2, "stage"] = investor_df.loc[2, "stage"].upper()
investor_df.loc[4, "geography"] = " india "
investor_df.loc[6, "thesis"] = None
investor_df.loc[8, "check_size"] = (
    f"INR {investor_df.loc[8, 'check_size']:,}"
)
investor_df.loc[10, "geography"] = None
investor_df.loc[12, "check_size"] = None

# Add duplicate records
startup_df = pd.concat(
    [startup_df, startup_df.iloc[[1, 5]]],
    ignore_index=True
)

investor_df = pd.concat(
    [investor_df, investor_df.iloc[[1]]],
    ignore_index=True
)

# Save raw datasets
startup_df.to_csv(DATA_DIR / "startups.csv", index=False)
investor_df.to_csv(DATA_DIR / "investors.csv", index=False)

print("Synthetic datasets generated successfully!")
print(f"Startup records: {len(startup_df)}")
print(f"Investor records: {len(investor_df)}")
print(f"Files saved in: {DATA_DIR}")
