import os
import json
import re
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

KEY_MAP = {
    "Ability & Aptitude": "A",
    "Competencies": "C",
    "Development & 360": "D",
    "Knowledge & Skills": "K",
    "Personality & Behavior": "P",
    "Biodata & Situational Judgment": "B",
    "Simulations": "S"
}

def format_languages(langs):
    if not langs:
        return "—"
    if len(langs) <= 4:
        return ", ".join(langs)
    return ", ".join(langs[:4]) + f" (+{len(langs) - 4} more)"

def clean_duration(duration_str, duration_raw_str):
    if duration_str and duration_str.strip():
        val = duration_str.strip()
        # If it is just a number, add minutes
        if val.isdigit():
            return f"{val} minutes"
        return val
    
    if duration_raw_str and duration_raw_str.strip():
        # Search for a number in duration_raw
        match = re.search(r'(\d+)', duration_raw_str)
        if match:
            return f"{match.group(1)} minutes"
        if "max" in duration_raw_str.lower():
            match = re.search(r'max\s*(\d+)', duration_raw_str.lower())
            if match:
                return f"max {match.group(1)} minutes"
        if "variable" in duration_raw_str.lower():
            return "Variable"
        if "untimed" in duration_raw_str.lower():
            return "Untimed"

    return "—"

def infer_job_family(item):
    name = item.get("name", "").lower()
    description = item.get("description", "").lower()
    keys = item.get("keys", [])
    
    # Software Engineering & IT
    it_keywords = [
        "developer", "programming", "code", "coding", "software", "net", "java", "python", "c#", "c++", "sql",
        "aws", "docker", "angular", "react", "html", "css", "linux", "database", "git", "cloud", "scrum", "agile",
        "api", "networking", "xml", "json", "selenium"
    ]
    if any(k in name or k in description for k in it_keywords):
        return "Information Technology / Software Engineering"
        
    # Finance and Accounting
    finance_keywords = ["payable", "receivable", "accounting", "ledger", "finance", "audit", "tax", "banking", "invoice"]
    if any(k in name or k in description for k in finance_keywords):
        return "Finance & Accounting"

    # Customer Service and Sales
    sales_keywords = ["customer service", "contact center", "sales", "retail", "call center", "telemarketing", "support"]
    if any(k in name or k in description for k in sales_keywords):
        return "Customer Service & Sales"
        
    # Leadership and Management
    leader_keywords = ["leader", "management", "executive", "supervisor", "director", "manager", "trainee"]
    if any(k in name or k in description for k in leader_keywords):
        return "Leadership & Management"

    # Default based on keys
    if "Ability & Aptitude" in keys:
        return "Cognitive Ability / Graduate"
    
    return "General Professional"

def extract_skills_measured(item):
    description = item.get("description", "")
    skills = []
    # Simple rule based extraction
    matches = re.findall(r'(?:measures|covers|topics:)\s*([^.]+)', description, re.IGNORECASE)
    if matches:
        # Split by comma or "and"
        parts = re.split(r',|and', matches[0])
        skills = [p.strip() for p in parts if len(p.strip()) > 3]
    
    # Add default based on name
    name = item.get("name", "")
    if "Numerical" in name:
        skills.append("Numerical data interpretation")
    elif "Verbal" in name:
        skills.append("Reading comprehension")
    elif "Deductive" in name:
        skills.append("Logical deduction")
    elif "Inductive" in name:
        skills.append("Pattern recognition")
        
    return list(set(skills))[:8]

def extract_abilities_measured(item, test_types):
    if "A" not in test_types:
        return []
    
    name = item.get("name", "")
    abilities = []
    if "Numerical" in name:
        abilities.append("Mathematical reasoning")
    if "Verbal" in name:
        abilities.append("Verbal comprehension")
    if "Deductive" in name:
        abilities.append("Deductive logic")
    if "Inductive" in name:
        abilities.append("Abstract logical reasoning")
    if "Checking" in name:
        abilities.append("Error detection")
    if "Calculation" in name:
        abilities.append("Mental arithmetic")
    if "Spatial" in name:
        abilities.append("3D spatial rotation")
    if "Mechanical" in name:
        abilities.append("Mechanical principles understanding")
    if "G+" in name or "General Ability" in name:
        abilities.extend(["Numerical reasoning", "Deductive reasoning", "Inductive reasoning"])
        
    if not abilities:
        abilities.append("Cognitive ability")
        
    return list(set(abilities))

def extract_personality_traits(item, test_types):
    if "P" not in test_types:
        return []
    
    traits = []
    desc = item.get("description", "").lower()
    if "opq" in item.get("name", "").lower():
        traits.extend([
            "Influence", "Sociability", "Empathy", "Structure", "Adaptability",
            "Decisiveness", "Achieving", "Strategic thinking", "Teamwork"
        ])
    if "motivation" in item.get("name", "").lower():
        traits.extend(["Achievement drive", "Power/influence", "Commercial focus", "Affiliation"])
    
    if not traits:
        # Infer some generic ones
        traits.extend(["Workplace behaviors", "Professional conduct"])
        
    return traits

def extract_technical_skills(item, test_types):
    if "K" not in test_types and "S" not in test_types:
        return []
    
    name = item.get("name", "")
    tech = []
    
    # Specific tech items
    tech_map = {
        ".NET": ".NET Framework",
        "Java": "Java Programming",
        "Python": "Python Programming",
        "C++": "C++ Programming",
        "SQL": "SQL Databases",
        "AWS": "Amazon Web Services",
        "Docker": "Containerization",
        "Angular": "Frontend development",
        "Excel": "Spreadsheets",
        "Word": "Word Processing",
        "Linux": "Linux Systems",
        "Networking": "Computer Networks"
    }
    
    for key, val in tech_map.items():
        if key.lower() in name.lower():
            tech.append(val)
            
    if not tech:
        tech.append("Technical knowledge")
        
    return tech

def extract_cognitive_skills(item, test_types):
    if "A" not in test_types:
        return []
    
    name = item.get("name", "")
    cog = []
    if "Numerical" in name:
        cog.append("Numerical reasoning")
    if "Verbal" in name:
        cog.append("Verbal reasoning")
    if "Deductive" in name:
        cog.append("Deductive reasoning")
    if "Inductive" in name:
        cog.append("Inductive reasoning")
    if "G+" in name:
        cog.extend(["Numerical reasoning", "Verbal reasoning", "Logical reasoning"])
        
    if not cog:
        cog.append("General cognitive reasoning")
        
    return list(set(cog))

def main():
    workspace_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    source_path = os.path.join(workspace_root, "catalog", "catalog_raw.json")
    dest_path = os.path.join(workspace_root, "catalog", "catalog.json")

    logger.info("Initializing catalog cleaner...")

    if not os.path.exists(source_path):
        logger.error(f"Catalog raw data not found at {source_path}. Please run scraper.py first.")
        return

    with open(source_path, "r", encoding="utf-8") as f:
        raw_items = json.load(f, strict=False)

    logger.info(f"Loaded {len(raw_items)} raw items. Cleaning...")

    cleaned_items = []
    for item in raw_items:
        # Map keys to test type codes (comma-separated list of characters)
        keys_list = item.get("keys", [])
        mapped_types = []
        for key in keys_list:
            if key in KEY_MAP:
                mapped_types.append(KEY_MAP[key])
        
        # Deduplicate and sort
        mapped_types = sorted(list(set(mapped_types)))
        test_type = ",".join(mapped_types) if mapped_types else "K"

        # Build clean languages
        languages_list = item.get("languages", [])
        formatted_lang = format_languages(languages_list)

        # Build clean duration
        duration_clean = clean_duration(item.get("duration"), item.get("duration_raw"))

        # Infer other attributes
        job_family = infer_job_family(item)
        skills_measured = extract_skills_measured(item)
        abilities_measured = extract_abilities_measured(item, mapped_types)
        personality_traits = extract_personality_traits(item, mapped_types)
        technical_skills = extract_technical_skills(item, mapped_types)
        cognitive_skills = extract_cognitive_skills(item, mapped_types)

        # Collect tags
        tags = list(set([k.lower() for k in keys_list] + [l.lower() for l in item.get("job_levels", [])]))

        cleaned_item = {
            "name": item.get("name", "").strip(),
            "url": item.get("link", "").strip(),
            "description": item.get("description", "").strip(),
            "test type": test_type,  # Key with space
            "test_type": test_type, # Duplicate as test_type with underscore for safety
            "keys": keys_list,      # Original keys list
            "duration": duration_clean,
            "language": formatted_lang,  # Key with space (formatted string)
            "languages": languages_list, # Store raw list as well for programmatic filtering
            "job family": job_family,
            "skills measured": skills_measured,
            "abilities measured": abilities_measured,
            "personality traits": personality_traits,
            "technical skills": technical_skills,
            "cognitive skills": cognitive_skills,
            "tags": tags
        }
        cleaned_items.append(cleaned_item)

    with open(dest_path, "w", encoding="utf-8") as f:
        json.dump(cleaned_items, f, indent=2, ensure_ascii=False)

    logger.info(f"Cleaned catalog saved to {dest_path}. Count: {len(cleaned_items)}")

if __name__ == "__main__":
    main()
