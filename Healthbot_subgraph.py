from langgraph.graph import StateGraph,START,END
from typing import TypedDict,Annotated
from langchain_core.messages import BaseMessage,HumanMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph.message import add_messages
from langchain_openai import ChatOpenAI
import pandas as pd
import numpy as np
import ast

from typing import TypedDict, Any, List, Dict
from langgraph.graph import StateGraph, END
from dotenv import load_dotenv
import os
import sqlite3

load_dotenv()
from dotenv import find_dotenv
print(find_dotenv())

df = pd.read_csv("data/Virtue Foundation Ghana v0.3 - Sheet1.csv")

################constants#############

EQUIPMENT_KEYWORDS = [
    "x-ray", "xray", "ct scan", "mri", "ultrasound", "oxygen",
    "ventilator", "incubator", "dialysis machine", "laboratory",
    "ambulance", "ecg", "defibrillator", "theatre", "operating room"
]

PROCEDURE_KEYWORDS = [
    "surgery", "operation", "delivery", "maternity", "dialysis",
    "vaccination", "immunization", "screening", "endoscopy",
    "laboratory test", "diagnosis", "treatment"
]

CAPABILITY_KEYWORDS = [
    "icu", "nicu", "emergency", "trauma", "inpatient", "outpatient",
    "24 hour", "24-hour", "specialist", "pediatric", "obstetric",
    "cardiology", "renal", "maternal", "surgical care"
]

SERVICE_RULES = {
    "dialysis": ["dialysis", "renal"],
    "icu": ["icu"],
    "emergency": ["emergency", "trauma"],
    "maternity": ["maternity", "delivery", "maternal", "obstetric"],
    "surgery": ["surgery", "operation", "surgical care"],
    "cardiology": ["cardiology", "cardiac"],
}

##########-------utility_functions------############


def parse_list_column(value):
    if isinstance(value, list):
        return value
    
    if pd.isna(value):
        return []
    
    try:
        parsed = ast.literal_eval(str(value))   # converts value to string
        
        if isinstance(parsed, list):
            return parsed
        return [str(parsed)]
    except:
        return [str(value)]
    

def combine_text(row):
    parts = []

    for col in ["description", "procedure", "equipment", "capability", "specialties"]:
        if col in row:
            value = row[col]

            if isinstance(value, list):
                parts.extend([str(x) for x in value])
            elif pd.notna(value):
                parts.append(str(value))

    return " ".join(parts)


def extract_keywords(text, keywords):
    text = str(text).lower()
    found = []

    for keyword in keywords:
        if keyword in text:
            found.append(keyword)

    return list(set(found))

def has_any(items, keywords):
    text = " ".join([str(x).lower() for x in items])
    return any(keyword in text for keyword in keywords)

def verify_facility(row):
    warnings = []

    equipment = row.get("extracted_equipment", [])
    procedure = row.get("extracted_procedure", [])
    capability = row.get("extracted_capability", [])
    specialties = row.get("specialties", [])
    doctors = row.get("numberDoctors", 0)

    # Dialysis check
    if has_any(procedure + capability, ["dialysis", "renal"]):
        if not has_any(equipment, ["dialysis machine"]):
            warnings.append("Dialysis/renal care mentioned but dialysis machine not found.")

    # ICU check
    if has_any(capability, ["icu"]):
        if not has_any(equipment, ["oxygen", "ventilator"]):
            warnings.append("ICU mentioned but oxygen/ventilator not found.")

    # Surgery check
    if has_any(procedure + capability, ["surgery", "operation", "surgical care"]):
        if doctors < 3:
            warnings.append("Surgery mentioned but number of doctors is less than 3.")

    # Emergency check
    if has_any(capability, ["emergency", "trauma"]):
        if not has_any(specialties, ["emergencyMedicine"]):
            warnings.append("Emergency/trauma care mentioned but emergencyMedicine specialty not found.")

    # Maternity check
    if has_any(procedure + capability, ["delivery", "maternity", "maternal", "obstetric"]):
        if not has_any(equipment, ["incubator"]) and not has_any(specialties, ["gynecologyAndObstetrics"]):
            warnings.append("Maternity/delivery mentioned but incubator or gynecologyAndObstetrics specialty not found.")

    return warnings
    

def facility_has_service(row, keywords):
    combined = []

    combined += row.get("extracted_equipment", [])
    combined += row.get("extracted_procedure", [])
    combined += row.get("extracted_capability", [])
    combined += row.get("specialties", [])

    text = " ".join([str(x).lower() for x in combined])

    return any(keyword.lower() in text for keyword in keywords)



######################----------nodes---------######################
def upload_node(state):
    state["logs"].append("Upload node completed: Dataset is available in state.")
    return state

def cleaning_node(state):
    df = state["df"].copy()

    list_columns = ["specialties", "procedure", "equipment", "capability"]

    for col in list_columns:
        if col in df.columns:
            df[col] = df[col].apply(parse_list_column)

    numeric_columns = ["numberDoctors", "capacity", "area"]

    for col in numeric_columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int) #If a value cannot be converted to a number, replace it with NaN instead of raising an error.
#fillna replaces evry NaN to 0
    df = df.fillna("") #This line fills every remaining missing value (NaN) in the entire DataFrame with an empty string ("").

    state["cleaned_df"] = df
    state["logs"].append("Cleaning node completed: list columns and numeric columns cleaned.")

    return state

def text_combination_node(state):
    df = state["cleaned_df"].copy()

    df["combined_medical_text"] = df.apply(combine_text, axis=1)

    state["cleaned_df"] = df
    state["logs"].append("Text combination node completed: combined_medical_text created.")

    return state

def extraction_node(state):
    df = state["cleaned_df"].copy()

    df["extracted_equipment"] = df["combined_medical_text"].apply(
        lambda text: extract_keywords(text, EQUIPMENT_KEYWORDS)
    )

    df["extracted_procedure"] = df["combined_medical_text"].apply(
        lambda text: extract_keywords(text, PROCEDURE_KEYWORDS)
    )

    df["extracted_capability"] = df["combined_medical_text"].apply(
        lambda text: extract_keywords(text, CAPABILITY_KEYWORDS)
    )

    state["extracted_df"] = df
    state["logs"].append("Extraction node completed: equipment, procedure, and capability keywords extracted.")

    return state

def verification_node(state):
    df = state["extracted_df"].copy()

    df["verification_warnings"] = df.apply(verify_facility, axis=1)
    df["is_suspicious"] = df["verification_warnings"].apply(lambda x: len(x) > 0)

    suspicious_df = df[df["is_suspicious"] == True].copy()

    state["extracted_df"] = df
    state["suspicious_df"] = suspicious_df

    state["logs"].append(
        f"Verification node completed: {suspicious_df.shape[0]} suspicious facilities found."
    )

    return state

def medical_desert_node(state):
    df = state["extracted_df"].copy()

    region_col = "address_stateOrRegion"

    if region_col not in df.columns:
        region_col = "address_city"

    desert_rows = []

    for region, group in df.groupby(region_col):
        if region == "":
            continue

        total_facilities = len(group)

        for service, keywords in SERVICE_RULES.items():
            available_count = group.apply(
                lambda row: facility_has_service(row, keywords),
                axis=1
            ).sum()

            if available_count == 0:
                desert_status = "No facility found"
            elif available_count <= 1:
                desert_status = "Very low availability"
            else:
                desert_status = "Available"

            desert_rows.append({
                "region": region,
                "service": service,
                "total_facilities": total_facilities,
                "available_facilities": int(available_count),
                "desert_status": desert_status
            })

    desert_report = pd.DataFrame(desert_rows)

    state["desert_report"] = desert_report
    state["logs"].append("Medical desert node completed: regional service gaps detected.")

    return state


def query_agent(state):
    query = state["user_query"].lower()
    extracted_df = state["extracted_df"]
    suspicious_df = state["suspicious_df"]
    desert_report = state["desert_report"]

    if "suspicious" in query:
        answer = suspicious_df[[
            "name",
            "address_city",
            "address_stateOrRegion",
            "verification_warnings"
        ]].head(10).to_string(index=False)

    elif "dialysis" in query:
        facilities = extracted_df[
            extracted_df.apply(lambda row: facility_has_service(row, ["dialysis", "renal"]), axis=1)
        ]

        answer = facilities[[
            "name",
            "address_city",
            "address_stateOrRegion",
            "extracted_procedure",
            "extracted_equipment",
            "extracted_capability"
        ]].head(10).to_string(index=False)

    elif "emergency" in query:
        answer = desert_report[
            (desert_report["service"] == "emergency") &
            (desert_report["desert_status"] != "Available")
        ].head(10).to_string(index=False)

    elif "icu" in query:
        answer = desert_report[
            (desert_report["service"] == "icu") &
            (desert_report["desert_status"] != "Available")
        ].head(10).to_string(index=False)

    elif "maternity" in query:
        answer = desert_report[
            (desert_report["service"] == "maternity") &
            (desert_report["desert_status"] != "Available")
        ].head(10).to_string(index=False)

    else:
        answer = "I can currently answer about suspicious facilities, dialysis, emergency, ICU, and maternity gaps."

    state["final_answer"] = answer
    state["logs"].append("Query agent node completed: user query answered.")

    return state


############---state----###########
class MedicalGraphState(TypedDict):
    df: Any
    cleaned_df: Any
    extracted_df: Any
    suspicious_df: Any
    desert_report: Any
    user_query: str
    final_answer: str
    logs: List[str]
########----------graph-------#############

builder = StateGraph(MedicalGraphState)

builder.add_node("upload", upload_node)
builder.add_node("clean", cleaning_node)
builder.add_node("combine_text", text_combination_node)
builder.add_node("extract_features", extraction_node)
builder.add_node("verify_claims", verification_node)
builder.add_node("detect_deserts", medical_desert_node)
builder.add_node("query_agent", query_agent)

builder.set_entry_point("upload")

builder.add_edge("upload", "clean")
builder.add_edge("clean", "combine_text")
builder.add_edge("combine_text", "extract_features")
builder.add_edge("extract_features", "verify_claims")
builder.add_edge("verify_claims", "detect_deserts")
builder.add_edge("detect_deserts", "query_agent")
builder.add_edge("query_agent", END)

medical_graph = builder.compile(checkpointer=False)






