import numpy as np
import pandas as pd
import pytest

from src.components.data_preprocessing import build_model_table


def _incident_events(number: int, rng: np.random.Generator) -> list:
    made_sla = bool(rng.integers(0, 2))
    reassignments = int(rng.integers(0, 3))
    day = int(rng.integers(1, 28))
    hour = int(rng.integers(0, 24))
    opened = f"{day}/3/2016 {hour:02d}:10"
    resolved = f"{day}/3/2016 {hour:02d}:50"
    closed = f"{min(day + 5, 28)}/3/2016 {hour:02d}:55"
    base = {
        "number": f"INC{number:07d}",
        "reassignment_count": reassignments,
        "reopen_count": 0,
        "made_sla": "true" if made_sla else "false",
        "caller_id": f"Caller {rng.integers(1, 20)}",
        "opened_by": f"Opened by  {rng.integers(1, 5)}",
        "opened_at": opened,
        "sys_created_by": "?" if number % 3 == 0 else "Created by 6",
        "sys_created_at": "?" if number % 3 == 0 else f"{day}/3/2016 {hour:02d}:20",
        "sys_updated_by": "Updated by 21",
        "contact_type": "Phone" if number % 2 else "Email",
        "location": f"Location {rng.integers(1, 10)}",
        "category": f"Category {rng.integers(1, 10)}",
        "subcategory": f"Subcategory {rng.integers(1, 10)}",
        "u_symptom": "?" if number % 4 == 0 else f"Symptom {rng.integers(1, 10)}",
        "cmdb_ci": "?",
        "impact": "2 - Medium",
        "urgency": "2 - Medium",
        "priority": "3 - Moderate",
        "assignment_group": f"Group {rng.integers(1, 5)}",
        "assigned_to": f"Resolver {rng.integers(1, 5)}",
        "knowledge": "false",
        "u_priority_confirmation": "true",
        "notify": "Do Not Notify",
        "problem_id": "?",
        "rfc": "?",
        "vendor": "?",
        "caused_by": "?",
        "closed_code": "code 5",
        "resolved_by": "Resolved by 9",
        "resolved_at": resolved,
        "closed_at": closed,
    }
    states = [("New", "true", f"{day}/3/2016 {hour:02d}:15", 0),
              ("Resolved", "true", f"{day}/3/2016 {hour:02d}:50", 1),
              ("Closed", "false", closed, 2)]
    return [
        {**base, "incident_state": state, "active": active, "sys_updated_at": updated, "sys_mod_count": mods}
        for state, active, updated, mods in states
    ]


@pytest.fixture(scope="session")
def raw_event_log() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    rows = [event for number in range(1, 121) for event in _incident_events(number, rng)]
    rows.append({**rows[0]})
    broken = {**rows[3], "number": "INC9999999", "resolved_at": "?"}
    rows.append(broken)
    return pd.DataFrame(rows)


@pytest.fixture(scope="session")
def model_table(raw_event_log) -> pd.DataFrame:
    return build_model_table(raw_event_log)
