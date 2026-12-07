from typing import Optional
from pydantic import BaseModel


class Profile(BaseModel):
    """All fields optional. None means unknown.
    age = age of the person who would be INSURED (not necessarily the one writing).
    """
    age: Optional[int] = None
    residence: Optional[str] = None
    occupation: Optional[str] = None
    dependents: Optional[str] = None
    health_conditions: Optional[str] = None
    budget: Optional[str] = None
    goal: Optional[str] = None