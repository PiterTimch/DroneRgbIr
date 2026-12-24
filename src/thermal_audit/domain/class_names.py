import re

FACADE_CLASS_NAMES = {
    0: "Background",
    1: "Cracks",
    2: "Erosion",
    3: "Hollow Areas",
    4: "Peeling",
    5: "Stains",
}


def display_class_name(name: str, value: int) -> str:
    if re.fullmatch(r"(?:class[\s_-]*)?\d+", name.strip(), re.IGNORECASE):
        return FACADE_CLASS_NAMES.get(value, name)
    return name
