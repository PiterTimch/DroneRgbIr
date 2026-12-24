from thermal_audit.domain.class_names import display_class_name


def test_facade_class_names_match_report_legend():
    names = ["Cracks", "Erosion", "Hollow Areas", "Peeling", "Stains"]

    assert [display_class_name(f"class_{value}", value) for value in range(1, 6)] == names


def test_display_name_uses_label_value_and_preserves_explicit_names():
    assert display_class_name("Class 4", 4) == "Peeling"
    assert display_class_name("2", 2) == "Erosion"
    assert display_class_name("Custom defect", 2) == "Custom defect"
    assert display_class_name("class_9", 9) == "class_9"
